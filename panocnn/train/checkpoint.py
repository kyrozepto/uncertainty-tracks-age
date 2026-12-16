"""Checkpoint saving, best-model selection, and resume.

Selection is by lowest validation MAE (ch03:303-306); the test subset is never
consulted, not for early stopping, not for epoch choice, not for tuning.

Resume restores the model, optimiser, scheduler, epoch counter, best score, and
the early-stopping patience counter. That completeness is not a nicety: a
Kaggle session is time-capped, and a run that cannot resume exactly loses the
comparability of every cell it was meant to be compared against.

Checkpoints are written by copying bytes rather than by symlinking, because
symlink support on the Kaggle working filesystem is unreliable.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from ..utils import write_json

__all__ = ["CheckpointState", "CheckpointManager"]


@dataclass(frozen=True, slots=True)
class CheckpointState:
    """Everything needed to continue a run exactly where it stopped."""

    epoch: int = 0
    global_step: int = 0
    best_score: float | None = None
    best_epoch: int | None = None
    epochs_without_improvement: int = 0

    def is_improvement(self, score: float, mode: str) -> bool:
        if self.best_score is None:
            return True
        # Strict inequality, so an equal score keeps the earlier epoch: with two
        # equally good checkpoints the one trained less far is the safer report.
        return score < self.best_score if mode == "min" else score > self.best_score


class CheckpointManager:
    """Writes ``latest.pt`` every epoch and ``best.pt`` on improvement."""

    def __init__(
        self,
        directory: str | Path,
        *,
        metric: str = "val_mae",
        mode: str = "min",
        patience: int = 20,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.metric = metric
        self.mode = mode
        self.patience = patience
        self.state = CheckpointState()

    @property
    def latest_path(self) -> Path:
        return self.directory / "latest.pt"

    @property
    def best_path(self) -> Path:
        return self.directory / "best.pt"

    # -- saving ----------------------------------------------------------

    def update(
        self,
        *,
        epoch: int,
        global_step: int,
        score: float,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> bool:
        """Record an epoch. Returns True when this epoch is the new best."""
        improved = self.state.is_improvement(score, self.mode)

        self.state = replace(
            self.state,
            epoch=epoch,
            global_step=global_step,
            best_score=score if improved else self.state.best_score,
            best_epoch=epoch if improved else self.state.best_epoch,
            epochs_without_improvement=0 if improved else self.state.epochs_without_improvement + 1,
        )

        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "state": _as_dict(self.state),
            "metric": self.metric,
            "mode": self.mode,
            "score": score,
            # Without this a resumed run draws a different dropout mask sequence
            # and diverges from the uninterrupted run within one epoch.
            "rng": _capture_rng(),
            "extra": extra or {},
        }
        torch.save(payload, self.latest_path)

        if improved:
            # Copy rather than link: Kaggle's working filesystem does not handle
            # symlinks reliably, and a broken best.pt is discovered far too late.
            shutil.copyfile(self.latest_path, self.best_path)
            write_json(
                self.directory / "best.json",
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "metric": self.metric,
                    "mode": self.mode,
                    "score": score,
                },
            )
        return improved

    # -- stopping --------------------------------------------------------

    @property
    def should_stop(self) -> bool:
        return self.state.epochs_without_improvement >= self.patience

    # -- resuming --------------------------------------------------------

    def resume(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        *,
        path: str | Path | None = None,
        map_location: str = "cpu",
    ) -> CheckpointState:
        """Restore from ``latest.pt`` (or an explicit path) and return the state."""
        source = Path(path) if path else self.latest_path
        if not source.is_file():
            raise FileNotFoundError(f"no checkpoint to resume from: {source}")

        payload = torch.load(source, map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model"])
        if optimizer is not None and payload.get("optimizer") is not None:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and payload.get("scheduler") is not None:
            scheduler.load_state_dict(payload["scheduler"])
        if payload.get("rng"):
            _restore_rng(payload["rng"])

        self.state = CheckpointState(**payload["state"])
        return self.state


def _capture_rng() -> dict[str, Any]:
    """Snapshot every generator that can influence the next epoch."""
    import random

    rng: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np

        rng["numpy"] = np.random.get_state()
    except ImportError:  # pragma: no cover
        pass
    return rng


def _restore_rng(rng: dict[str, Any]) -> None:
    import random

    if "python" in rng:
        random.setstate(rng["python"])
    if "torch" in rng:
        torch.set_rng_state(rng["torch"].cpu().to(torch.uint8))
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in rng["cuda"]])
    if "numpy" in rng:
        try:
            import numpy as np

            np.random.set_state(rng["numpy"])
        except ImportError:  # pragma: no cover
            pass


def _as_dict(state: CheckpointState) -> dict[str, Any]:
    return {
        "epoch": state.epoch,
        "global_step": state.global_step,
        "best_score": state.best_score,
        "best_epoch": state.best_epoch,
        "epochs_without_improvement": state.epochs_without_improvement,
    }


def load_model_weights(model: torch.nn.Module, path: str | Path, *, map_location: str = "cpu") -> None:
    """Load weights only -- used by prediction, which needs no optimiser state."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    # Accepts either a full checkpoint or a bare state dict.
    model.load_state_dict(payload.get("model", payload))
