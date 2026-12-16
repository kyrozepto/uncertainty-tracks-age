"""Inference to a per-sample table.

ch03:1509, ch03:1548 require the per-sample outputs to be persisted, so that
every diagnostic and every interval can be recomputed without re-running
inference. That is what this module produces, and every downstream analysis
reads the file rather than a model.

The ``sigma`` column is always present, holding NaN for models that predict no
width. One shape for every model keeps the diagnostics code free of branches.

The per-sample table summarises each predicted distribution by two numbers, its
expectation and its spread. The distribution itself -- the K-vector this thesis
is about -- is written separately by :func:`write_distributions`, because a
figure of a predicted age distribution and any density-level diagnostic need the
whole curve, and re-running inference to recover it would break the property
this module exists to provide.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..config import ExperimentConfig
from ..models.model import ModelOutput, batch_inputs

__all__ = [
    "PREDICTION_COLUMNS",
    "TTA_MODES",
    "PredictionRow",
    "predict",
    "tta_suffix",
    "write_predictions",
    "read_predictions",
    "write_distributions",
    "read_distributions",
]

# `sigma` is NaN wherever the model does not predict a width. `s` is the spread
# of the predicted distribution and is NaN only for the scalar anchor.
PREDICTION_COLUMNS = ("id", "sex", "a", "a_hat", "abs_err", "s", "sigma")

# Test-time views. `none` is the single view every registered cell was scored on;
# `flip` averages it with its horizontal mirror, which is GLAE's test protocol
# (Bao et al., 2023) and a view the training augmentation already produces.
TTA_MODES = ("none", "flip")


def tta_suffix(tta: str) -> str:
    """File-name suffix for a test-time view, so no registered table is overwritten."""
    if tta not in TTA_MODES:
        raise ValueError(f"unknown test-time view {tta!r}; expected one of {TTA_MODES}")
    return "" if tta == "none" else f"_{tta}"


@dataclass(frozen=True, slots=True)
class PredictionRow:
    id: str
    sex: str
    a: float
    a_hat: float
    abs_err: float
    s: float
    sigma: float

    def as_row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sex": self.sex,
            "a": f"{self.a:.4f}",
            "a_hat": f"{self.a_hat:.4f}",
            "abs_err": f"{self.abs_err:.4f}",
            "s": "" if math.isnan(self.s) else f"{self.s:.4f}",
            "sigma": "" if math.isnan(self.sigma) else f"{self.sigma:.4f}",
        }


def _views(output: ModelOutput, mirrored: ModelOutput | None) -> tuple[Any, Any, Any, Any]:
    """``(age, spread, sigma, probs)`` on the CPU, the flip averaged in when present.

    Two views are one equal-weight mixture: its mean is the average of the two
    expectations, and its spread comes from the two views' second moments, so the
    ``s`` column stays the spread of the distribution the ``a_hat`` came from.
    """

    def cpu(value: Any) -> Any:
        return value.float().cpu() if value is not None else None

    age, spread, sigma, probs = (
        cpu(output.age_pred), cpu(output.spread), cpu(output.sigma), cpu(output.probs)
    )
    if mirrored is None:
        return age, spread, sigma, probs

    other_age = cpu(mirrored.age_pred)
    mixed = (age + other_age) / 2.0
    if spread is not None:
        # Second moments in float64: they are ages squared, and their difference
        # is a width squared, a few thousand times smaller.
        first, second = age.double(), other_age.double()
        moment = (spread.double() ** 2 + first**2 + cpu(mirrored.spread).double() ** 2
                  + second**2) / 2.0
        spread = (moment - ((first + second) / 2.0) ** 2).clamp_min(0.0).sqrt().float()
    if sigma is not None:
        sigma = (sigma + cpu(mirrored.sigma)) / 2.0
    if probs is not None:
        probs = (probs + cpu(mirrored.probs)) / 2.0
    return mixed, spread, sigma, probs


@torch.no_grad()
def iter_predictions(
    model: torch.nn.Module,
    loader: Iterable,
    *,
    device: str | torch.device = "cpu",
    limit_batches: int | None = None,
    tta: str = "none",
) -> Iterator[tuple[list[PredictionRow], Any]]:
    """Yield ``(rows, probs)`` per batch; ``probs`` is None without a distribution head.

    One pass, two consumers: :func:`predict` keeps the rows and drops the
    distributions, ``run_prediction`` keeps both when asked. Inference runs once
    either way. ``tta='flip'`` adds the horizontally mirrored batch and reports the
    two views as one mixture.
    """
    tta_suffix(tta)
    model = model.to(device)
    model.eval()

    for index, batch in enumerate(loader):
        if limit_batches and index >= limit_batches:
            break

        images = batch["image"].to(device)
        extra = {key: value.to(device) for key, value in batch_inputs(batch).items()}
        if extra and tta != "none":
            raise ValueError("test-time views are not defined for the tooth-tile branch")
        output: ModelOutput = model(images, **extra)
        mirrored = model(torch.flip(images, dims=[3])) if tta == "flip" else None

        ages = batch["age"].float()
        predicted, spread, sigma, probs = _views(output, mirrored)
        sexes = batch.get("sex")

        rows = [
            PredictionRow(
                id=batch["id"][i],
                sex=_sex_label(sexes, i),
                a=float(ages[i]),
                a_hat=float(predicted[i]),
                abs_err=abs(float(ages[i]) - float(predicted[i])),
                s=float(spread[i]) if spread is not None else math.nan,
                sigma=float(sigma[i]) if sigma is not None else math.nan,
            )
            for i in range(len(ages))
        ]
        yield rows, probs


def predict(
    model: torch.nn.Module,
    loader: Iterable,
    *,
    device: str | torch.device = "cpu",
    limit_batches: int | None = None,
) -> list[PredictionRow]:
    """Run inference and collect one row per image."""
    rows: list[PredictionRow] = []
    for chunk, _ in iter_predictions(model, loader, device=device, limit_batches=limit_batches):
        rows += chunk
    return rows


def _sex_label(sexes: Any, index: int) -> str:
    if sexes is None:
        return ""
    return "M" if int(sexes[index]) == 1 else "F"


def write_predictions(path: str | Path, rows: Iterable[PredictionRow]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PREDICTION_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row.as_row())
    return path


def read_predictions(path: str | Path) -> list[PredictionRow]:
    """Read a prediction table back, blank cells becoming NaN."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"prediction table not found: {path}. Evaluation reads persisted per-sample "
            "outputs rather than re-running inference; run `panocnn predict` first."
        )

    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(PREDICTION_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: prediction table is missing column(s) {sorted(missing)}")

        return [
            PredictionRow(
                id=row["id"],
                sex=row["sex"],
                a=float(row["a"]),
                a_hat=float(row["a_hat"]),
                abs_err=float(row["abs_err"]),
                s=_optional_float(row["s"]),
                sigma=_optional_float(row["sigma"]),
            )
            for row in reader
        ]


def _optional_float(value: str) -> float:
    return math.nan if value in ("", "nan", "NaN") else float(value)


# --------------------------------------------------------------------------
# Full predicted distributions
# --------------------------------------------------------------------------


def write_distributions(
    path: str | Path,
    ids: list[str],
    probs: Any,
    centers: Iterable[float],
) -> Path:
    """Persist the K-vector per image as a compressed ``.npz``.

    Stored as float16. The probabilities sum to one over ~201 bins, so the
    smallest values that matter are around 1e-4 and float16 carries them with
    room to spare; at full precision the file would be four times the size for
    no readable difference in any figure or diagnostic drawn from it.
    """
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ids=np.array(ids, dtype=np.str_),
        probs=np.asarray(probs, dtype=np.float16),
        centers=np.asarray(list(centers), dtype=np.float32),
    )
    return path


def read_distributions(path: str | Path) -> tuple[list[str], Any, Any]:
    """Read back ``(ids, probs, centers)``; probs come back as float32."""
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"distribution file not found: {path}. Run `panocnn predict --save-distributions` "
            "for this cell; the per-sample CSV keeps only the expectation and the spread."
        )
    with np.load(path, allow_pickle=False) as data:
        return (
            [str(i) for i in data["ids"]],
            data["probs"].astype(np.float32),
            data["centers"].astype(np.float32),
        )


def run_prediction(
    cfg: ExperimentConfig,
    *,
    run_dir: str | Path,
    checkpoint: str | Path | None = None,
    subset: str = "test",
    save_distributions: bool = False,
    tta: str = "none",
) -> Path:
    """Load the best checkpoint and write ``predictions_<subset>.csv``.

    With ``save_distributions`` the same pass also writes
    ``distributions_<subset>.npz``. Deciding this before the campaign runs
    matters: recovering the curves afterwards means loading every checkpoint and
    running inference again.

    ``tta='flip'`` writes ``predictions_<subset>_flip.csv`` (and
    ``distributions_<subset>_flip.npz``) beside the single-view table rather than
    over it, so every reader of the registered file reads what it always read.
    """
    suffix = tta_suffix(tta)
    from ..data.dataset import build_dataloader, build_dataset
    from ..models.model import build_model
    from ..train.checkpoint import load_model_weights
    from ..train.run import prepare_split

    run_dir = Path(run_dir)
    checkpoint = Path(checkpoint) if checkpoint else run_dir / "checkpoints" / "best.pt"

    table, _ = prepare_split(cfg)
    rows = [r for r in table.rows if r.subset == subset]
    if not rows:
        raise ValueError(f"split contains no rows for subset {subset!r}")

    dataset = build_dataset(cfg, rows, train=False)
    loader = build_dataloader(dataset, cfg.data, cfg.train.batch_size, shuffle=False)

    model = build_model(cfg.model)
    load_model_weights(model, checkpoint)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    predictions: list[PredictionRow] = []
    chunks: list[Any] = []
    for chunk, probs in iter_predictions(model, loader, device=device, tta=tta):
        predictions += chunk
        if save_distributions and probs is not None:
            chunks.append(probs.numpy())

    path = write_predictions(run_dir / f"predictions_{subset}{suffix}.csv", predictions)

    if save_distributions:
        if not chunks:
            # The scalar anchor has no distribution to save. Saying so beats an
            # empty file that a later reader would take for a failed run.
            raise ValueError(
                f"{cfg.id} predicts no distribution (model.head.kind is not 'distribution'), "
                "so there is nothing for --save-distributions to write"
            )
        import numpy as np

        write_distributions(
            run_dir / f"distributions_{subset}{suffix}.npz",
            [r.id for r in predictions],
            np.concatenate(chunks, axis=0),
            cfg.model.bins.centers,
        )
    return path
