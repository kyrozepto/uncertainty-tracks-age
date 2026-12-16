"""The training loop. There is exactly one, and it is model-agnostic.

It knows four things:

1. ``model(images) -> ModelOutput``
2. ``objective(output, ages) -> LossResult``
3. ``val_mae``, computed from ``output.age_pred`` -- a field every head provides
4. ``checkpoints.update(...)``

There is no branch on task, head kind, or width mode anywhere below. Everything
model-specific lives behind :class:`~panocnn.models.model.ModelOutput` and
:class:`~panocnn.losses.objectives.LossResult`, which is why the anchor, the
fixed-width model and the adaptive model share this code rather than the two
forked 600-1100 line scripts they replace.

The one thing the loop holds that an objective cannot is an optional frozen
``teacher``. Distillation needs the teacher's view of the *same augmented batch*
the student is looking at, which is a fact about the data pipeline rather than
about the loss, so the loop computes it and passes it along. It is still not a
branch on model kind: with no teacher configured the extra kwargs dict is empty
and every existing objective is called exactly as before.

Accelerate owns device placement, fp16, the two processes, and gradient
accumulation. The scheduler steps once per *optimiser step*, never per
micro-batch -- see :mod:`panocnn.train.optim`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..config import ExperimentConfig
from ..models.model import ModelOutput, batch_inputs
from ..utils import write_json
from .checkpoint import CheckpointManager
from .optim import build_optimizer, build_scheduler, steps_per_epoch

__all__ = ["EpochResult", "Trainer"]


@dataclass(frozen=True, slots=True)
class EpochResult:
    epoch: int
    train_loss: float
    val_loss: float
    val_mae: float
    learning_rates: dict[str, float]
    components: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0
    # The same loss parts measured on the validation subset, plus the width and
    # shape diagnostics the distributional models are actually judged on. Train
    # components are measured with augmentation and dropout on; these are not.
    val_components: dict[str, float] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_mae": self.val_mae,
            "seconds": self.seconds,
        }
        row.update({f"lr_{k}": v for k, v in self.learning_rates.items()})
        row.update({f"train_{k}": v for k, v in self.components.items()})
        row.update({f"val_{k}": v for k, v in self.val_components.items()})
        return row


class Trainer:
    """Drives one run from epoch 0 to the stopping condition."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        model: torch.nn.Module,
        objective: torch.nn.Module,
        train_loader: Iterable,
        val_loader: Iterable,
        *,
        run_dir: str | Path,
        accelerator: Any = None,
        n_train: int | None = None,
        on_epoch_end: Callable[[EpochResult], None] | None = None,
        teacher: torch.nn.Module | None = None,
    ) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.on_epoch_end = on_epoch_end

        self.accelerator = accelerator or _build_accelerator(cfg)

        backbone_params, head_params = model.parameter_groups()
        layers = (
            model.backbone_layer_groups(cfg.train.optim.layer_decay)
            if cfg.train.optim.layer_decay < 1.0 else None
        )
        self.optimizer = build_optimizer(backbone_params, head_params, cfg.train, layers)

        size = n_train if n_train is not None else _loader_length(train_loader) * cfg.train.batch_size
        self.steps_per_epoch = max(1, steps_per_epoch(size, cfg.train))
        self.total_steps = self.steps_per_epoch * cfg.train.epochs
        self.scheduler = build_scheduler(self.optimizer, cfg.train, self.total_steps)

        self.model, self.optimizer, self.train_loader, self.val_loader = self.accelerator.prepare(
            model, self.optimizer, train_loader, val_loader
        )
        self.objective = objective.to(self.accelerator.device)

        # Not passed through `accelerator.prepare`: the teacher is frozen, so DDP
        # would synchronise gradients that do not exist. Moved and pinned to eval
        # here so nothing downstream has to remember to.
        self.teacher = None
        if teacher is not None:
            self.teacher = teacher.to(self.accelerator.device).eval()
            self.teacher.requires_grad_(False)

        self.checkpoints = CheckpointManager(
            self.run_dir / "checkpoints",
            metric=cfg.train.selection_metric,
            mode=cfg.train.selection_mode,
            patience=cfg.train.early_stopping_patience,
        )
        self.history: list[EpochResult] = []
        from ..losses.targets import centers_for

        self._bin_centers: torch.Tensor | None = (
            centers_for(cfg.model.bins).to(self.accelerator.device)
            if cfg.model.head.kind == "distribution"
            else None
        )

    # -- the teacher -----------------------------------------------------

    def _teacher_kwargs(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """The frozen teacher's logits for this batch, or nothing.

        Computed live, on the **same augmented tensor** the student is about to
        see, rather than read from a cached table keyed by image id. Caching would
        be cheaper and is wrong here: the student sees a random crop, flip and
        intensity jitter, so a cached target describes a different view of the
        image and the two distributions are no longer comparable point by point.

        Returned as a kwargs dict so the call site stays one line and the
        objectives that take no teacher keep their two-argument signature.
        """
        if self.teacher is None:
            return {}
        with torch.no_grad(), self.accelerator.autocast():
            return {"teacher_logits": self.teacher(images).require_logits().detach()}

    def _batch_kwargs(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Teacher logits when a teacher is set, and the batch ids when the objective asks.

        U1's objective looks up each image's cross-fitted error by id. Asked for by
        the objective rather than decided here, so the loop still branches on
        nothing about the model.
        """
        kwargs: dict[str, Any] = dict(self._teacher_kwargs(batch["image"]))
        if getattr(self.objective, "wants_ids", False):
            kwargs["ids"] = list(batch["id"])
        if getattr(self.objective, "wants_sex", False):
            kwargs["sex"] = batch["sex"]
        return kwargs

    # -- one epoch -------------------------------------------------------

    def _train_epoch(self, epoch: int) -> tuple[float, dict[str, float]]:
        self.model.train()
        total = 0.0
        batches = 0
        components: dict[str, float] = {}
        grad_norm_total = 0.0
        grad_steps = 0
        # An objective with a schedule (the pixel branch's warm-up) is told where
        # training is, in epochs, before every batch. Computed from the epoch and
        # the optimiser steps taken, so a resumed run lands on the same value.
        set_progress = getattr(self.objective, "set_progress", None)
        updates = 0
        _set_sampler_epoch(self.train_loader, epoch)

        for index, batch in enumerate(self.train_loader):
            if self.cfg.train.limit_batches and index >= self.cfg.train.limit_batches:
                break
            if set_progress is not None:
                set_progress(epoch + min(1.0, updates / self.steps_per_epoch))

            with self.accelerator.accumulate(self.model):
                extra = self._batch_kwargs(batch)
                output = self.model(batch["image"], **batch_inputs(batch))
                result = self.objective(output, batch["age"], **extra)

                self.accelerator.backward(result.total)
                if self.accelerator.sync_gradients:
                    # The pre-clip norm, which the clip already computes. Free to
                    # record, and the only way to tell a run that is being held
                    # at grad_clip on every step from one that never reaches it --
                    # the first is a run whose effective learning rate is not the
                    # one the schedule says.
                    norm = self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.cfg.train.optim.grad_clip
                    )
                    if norm is not None:
                        grad_norm_total += float(norm)
                        grad_steps += 1
                self.optimizer.step()
                # One scheduler step per optimiser step, not per micro-batch.
                if self.accelerator.sync_gradients:
                    self.scheduler.step()
                    updates += 1
                self.optimizer.zero_grad()

            total += float(result.total.detach())
            batches += 1
            for key, value in result.components.items():
                components[key] = components.get(key, 0.0) + value

        divisor = max(1, batches)
        loss = total / divisor
        parts = {k: v / divisor for k, v in components.items()}
        if grad_steps:
            # Averaged over optimiser steps, not micro-batches: under gradient
            # accumulation there is one norm per update, not one per batch.
            parts["grad_norm"] = grad_norm_total / grad_steps

        if self.accelerator.num_processes > 1:
            # One all-reduce per epoch, so the training curve belongs to the run
            # rather than to whichever rank happened to write the history file.
            packed = torch.tensor(
                [loss, *parts.values()], dtype=torch.float32, device=self.accelerator.device
            )
            packed = self.accelerator.reduce(packed, reduction="mean")
            values = packed.tolist()
            loss, parts = values[0], dict(zip(parts, values[1:], strict=True))

        return loss, parts

    @torch.no_grad()
    def _evaluate(self, loader: Iterable) -> tuple[float, float, dict[str, float]]:
        """Returns ``(mean loss, MAE in years, diagnostics)`` over the **whole** subset.

        MAE comes from ``output.age_pred``, which every head provides -- this is
        what keeps the loop free of any knowledge of which model it is training.
        The diagnostics follow the same rule: they are read off whichever fields
        of :class:`ModelOutput` the head filled in, so the loop still branches on
        nothing. A scalar head contributes none of them, a fixed-width
        distribution head contributes the shape ones, and the adaptive model
        contributes the width ones as well.

        Under more than one process the loader is sharded, so a rank that
        averaged its own batches would select checkpoints on half the validation
        set and report that as the run's val_mae. ``gather_for_metrics`` collects
        every rank's per-sample values and drops the duplicates accelerate adds
        to keep the shards even, so the number is the same one a single-process
        run would produce.
        """
        self.model.eval()
        errors: list[torch.Tensor] = []
        losses: list[torch.Tensor] = []
        gathered: dict[str, list[torch.Tensor]] = {}

        def collect(name: str, values: torch.Tensor) -> None:
            gathered.setdefault(name, []).append(
                self.accelerator.gather_for_metrics(values.contiguous())
            )

        for index, batch in enumerate(loader):
            if self.cfg.train.limit_batches and index >= self.cfg.train.limit_batches:
                break

            output: ModelOutput = self.model(batch["image"], **batch_inputs(batch))
            result = self.objective(output, batch["age"], **self._batch_kwargs(batch))

            per_sample = (output.age_pred.float() - batch["age"].float()).abs().reshape(-1)
            # The objective returns a batch mean; repeating it per sample makes
            # the epoch figure sample-weighted, so a short final batch does not
            # count as much as a full one.
            batch_loss = result.total.detach().float().reshape(1).expand_as(per_sample)

            errors.append(self.accelerator.gather_for_metrics(per_sample))
            losses.append(self.accelerator.gather_for_metrics(batch_loss.contiguous()))

            # The loss parts, on data the model was not trained on and with
            # augmentation and dropout off. For the joint objective this is the
            # only place the KL term and the point term can be read apart under
            # the conditions the checkpoint is selected in.
            for key, value in result.components.items():
                if key == "crps" and output.probs is not None and self._bin_centers is not None:
                    continue  # exact per-sample CRPS is collected below
                collect(key, torch.full_like(per_sample, value))

            if output.sigma is not None:
                # The predicted target width, per image. Its epoch mean is what
                # the adaptive model's whole claim rests on.
                collect("sigma", output.sigma.detach().float().reshape(-1))
            if output.spread is not None:
                # The width of the *predicted* distribution, which is not the
                # same quantity as sigma and is what the intervals are built
                # from (ch03:1509).
                collect("spread", output.spread.detach().float().reshape(-1))
            if output.probs is not None:
                probs = output.probs.detach().float()
                collect(
                    "entropy",
                    -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).reshape(-1),
                )
                if (
                    self._bin_centers is not None
                    and probs.shape[-1] == self._bin_centers.shape[0]
                ):
                    from ..models.ambiguity import crps_discrete_torch

                    collect(
                        "crps",
                        crps_discrete_torch(
                            probs, self._bin_centers, batch["age"].float()
                        ).reshape(-1),
                    )

        if not errors:
            return 0.0, 0.0, {}

        absolute_error = torch.cat(errors)
        values = {name: torch.cat(parts) for name, parts in gathered.items()}

        # `sigma`, `spread` and `entropy` are per-image quantities, so their epoch
        # figure is a mean and is named one. The rename also settles a collision:
        # the adaptive objective reports its own `sigma_mean` as a mean of batch
        # means, and this one -- weighted by image, over the whole subset -- is
        # the number the width claim should be read from.
        means = {"sigma": "sigma_mean", "spread": "spread_mean", "entropy": "entropy_mean"}
        diagnostics = {
            means.get(name, name): float(tensor.mean()) for name, tensor in values.items()
        }
        diagnostics.update(self._width_diagnostics(values))
        diagnostics.update(self._calibration_diagnostics(values.get("spread"), absolute_error))
        return float(torch.cat(losses).mean()), float(absolute_error.mean()), diagnostics

    def _width_diagnostics(self, values: dict[str, torch.Tensor]) -> dict[str, float]:
        """Width statistics that a mean alone hides.

        ch03:1138-1174 predicts the adaptive width will pile against its upper
        bound, because the configured lambda_sigma sits below the weight at which
        the regulariser could hold sigma back -- and a saturated sigma makes every
        sigma-based reading downstream uninterpretable. That is a property of the
        *distribution* of sigma, so a run whose mean sigma looks reasonable can
        still be a run where the quantity has stopped varying. Watching the
        saturated share per epoch is what makes it visible while the GPU time is
        still recoverable, rather than at report time.

        The saturated share uses the same rule the report does
        (``panocnn.eval.stats.saturation_fraction``), so the number on the
        dashboard and the number in the finding are the same number.
        """
        from ..eval.stats import saturation_fraction

        out: dict[str, float] = {}
        sigma = values.get("sigma")
        if sigma is not None:
            bounds, tolerance = self.cfg.model.sigma, self.cfg.eval.saturation_tol
            listed = sigma.tolist()
            out["sigma_std"] = float(sigma.std(unbiased=False))
            out["sigma_saturated_frac"] = saturation_fraction(
                listed, bounds.max, tolerance=tolerance
            )
            # The mirror case: a width collapsed onto its floor is equally a
            # width that has stopped carrying information.
            out["sigma_floored_frac"] = sum(
                1 for s in listed if (s - bounds.min) < tolerance
            ) / max(1, len(listed))

        spread = values.get("spread")
        if spread is not None:
            out["spread_std"] = float(spread.std(unbiased=False))
        return out

    def _calibration_diagnostics(
        self, spread: torch.Tensor | None, absolute_error: torch.Tensor
    ) -> dict[str, float]:
        """Whether the predicted width can be read as an interval, per epoch.

        Exploratory, and labelled so wherever it is reported: ch03:1582-1614
        registers the width diagnostics as *correlations*, and
        :mod:`panocnn.eval.calibration` records why that is not enough for the
        claim ch01:18 and ch01:46 make. This adds no new reading -- it computes
        the registered report's coverage on the validation subset while the run
        is still going, from the same ``spread`` column
        (``s`` in ``predictions_<subset>.csv``) and through the same function, so
        an epoch-level number and a report-level number cannot mean different
        things.

        Watching it during training is what separates "the width never became
        informative" from "the width was informative and the run was stopped too
        early" -- two outcomes that look identical once only the final checkpoint
        is left. The reliability deciles stay at report time: ten numbers per
        epoch is a curve nobody reads, and it needs the persisted table.
        """
        if spread is None or spread.numel() == 0:
            return {}

        from ..eval.calibration import coverage

        widths, realised = spread.tolist(), absolute_error.tolist()
        out: dict[str, float] = {}
        for result in coverage(widths, realised):
            out[f"coverage_z{result.z:g}"] = result.empirical
            # The forensic level ch01:18 cites. Signed, so the direction of the
            # miss is visible: negative is an interval too narrow to quote.
            if result.z == 1.96:
                out["coverage_gap_z1.96"] = result.gap

        # Realised RMSE over mean predicted width -- the reliability curve's
        # ``ratio``, computed over the whole subset. One is calibrated, above one
        # is overconfident.
        mean_width = float(spread.mean())
        if mean_width > 0.0:
            out["calibration_ratio"] = float(absolute_error.pow(2).mean().sqrt()) / mean_width

        # A subset with no usable width yields NaN rather than a number, and a
        # NaN in the history file is a column that reads as a measurement.
        return {k: v for k, v in out.items() if math.isfinite(v)}

    # -- the run ---------------------------------------------------------

    def fit(self, *, resume: bool = False) -> list[EpochResult]:
        start_epoch = 0
        self._previous_history = []
        if resume and self.checkpoints.latest_path.is_file():
            state = self.checkpoints.resume(
                self.accelerator.unwrap_model(self.model), self.optimizer, self.scheduler
            )
            start_epoch = state.epoch + 1
            import csv

            history_path = self.run_dir / "history.csv"
            if history_path.is_file():
                with history_path.open(encoding="utf-8", newline="") as handle:
                    self._previous_history = [
                        row for row in csv.DictReader(handle) if int(row["epoch"]) < start_epoch
                    ]
            self._log(f"resumed from epoch {state.epoch} (best {state.best_score})")

        if self.checkpoints.should_stop:
            self.accelerator.wait_for_everyone()
            return self.history

        for epoch in range(start_epoch, self.cfg.train.epochs):
            began = time.time()

            train_loss, components = self._train_epoch(epoch)
            val_loss, val_mae, val_components = self._evaluate(self.val_loader)

            result = EpochResult(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_mae=val_mae,
                learning_rates={
                    group.get("name", str(i)): group["lr"]
                    for i, group in enumerate(self.optimizer.param_groups)
                },
                components=components,
                seconds=time.time() - began,
                val_components=val_components,
            )
            self.history.append(result)

            if self.accelerator.is_main_process:
                from ..config import config_hash

                score = self._selection_score(val_loss, val_mae, val_components)
                improved = self.checkpoints.update(
                    epoch=epoch,
                    global_step=(epoch + 1) * self.steps_per_epoch,
                    score=score,
                    model=self.accelerator.unwrap_model(self.model),
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    extra={"config_hash": config_hash(self.cfg), "run_id": self.cfg.id},
                )
                self._write_history()
                sel_metric = self.cfg.train.selection_metric
                sel_text = "" if sel_metric == "val_mae" else f"  {sel_metric} {score:.4f}"
                self._log(
                    f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                    f"val_mae {val_mae:.4f}{sel_text}{'  *' if improved else ''}"
                )

            if self.on_epoch_end is not None:
                self.on_epoch_end(result)

            # Only rank 0 calls `checkpoints.update`, so only rank 0 has a
            # patience counter -- and a rank that leaves the loop alone strands
            # the others in the next epoch's collective until NCCL times out.
            # The decision is made once and agreed on before anyone breaks.
            stop = torch.tensor(
                float(self.checkpoints.should_stop), device=self.accelerator.device
            )
            if self.accelerator.reduce(stop, reduction="max").item() > 0:
                self._log(
                    f"early stop: no improvement in {self.cfg.train.early_stopping_patience} epochs"
                )
                break

        self.accelerator.wait_for_everyone()
        return self.history

    # -- output ----------------------------------------------------------

    def _write_history(self) -> None:
        import csv

        rows = [*getattr(self, "_previous_history", []), *[r.as_row() for r in self.history]]

        # The union, in first-seen order, rather than the first row's keys: a
        # diagnostic that only becomes computable partway through a run -- a
        # calibration ratio needs a width that is not degenerate -- would
        # otherwise raise here and lose the history file for the whole run.
        fieldnames: list[str] = []
        for row in rows:
            fieldnames += [key for key in row if key not in fieldnames]

        path = self.run_dir / "history.csv"
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        write_json(self.run_dir / "history.json", rows)

    def _selection_score(
        self, val_loss: float, val_mae: float, val_components: dict[str, float]
    ) -> float:
        """Read ``train.selection_metric`` cleanly (defaults to ``val_mae``)."""
        metric = self.cfg.train.selection_metric
        if metric == "val_mae":
            return val_mae
        if metric == "val_loss":
            return val_loss
        key = metric[4:] if metric.startswith("val_") else metric
        if key in val_components:
            return float(val_components[key])
        raise KeyError(
            f"train.selection_metric={metric!r} is not present in validation diagnostics "
            f"(available: {sorted(val_components)})"
        )

    def _log(self, message: str) -> None:
        if self.accelerator.is_main_process:
            print(message, flush=True)


def _set_sampler_epoch(loader: Any, epoch: int) -> None:
    """Tell a seeded batch sampler which epoch it is drawing (O1 neighbour, PS1 flat).

    Accelerate wraps a custom batch sampler in a shard, so the sampler is found by
    following ``batch_sampler`` a few levels down. Told explicitly rather than
    counting its own iterations, so a resumed run draws the epoch it resumes at.
    The default shuffled loader has no such sampler and nothing happens.
    """
    from ..data.sampler import FlatAgeBatchSampler, NeighbourBatchSampler

    current = loader
    for _ in range(4):
        current = getattr(current, "batch_sampler", None)
        if current is None:
            return
        if isinstance(current, (NeighbourBatchSampler, FlatAgeBatchSampler)):
            current.set_epoch(epoch)
            return


def _build_accelerator(cfg: ExperimentConfig):
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    # Every batch of a run has the same geometry, so cudnn may benchmark its
    # algorithms once and reuse the winner. Left alone when determinism has been
    # asked for: the algorithm chosen depends on the machine.
    if torch.cuda.is_available() and not torch.backends.cudnn.deterministic:
        torch.backends.cudnn.benchmark = True

    # gradient_as_bucket_view lets DDP write gradients straight into its
    # communication buckets instead of copying, which is free memory on a 16 GB
    # T4. Every parameter takes a gradient here -- there is no conditional
    # branch in the model -- so find_unused_parameters stays off, and DDP skips
    # the graph traversal that would look for one.
    handlers = [
        DistributedDataParallelKwargs(
            find_unused_parameters=False, gradient_as_bucket_view=True
        )
    ]

    return Accelerator(
        gradient_accumulation_steps=cfg.train.grad_accumulation,
        mixed_precision=cfg.train.precision,
        kwargs_handlers=handlers,
    )


def _loader_length(loader: Iterable) -> int:
    try:
        return len(loader)  # type: ignore[arg-type]
    except TypeError:
        return 1
