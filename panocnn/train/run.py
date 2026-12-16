"""Assemble and run one training cell.

This is the only place that wires config -> split -> loaders -> model ->
objective -> loop together, so there is a single answer to "what does a run
actually do", and the CLI, the sweep engine, and the tests all get the same one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import ExperimentConfig
from ..data.dataset import build_dataloader, build_dataset
from ..data.splits import resolve_split
from ..exp.manifest import write_manifest
from ..losses.objectives import build_objective
from ..models.model import AgeModel, build_model, count_parameters
from ..utils import seed_everything, write_json
from .checkpoint import load_model_weights
from .launch import SUMMARY_NAME, is_main_process
from .loop import Trainer
from .tracking import open_tracker

__all__ = [
    "prepare_split",
    "build_loaders",
    "resolve_run_path",
    "build_teacher",
    "run_training",
]


def prepare_split(cfg: ExperimentConfig) -> tuple[Any, Path]:
    """Load or build the split, and materialise one fold under protocol B.

    One line, and deliberately so: the reporting audit asks the same question
    without loading a model, and two implementations of "which images did this
    run hold out" is the disagreement that makes a leak invisible.
    """
    return resolve_split(cfg)


def build_loaders(cfg: ExperimentConfig, table: Any) -> tuple[Any, Any, int]:
    """Train and validation loaders. The test subset is deliberately not built.

    ch03:303-306 -- the test set is touched exactly once, by ``panocnn predict``
    after training has finished. Not constructing it here makes that structural
    rather than a matter of discipline.
    """
    train_rows = [r for r in table.rows if r.subset == "train"]
    val_rows = [r for r in table.rows if r.subset == "val"]

    train_set = build_dataset(cfg, train_rows, train=True)
    val_set = build_dataset(cfg, val_rows, train=False)

    batch_sampler = None
    if cfg.train.sampler.kind == "neighbour":
        from ..data.sampler import NeighbourBatchSampler

        batch_sampler = NeighbourBatchSampler(
            [r.age for r in train_rows], cfg.train.batch_size,
            window=cfg.train.sampler.window, seed=cfg.seed,
        )
    elif cfg.train.sampler.kind == "flat":
        from ..data.sampler import FlatAgeBatchSampler

        batch_sampler = FlatAgeBatchSampler(
            [r.age for r in train_rows], cfg.train.batch_size,
            bin_width=cfg.train.sampler.bin_width, max_ratio=cfg.train.sampler.max_ratio,
            seed=cfg.seed,
        )
    train_loader = build_dataloader(
        train_set, cfg.data, cfg.train.batch_size, shuffle=True, batch_sampler=batch_sampler
    )
    val_loader = build_dataloader(val_set, cfg.data, cfg.train.batch_size, shuffle=False)
    return train_loader, val_loader, len(train_rows)


def resolve_run_path(template: str, cfg: ExperimentConfig) -> Path:
    """Fill ``{fold}`` and anchor a relative path at ``paths.runs_dir``.

    Both distillation path settings -- ``loss.teacher_checkpoint`` and
    ``train.init_from`` -- name a checkpoint belonging to another run, and under
    Protocol B that run is fold-specific. One config has to serve all five folds,
    so the fold is written as a placeholder and filled from the split the run is
    actually training on. Substituting from ``cfg.split.fold`` rather than from a
    launch argument is what makes a cross-fold teacher impossible to configure by
    accident: the teacher for fold k is named by the same number that decides
    which images fold k holds out.

    Relative paths resolve against ``paths.runs_dir`` so a config survives being
    launched somewhere the run directory is mounted elsewhere.
    """
    if "{fold}" in template and cfg.split.protocol != "B":
        raise ValueError(
            f"{template!r} contains {{fold}} but split.protocol is {cfg.split.protocol!r}; "
            "a fold-local checkpoint only means something under Protocol B"
        )

    filled = template.format(fold=cfg.split.fold)
    path = Path(filled)
    return path if path.is_absolute() else Path(cfg.paths.runs_dir) / path


def build_teacher(cfg: ExperimentConfig) -> AgeModel:
    """The frozen teacher named by ``loss.teacher_checkpoint``.

    Same architecture as the student -- this is self-distillation, so the config
    that describes one describes the other -- loaded strictly, put in eval mode,
    and with gradients switched off. It is not handed to ``accelerator.prepare``:
    it has no parameters to update and no gradients to synchronise, so wrapping it
    in DDP would buy an all-reduce over a frozen model every step.
    """
    path = resolve_run_path(str(cfg.loss.teacher_checkpoint), cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"teacher checkpoint not found: {path}. Stage t is taught by stage t-1, so "
            "the previous stage must have finished training this fold first."
        )

    teacher = build_model(cfg.model)
    load_model_weights(teacher, path)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


def run_training(
    cfg: ExperimentConfig,
    *,
    run_dir: str | Path | None = None,
    resume: bool = False,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Train one cell end to end and return a short summary."""
    run_dir = Path(run_dir) if run_dir else Path(cfg.paths.runs_dir) / cfg.id
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg.seed)

    table, split_file = prepare_split(cfg)
    train_loader, val_loader, n_train = build_loaders(cfg, table)

    # Under `accelerate launch` every rank executes this function, and the run
    # directory is one directory. Rank 0 owns everything written to it; the
    # others train and stay quiet. `PartialState` reads the distributed
    # environment without building the Accelerator, which the Trainer does.
    main_process = is_main_process()

    manifest = (
        write_manifest(cfg, run_dir, split_file=split_file, command=command)
        if main_process
        else None
    )

    model = build_model(cfg.model)
    if cfg.train.init_from:
        # Weights only, deliberately: a warm start is a new training schedule from
        # a trained initialisation, not a resume. Carrying the optimiser and
        # scheduler state over would put the continuation at the tail of the
        # previous run's cosine decay, where its effective learning rate is near
        # zero and the stage cannot move.
        start = resolve_run_path(cfg.train.init_from, cfg)
        if not start.is_file():
            raise FileNotFoundError(f"train.init_from checkpoint not found: {start}")
        load_model_weights(model, start)
    if cfg.model.evidence.kind != "none":
        # N2. The prior is this run's training ages and nothing else: no validation image,
        # no held-out fold. Set after any warm start, whose checkpoint carries another
        # run's prior. Every rank computes the same vector, and it is saved with the
        # weights, so prediction and a resumed run read it back from the checkpoint.
        from ..losses.targets import centers_for
        from ..models.evidence import age_log_prior

        evidence = cfg.model.evidence
        model.set_age_prior(age_log_prior(
            [r.age for r in table.rows if r.subset == "train"], centers_for(cfg.model.bins),
            bandwidth=evidence.prior_bandwidth, floor=evidence.prior_floor,
        ))

    objective = build_objective(cfg)
    teacher = build_teacher(cfg) if cfg.loss.teacher_checkpoint else None

    # W&B watches the run; the run directory records it. The tracker is inert on
    # every rank but the first, disables itself on any failure, and is closed by
    # the `with` even when training raises -- so a crashed cell shows as crashed
    # on the dashboard rather than as still training.
    with open_tracker(
        cfg, run_dir=run_dir, manifest=manifest, resume=resume, main_process=main_process
    ) as tracker:
        trainer = Trainer(
            cfg,
            model,
            objective,
            train_loader,
            val_loader,
            run_dir=run_dir,
            n_train=n_train,
            on_epoch_end=tracker.log_epoch,
            teacher=teacher,
        )
        trainer.fit(resume=resume)

        state = trainer.checkpoints.state
        # The pixel branch is trained and never read at inference, so the network
        # a cell deploys is `parameters` minus these.
        local_head = getattr(model, "local_head", None)
        best_val_mae = state.best_score
        if cfg.train.selection_metric != "val_mae" and trainer.history:
            matched = [r.val_mae for r in trainer.history if r.epoch == state.best_epoch]
            if matched:
                best_val_mae = matched[0]
            else:
                best_val_mae = min(r.val_mae for r in trainer.history)
        summary = {
            "run_dir": str(run_dir),
            "split_file": str(split_file),
            "n_train": n_train,
            "epochs_run": state.epoch + 1,
            "parameters": count_parameters(model, trainable_only=False),
            "trainable_parameters": count_parameters(model),
            "auxiliary_parameters": (
                count_parameters(local_head, trainable_only=False) if local_head is not None else 0
            ),
            "steps_per_epoch": trainer.steps_per_epoch,
            "num_processes": trainer.accelerator.num_processes,
            "selection_metric": cfg.train.selection_metric,
            "best_epoch": state.best_epoch,
            "best_score": state.best_score,
            "best_val_mae": best_val_mae,
            "best_checkpoint": str(trainer.checkpoints.best_path),
            "wandb": tracker.info(),
        }

        # Persisted, not just returned: when this run was started by
        # `accelerate launch`, the process that wants the summary is the parent,
        # and a return value does not cross a process boundary.
        if main_process:
            write_json(run_dir / SUMMARY_NAME, summary)

        tracker.log_summary({k: v for k, v in summary.items() if k != "wandb"})
        # After the summary is written, so the uploaded copy is the final one.
        tracker.log_provenance_artifact()
        tracker.log_checkpoint_artifact(
            trainer.checkpoints.best_path, best_val_mae=state.best_score
        )

    # Tears down the process group. Without it every rank exits with a
    # "destroy_process_group() was not called" warning and NCCL is left to be
    # cleaned up by process teardown.
    trainer.accelerator.end_training()
    return summary
