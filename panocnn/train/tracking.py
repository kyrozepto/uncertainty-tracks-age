"""Weights & Biases monitoring for a training run.

Every number this module sends is one the run directory already holds. That
ordering is deliberate: ``history.csv``, ``manifest.json`` and ``metrics_test.json``
are the record the thesis is written from, and W&B is the *view* of a campaign
that is being trained across twelve time-capped Kaggle sessions. A dashboard
outage must therefore cost a curve to watch and nothing else, which is why every
call below is wrapped: a tracker that cannot start, cannot log, or cannot upload
disables itself and the epoch loop continues.

Four properties make this usable as research monitoring rather than decoration:

*Deterministic run identity.* The W&B run id is derived from the cell id and the
configuration hash (:func:`wandb_run_id`), so the session that trains ``A1_K401``
to epoch 30 and the session that resumes it three days later write to the *same*
W&B run. Left to W&B's default -- a fresh random id per process -- a 22-cell
campaign resumed four times would appear as up to 88 unrelated runs, and the
"resume" the checkpoint manager performs so carefully would be invisible.

*The configuration, flattened.* ``wandb.config`` holds every leaf of the resolved
config under its dotted name, plus the config hash and the declared factor. That
is what makes W&B's group-by and parallel-coordinate views work on the ablation
axes -- ``model.bins.k``, ``model.sigma.sigma_max``, ``data.image_height`` -- and
what lets the dashboard be checked against ``config.snapshot.yaml``.

*Provenance, not just metrics.* The manifest's digests (metadata, image listing,
split) and the git commit travel with the run, so a curve on the dashboard can be
traced to the data and the code that produced it without opening the run
directory.

*One writer.* Under ``accelerate launch`` every rank executes the training call.
Only rank 0 logs, for the same reason only rank 0 writes ``history.csv``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig, config_hash, flatten, to_dict

__all__ = [
    "wandb_run_id",
    "RunTracker",
    "open_tracker",
    "held_out_summary",
    "log_held_out_metrics",
    "log_campaign_summary",
    "sync_offline_runs",
]

# Files worth keeping next to the metrics. Small, textual, and each one answers a
# question a reviewer asks about a curve: what was configured, what data was
# read, what varied against the reference, and what the epochs actually did.
PROVENANCE_FILES = (
    "manifest.json",
    "config.snapshot.yaml",
    "isolation.json",
    "history.csv",
    "training.json",
)

_ID_ALLOWED = re.compile(r"[^A-Za-z0-9_.-]")


def wandb_run_id(cfg: ExperimentConfig) -> str:
    """A stable W&B run id for this cell.

    ``<cell id>-<first 8 of the config hash>``. Stable across sessions and
    machines, because the config hash deliberately excludes ``logging.*``,
    ``paths.*`` and ``id`` -- so a resumed run reattaches -- and distinct between
    two cells that share an id but not a configuration, so an edited cell starts
    a new run rather than silently continuing the old one's curve.
    """
    return f"{_ID_ALLOWED.sub('-', cfg.id)}-{config_hash(cfg)[:8]}"


def _resolve_mode(cfg: ExperimentConfig) -> str:
    """``online``, ``offline`` or ``disabled``, after the environment has spoken.

    ``WANDB_MODE`` wins if it is set, because that is what the Kaggle launcher
    sets when the API-key secret is missing. Otherwise an online run with no key
    would block on an interactive login prompt in a headless session, so it is
    downgraded to offline: the run is still recorded and can be uploaded later
    with ``wandb sync``.
    """
    forced = os.environ.get("WANDB_MODE", "").strip().lower()
    if forced in {"online", "offline", "disabled", "run", "dryrun"}:
        return {"run": "online", "dryrun": "offline"}.get(forced, forced)

    if cfg.logging.mode == "online" and not os.environ.get("WANDB_API_KEY"):
        print("W&B: no WANDB_API_KEY in the environment; logging offline.", flush=True)
        return "offline"
    return cfg.logging.mode


def _auto_tags(cfg: ExperimentConfig) -> list[str]:
    """Tags that describe the arm, so the dashboard can be filtered by method."""
    tags = [
        f"protocol-{cfg.split.protocol}",
        f"head-{cfg.model.head.kind}",
        f"sigma-{cfg.model.sigma.mode}",
        f"loss-{cfg.loss.name}",
    ]
    if cfg.split.fold is not None:
        tags.append(f"fold-{cfg.split.fold}")
    if cfg.model.ambiguity.kind != "none":
        tags.append(f"ambiguity-{cfg.model.ambiguity.kind}")
    if cfg.model.literature.kind != "none":
        tags.append(f"literature-{cfg.model.literature.kind}")
    if cfg.declared_factor:
        tags.append(f"factor-{cfg.declared_factor}")
    return tags + [str(t) for t in cfg.logging.tags]


def _provenance(manifest: dict[str, Any] | None) -> dict[str, Any]:
    """The manifest fields worth carrying into ``wandb.config``.

    Flat keys under ``provenance.``: W&B's run table can sort and group on these,
    which is how "which of these runs read the same split" gets answered from the
    dashboard rather than by diffing files.
    """
    if not manifest:
        return {}

    git = manifest.get("git") or {}
    data = manifest.get("data") or {}
    split = manifest.get("split") or {}
    environment = manifest.get("environment") or {}

    values = {
        "provenance.git_commit": git.get("commit"),
        "provenance.git_branch": git.get("branch"),
        "provenance.git_dirty": git.get("dirty"),
        "provenance.metadata_sha256": data.get("metadata_sha256"),
        "provenance.image_listing_sha256": data.get("image_listing_sha256"),
        "provenance.image_count": data.get("image_count"),
        "provenance.split_sha256": split.get("split_sha256"),
        "provenance.split_file": split.get("file"),
        "provenance.torch_version": environment.get("torch_version"),
        "provenance.gpu_names": environment.get("gpu_names"),
    }
    return {k: v for k, v in values.items() if v is not None}


class RunTracker:
    """One W&B run, or a no-op that looks exactly like one.

    Construct through :func:`open_tracker`. Every public method is safe to call
    on a disabled tracker, and none of them raises: monitoring is not allowed to
    end a training run.
    """

    def __init__(self, cfg: ExperimentConfig, run_dir: Path, *, enabled: bool = True) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.enabled = enabled
        self.run: Any = None
        self._wandb: Any = None
        self._best: float | None = None
        self._best_crps: float | None = None
        self._best_qcrps: float | None = None

    # -- lifecycle -------------------------------------------------------

    def start(self, *, manifest: dict[str, Any] | None = None, resume: bool = False) -> None:
        if not self.enabled:
            return

        try:
            import wandb
        except ImportError:
            print("W&B: wandb is not installed; monitoring disabled.", flush=True)
            self.enabled = False
            return

        cfg = self.cfg
        mode = _resolve_mode(cfg)
        if mode == "disabled":
            self.enabled = False
            return

        # The W&B service can take a while to come up on a cold Kaggle session,
        # and its default wait is short enough to fail a run that would have
        # started fine. Only set when the operator has not chosen a value.
        os.environ.setdefault("WANDB__SERVICE_WAIT", "300")

        config = flatten(to_dict(cfg))
        config.update(
            {
                "config_hash": config_hash(cfg),
                "declared_factor": cfg.declared_factor,
                "reference_config": cfg.reference_config,
                "resumed": bool(resume),
                **_provenance(manifest),
            }
        )

        try:
            self.run = wandb.init(
                project=cfg.logging.project,
                entity=cfg.logging.entity,
                group=cfg.logging.group,
                job_type=cfg.logging.job_type,
                name=cfg.logging.run_name or cfg.id,
                tags=_auto_tags(cfg),
                mode=mode,
                dir=str(self.run_dir),
                id=wandb_run_id(cfg),
                # The whole point of the deterministic id: a session that picks
                # up `latest.pt` continues the run it belongs to instead of
                # opening a second one for the same cell.
                resume="allow",
                config=config,
                reinit=True,
            )
        except Exception as exc:  # noqa: BLE001 - any failure means "train without it"
            print(f"W&B: init failed ({exc}); monitoring disabled.", flush=True)
            self.enabled = False
            return

        self._wandb = wandb
        self._define_metrics()
        print(f"W&B: {mode} run {wandb_run_id(cfg)} ({self.url or 'no url'})", flush=True)

    def _define_metrics(self) -> None:
        """Epoch is the x-axis, and the selection metric summarises as its minimum.

        Without this the run summary holds the *last* value of every metric,
        which for an early-stopped run is by construction not the epoch the
        checkpoint was taken from -- so the dashboard's leaderboard would rank
        cells by a number no report ever quotes.
        """
        try:
            self._wandb.define_metric("epoch")
            self._wandb.define_metric("*", step_metric="epoch")
            self._wandb.define_metric("val/mae", summary="min")
            self._wandb.define_metric("val/crps", summary="min")
            self._wandb.define_metric("val/qcrps", summary="min")
            self._wandb.define_metric("val/loss", summary="min")
            self._wandb.define_metric("train/loss", summary="min")
        except Exception as exc:  # noqa: BLE001
            print(f"W&B: define_metric failed ({exc}); summaries will hold last values.", flush=True)

    # -- per epoch -------------------------------------------------------

    def log_epoch(self, result: Any) -> None:
        """Called by the trainer at the end of every epoch (:class:`EpochResult`).

        Metric names are namespaced so W&B groups the panels the way the run is
        read: train curves together, validation curves together, learning rates
        together.
        """
        if not self.enabled or self.run is None:
            return

        metrics: dict[str, Any] = {
            "epoch": result.epoch,
            "train/loss": result.train_loss,
            "val/loss": result.val_loss,
            "val/mae": result.val_mae,
            "time/epoch_seconds": result.seconds,
        }
        metrics.update({f"train/{k}": v for k, v in result.components.items()})
        # The loss parts and the width diagnostics, measured under the conditions
        # the checkpoint is selected in. For the distributional models this is
        # where the run is actually read: `val/kl` against `val/l1` is the scale
        # argument, and `val/sigma_saturated_frac` is whether the adaptive width
        # is still a variable or has become a constant.
        metrics.update({f"val/{k}": v for k, v in getattr(result, "val_components", {}).items()})
        metrics.update({f"lr/{k}": v for k, v in result.learning_rates.items()})

        if self._best is None or result.val_mae < self._best:
            self._best = result.val_mae
            metrics["best/epoch"] = result.epoch
        metrics["best/val_mae"] = self._best
        val_comp = getattr(result, "val_components", {})
        if "crps" in val_comp:
            if self._best_crps is None or val_comp["crps"] < self._best_crps:
                self._best_crps = val_comp["crps"]
            metrics["best/val_crps"] = self._best_crps
        if "qcrps" in val_comp:
            if self._best_qcrps is None or val_comp["qcrps"] < self._best_qcrps:
                self._best_qcrps = val_comp["qcrps"]
            metrics["best/val_qcrps"] = self._best_qcrps

        try:
            # No explicit `step=`. The x-axis is `epoch`, declared as the step
            # metric in `_define_metrics`, so the curve is right without one --
            # and wandb's internal step is left to increment on its own.
            #
            # Passing step=epoch instead ties the run to a counter that only ever
            # increases: a run that reattaches by deterministic id at internal
            # step 55 and then trains from epoch 0 -- a session whose checkpoints
            # were not staged, so training restarted while the W&B run did not --
            # logs every epoch below the current step, and wandb silently drops
            # all of them ("Tried to log to step 0 that is less than the current
            # step 55"). The metrics that matter are on disk either way, but the
            # dashboard is what the campaign is watched from.
            self.run.log(metrics)
        except Exception as exc:  # noqa: BLE001
            print(f"W&B: log failed at epoch {result.epoch} ({exc}); monitoring disabled.", flush=True)
            self.enabled = False

    # -- finish ----------------------------------------------------------

    def log_summary(self, summary: dict[str, Any], *, prefix: str = "run/") -> None:
        """Attach the run's outcome -- best epoch, best score, topology."""
        if not self.enabled or self.run is None:
            return
        try:
            for key, value in summary.items():
                self.run.summary[f"{prefix}{key}"] = value
        except Exception as exc:  # noqa: BLE001
            print(f"W&B: summary update failed ({exc}).", flush=True)

    def log_provenance_artifact(self) -> None:
        """Upload the small textual record of the run alongside its metrics."""
        if not self.enabled or self.run is None or not self.cfg.logging.log_artifacts:
            return

        present = [name for name in PROVENANCE_FILES if (self.run_dir / name).is_file()]
        if not present:
            return
        try:
            artifact = self._wandb.Artifact(
                f"{_ID_ALLOWED.sub('-', self.cfg.id)}-provenance",
                type="run-provenance",
                metadata={"config_hash": config_hash(self.cfg)},
            )
            for name in present:
                artifact.add_file(str(self.run_dir / name), name=name)
            self.run.log_artifact(artifact)
        except Exception as exc:  # noqa: BLE001
            print(f"W&B: provenance artifact failed ({exc}).", flush=True)

    def log_checkpoint_artifact(self, path: str | Path, *, best_val_mae: float | None) -> None:
        """Upload ``best.pt``. Off by default -- 22 cells of weights is a lot of
        upload for a session that is already time-capped, and the checkpoint the
        report needs is the one in the run directory."""
        if not self.enabled or self.run is None or not self.cfg.logging.log_checkpoint:
            return

        path = Path(path)
        if not path.is_file():
            return
        try:
            artifact = self._wandb.Artifact(
                f"{_ID_ALLOWED.sub('-', self.cfg.id)}-model",
                type="model",
                metadata={"config_hash": config_hash(self.cfg), "best_val_mae": best_val_mae},
            )
            artifact.add_file(str(path), name="best.pt")
            self.run.log_artifact(artifact)
        except Exception as exc:  # noqa: BLE001
            print(f"W&B: checkpoint artifact failed ({exc}).", flush=True)

    def finish(self, exit_code: int = 0) -> None:
        """Close the run, marking it crashed when training raised.

        A run left open is a run that shows as still training on the dashboard
        after the Kaggle session that owned it has been reclaimed.
        """
        if self.run is None:
            return
        try:
            self._wandb.finish(exit_code=exit_code)
        except Exception as exc:  # noqa: BLE001
            print(f"W&B: finish failed ({exc}).", flush=True)
        finally:
            self.run = None

    # -- description -----------------------------------------------------

    @property
    def url(self) -> str | None:
        try:
            return self.run.get_url() if self.run is not None else None
        except Exception:  # noqa: BLE001
            return None

    def info(self) -> dict[str, Any]:
        """What the run directory records about the W&B side of this run."""
        return {
            "enabled": bool(self.enabled and self.run is not None),
            "run_id": wandb_run_id(self.cfg),
            "project": self.cfg.logging.project,
            "entity": self.cfg.logging.entity,
            "group": self.cfg.logging.group,
            "url": self.url,
        }

    # -- context manager -------------------------------------------------

    def __enter__(self) -> RunTracker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.finish(exit_code=0 if exc_type is None else 1)
        return False


def held_out_summary(metrics: dict[str, Any], subset: str = "test") -> dict[str, Any]:
    """Flatten an ``evaluate_rows`` payload into summary keys.

    Kept apart from the upload so the naming is testable without a W&B run, and
    so it is obvious what does *not* travel: the per-sample table stays on disk,
    and the bootstrap intervals and calibration report belong to the reporting
    layer, which reads files.
    """
    flat: dict[str, Any] = {}
    for key, value in (metrics.get("aggregate") or {}).items():
        flat[f"{subset}/{key}"] = value

    # Per-bucket MAE, because the aggregate hides exactly the pattern this
    # dataset is expected to show: the oldest groups are the least represented
    # and the largest error (ch03:1475).
    for row in metrics.get("buckets") or []:
        flat[f"{subset}/mae_{row['bucket']}"] = row["mae"]

    if "saturation_fraction" in metrics:
        flat[f"{subset}/sigma_saturated_frac"] = metrics["saturation_fraction"]

    # Coverage, when the cell predicts a width. Exploratory (ch03:1582-1614
    # registers the width diagnostics as correlations), which is why only the
    # aggregate levels travel: the per-bucket coverage and the reliability
    # deciles are a table, and a table belongs in the report, not in a run
    # summary that gets sorted next to registered quantities.
    calibration = metrics.get("calibration") or {}
    if calibration.get("available"):
        for row in calibration.get("coverage") or []:
            flat[f"{subset}/coverage_z{row['z']:g}"] = row["empirical"]
            if row["z"] == 1.96:
                flat[f"{subset}/coverage_gap_z1.96"] = row["gap"]
    return flat


def log_held_out_metrics(
    cfg: ExperimentConfig,
    *,
    run_dir: str | Path,
    metrics: dict[str, Any],
    subset: str = "test",
    main_process: bool = True,
) -> None:
    """Attach the held-out result to the run whose curve produced it.

    Prediction and evaluation run after training has finished, in the parent
    process -- by which time the W&B run the epochs went to has been closed, and
    on Kaggle the training may have happened in a subprocess entirely. Because
    the run id is derived rather than random, the run can simply be reopened:
    without this the dashboard would carry every training curve of the campaign
    and none of the numbers the campaign is judged on.
    """
    tracker = open_tracker(cfg, run_dir=run_dir, resume=True, main_process=main_process)
    try:
        tracker.log_summary(held_out_summary(metrics, subset), prefix="")
    finally:
        tracker.finish()


def sync_offline_runs(root: str | Path) -> list[str]:
    """Upload any offline runs written under ``root``. Returns what was synced.

    A session that started without the API-key secret still records everything,
    into ``<run_dir>/wandb/offline-run-*``. Because the run id is deterministic,
    syncing those directories later lands the epochs in the same W&B run the
    online sessions of that cell wrote to, rather than in a parallel copy.

    Does nothing without a key, which is the state that produced the offline runs
    in the first place.
    """
    import subprocess

    root = Path(root)
    if not os.environ.get("WANDB_API_KEY"):
        print("W&B: no API key; leaving offline runs on disk.", flush=True)
        return []

    pending = sorted(str(p) for p in root.glob("**/wandb/offline-run-*") if p.is_dir())
    synced: list[str] = []
    for directory in pending:
        # WANDB_MODE would otherwise be inherited as "offline" by `wandb sync`
        # itself, which is how an upload silently does nothing.
        env = {**os.environ, "WANDB_MODE": "online"}
        result = subprocess.run(
            ["wandb", "sync", directory], env=env, capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            synced.append(directory)
        else:
            print(f"W&B: sync failed for {directory}: {result.stderr.strip()}", flush=True)

    print(f"W&B: synced {len(synced)}/{len(pending)} offline run(s).", flush=True)
    return synced


def log_campaign_summary(
    *,
    project: str,
    group: str,
    run_id: str,
    run_name: str,
    run_dir: str | Path,
    summary: dict[str, Any],
    tables: dict[str, tuple[list[str], list[list[Any]]]] | None = None,
    artifact_files: dict[str, str | Path] | None = None,
    tags: list[str] | None = None,
    config: dict[str, Any] | None = None,
    entity: str | None = None,
    enabled: bool = True,
) -> bool:
    """Log a campaign-level forensic evaluation summary, tables and artifacts to W&B.

    Fault-tolerant: returns False without raising if wandb is disabled, missing,
    or fails to connect. Uses deterministic ``run_id`` with ``resume='allow'`` so
    repeated report updates overwrite the same dashboard summary cleanly.
    """
    if not enabled:
        return False
    try:
        import wandb
    except ImportError:
        print("W&B: wandb is not installed; campaign summary skipped.", flush=True)
        return False

    forced = os.environ.get("WANDB_MODE", "").strip().lower()
    if forced in {"online", "offline", "disabled", "run", "dryrun"}:
        mode = {"run": "online", "dryrun": "offline"}.get(forced, forced)
    elif not os.environ.get("WANDB_API_KEY"):
        mode = "offline"
    else:
        mode = "online"
    if mode == "disabled":
        return False

    os.environ.setdefault("WANDB__SERVICE_WAIT", "300")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run = None
    try:
        run = wandb.init(
            project=project,
            entity=entity,
            group=group,
            job_type="eval-summary",
            name=run_name,
            id=_ID_ALLOWED.sub("-", run_id),
            resume="allow",
            mode=mode,
            dir=str(run_dir),
            tags=list(tags or []),
            config=dict(config or {}),
            reinit=True,
        )
        for key, value in summary.items():
            run.summary[key] = value
        payload: dict[str, Any] = {}
        for name, (columns, rows) in (tables or {}).items():
            payload[name] = wandb.Table(columns=columns, data=rows)
        if payload:
            run.log(payload)
        if artifact_files:
            artifact = wandb.Artifact(f"{_ID_ALLOWED.sub('-', run_id)}-report", type="eval-report")
            added = 0
            for alias, path in artifact_files.items():
                p = Path(path)
                if p.is_file():
                    artifact.add_file(str(p), name=alias)
                    added += 1
            if added:
                run.log_artifact(artifact)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"W&B: campaign summary upload failed ({exc}).", flush=True)
        return False
    finally:
        if run is not None:
            try:
                wandb.finish(exit_code=0)
            except Exception:  # noqa: BLE001
                pass


def open_tracker(
    cfg: ExperimentConfig,
    *,
    run_dir: str | Path,
    manifest: dict[str, Any] | None = None,
    resume: bool = False,
    main_process: bool = True,
) -> RunTracker:
    """The tracker for one run: started, or disabled and inert.

    Disabled when the cell asks for no W&B (``logging.wandb=false``, which is
    what the tests and any offline smoke run set) or when this process is not
    rank 0.
    """
    enabled = bool(cfg.logging.wandb) and main_process
    tracker = RunTracker(cfg, Path(run_dir), enabled=enabled)
    tracker.start(manifest=manifest, resume=resume)
    return tracker
