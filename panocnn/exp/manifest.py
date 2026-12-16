"""The run manifest: everything needed to trust, and to repeat, one run.

ch03:1303-1332 specifies the contents. The parts that do real work later are the
digests: ``metadata_sha256``, ``image_listing_sha256``, and ``split_sha256`` are
what let :mod:`panocnn.exp.isolation` prove that two ablation arms read the same
data. Without them, "same source images" is an assertion; with them it is a check.

The image listing is hashed by (relative name, size) rather than by content --
5,000 files, and the question being asked is "did the image set change", not
"did a pixel change".
"""

from __future__ import annotations

import datetime as _dt
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig, config_hash, snapshot, to_dict
from ..utils import sha256_file, sha256_listing, write_json

__all__ = ["build_manifest", "write_manifest", "git_info", "environment_info"]


def _utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


# A diff longer than this is truncated in the manifest. The point of recording it
# is to make a dirty run reconstructible; a multi-megabyte binary diff defeats
# that while making the manifest unreadable.
MAX_DIFF_CHARS = 200_000


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            # Explicit UTF-8 with replacement: a repository containing binary or
            # non-UTF-8 files otherwise raises inside the reader thread on
            # Windows, where the default codec is cp1252.
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or result.stdout is None:
        return None
    return result.stdout.strip()


def git_info(repo_root: str | Path, *, include_diff: bool = True) -> dict[str, Any]:
    """Commit, dirty flag, and (optionally) the uncommitted diff.

    A dirty tree is recorded rather than refused: research runs legitimately
    happen mid-edit. Recording the diff is what makes such a run reconstructible
    afterwards instead of merely labelled.
    """
    root = Path(repo_root)
    status = _run_git(["status", "--porcelain"], root)

    info: dict[str, Any] = {
        "commit": _run_git(["rev-parse", "HEAD"], root),
        "branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "dirty": bool(status) if status is not None else None,
        "status": status,
    }
    if include_diff and status:
        diff = _run_git(["diff"], root)
        if diff and len(diff) > MAX_DIFF_CHARS:
            info["diff"] = diff[:MAX_DIFF_CHARS]
            info["diff_truncated"] = True
        else:
            info["diff"] = diff
    return info


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "utc_time": _utc_now(),
    }

    def _version(name: str) -> str | None:
        try:
            module = __import__(name)
        except ImportError:
            return None
        return getattr(module, "__version__", None)

    for name in ("torch", "timm", "accelerate", "numpy", "pandas", "cv2", "albumentations", "wandb"):
        info[f"{name}_version"] = _version(name)

    try:
        import torch

        info["cuda_version"] = torch.version.cuda
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_names"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    except ImportError:  # pragma: no cover
        pass

    return info


def _wandb_run_id(cfg: ExperimentConfig) -> str:
    # Deferred: importing this module must not drag in `panocnn.train`, which
    # imports torch at module scope. The rule is not duplicated here -- one
    # definition, so the id in the manifest is the id the run opens.
    from ..train.tracking import wandb_run_id

    return wandb_run_id(cfg)


def _image_listing(cache_dir: Path) -> dict[str, Any]:
    if not cache_dir.is_dir():
        return {"image_dir": str(cache_dir), "image_count": None, "image_listing_sha256": None}
    files = sorted(cache_dir.glob("*.jpg"))
    return {
        "image_dir": str(cache_dir),
        "image_count": len(files),
        "image_listing_sha256": sha256_listing(files, root=cache_dir),
    }


def build_manifest(
    cfg: ExperimentConfig,
    *,
    run_dir: str | Path,
    split_file: str | Path | None = None,
    repo_root: str | Path | None = None,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble the manifest for one run."""
    run_dir = Path(run_dir)
    repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]

    metadata_csv = Path(cfg.paths.metadata_csv)
    cache_dir = Path(cfg.paths.cache_dir)

    patches: dict[str, Any] = {}
    if cfg.model.patches.kind != "none":
        # N1. The tiles live outside the image cache, so the cache digest cannot see them.
        record = Path(cfg.paths.patch_root) / "patch_manifest.json"
        patches = {"patch_manifest_sha256": sha256_file(record) if record.is_file() else None}

    manifest: dict[str, Any] = {
        "run_id": cfg.id,
        "run_dir": str(run_dir),
        "utc_time": _utc_now(),
        "command": command if command is not None else list(sys.argv),
        "seed": cfg.seed,
        "config_hash": config_hash(cfg),
        "declared_factor": cfg.declared_factor,
        "reference_config": cfg.reference_config,
        "git": git_info(repo_root, include_diff=cfg.logging.save_git_diff),
        "environment": environment_info(),
        "data": {
            "metadata_csv": str(metadata_csv),
            "metadata_sha256": sha256_file(metadata_csv) if metadata_csv.is_file() else None,
            **_image_listing(cache_dir),
            "image_height": cfg.data.image_height,
            "image_width": cfg.data.image_width,
            **patches,
        },
        "split": {
            "protocol": cfg.split.protocol,
            "seed": cfg.split.seed,
            "fold": cfg.split.fold,
            # A8 varies this and nothing else about the split. Recorded here
            # because `split_sha256` cannot carry it: the file on disk is the
            # full split either way, and the reduction is applied when the run
            # resolves it.
            "train_fraction": cfg.split.train_fraction,
            "file": str(split_file) if split_file else None,
            "split_sha256": (
                sha256_file(split_file) if split_file and Path(split_file).is_file() else None
            ),
        },
        "checkpoint_policy": {
            "selection_metric": cfg.train.selection_metric,
            "selection_mode": cfg.train.selection_mode,
            "early_stopping_patience": cfg.train.early_stopping_patience,
            "best_name": "best.pt",
            "latest_name": "latest.pt",
        },
        # The dashboard side of this run, recorded in the file-based record so
        # the two can be pointed at each other. The id is derived, not read back
        # from W&B, so it is known before the run starts and stays the same when
        # a later session resumes it.
        "monitoring": {
            "wandb": cfg.logging.wandb,
            "project": cfg.logging.project,
            "entity": cfg.logging.entity,
            "group": cfg.logging.group,
            "mode": cfg.logging.mode,
            "run_id": _wandb_run_id(cfg),
        },
        "training": {
            "epochs": cfg.train.epochs,
            "batch_size": cfg.train.batch_size,
            "grad_accumulation": cfg.train.grad_accumulation,
            "num_processes": cfg.train.num_processes,
            "effective_batch_size": cfg.train.effective_batch_size,
            "precision": cfg.train.precision,
        },
        "config": to_dict(cfg),
    }
    return manifest


def write_manifest(cfg: ExperimentConfig, run_dir: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Write ``manifest.json`` and ``config.snapshot.yaml`` into the run directory."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(cfg, run_dir=run_dir, **kwargs)
    write_json(run_dir / "manifest.json", manifest)
    snapshot(cfg, run_dir)
    return manifest
