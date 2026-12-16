"""Starting a training run on the processes its configuration asks for.

The loop is written once and runs unchanged on one GPU or eight. What cannot be
written once is *who starts it*: distributed training needs `accelerate launch`
to be the entry point of the worker processes, and by the time
:func:`~panocnn.train.run.run_training` is executing, the process that would
have been forked is already the only one there is.

So the topology lives in the configuration -- ``train.num_processes``, which the
protocol locks into the effective batch of 64 and which
``panocnn.exp.isolation`` treats as a locked key -- and this module turns it into
a launch. A cell that declares two processes gets two processes, whether it was
started by `run-sweep`, by `panocnn train`, or by a notebook, and the run
manifest records the topology that actually ran.

The re-entrancy guard is what keeps that from recursing: the worker processes
`accelerate launch` starts run the same CLI, and they must train rather than
launch again.

Only the training stage is distributed. Prediction, evaluation, aggregation and
reporting stay single-process -- they write files, and two ranks writing one CSV
is a corrupted CSV, not a faster one.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig, to_dict
from ..utils import read_json, write_yaml

__all__ = [
    "SUMMARY_NAME",
    "LaunchError",
    "inside_accelerate",
    "is_main_process",
    "accelerate_argv",
    "launch_training",
]

# Written by `panocnn train` so a launched run can report back to its parent.
SUMMARY_NAME = "training.json"

# Set by `accelerate launch` (and by torchrun) in every worker it starts.
WORKER_MARKERS = ("LOCAL_RANK", "ACCELERATE_TORCH_DEVICE", "ACCELERATE_MIXED_PRECISION")


class LaunchError(RuntimeError):
    """Raised when the requested topology cannot be run as specified."""


def inside_accelerate(env: dict[str, str] | None = None) -> bool:
    """True when this process is already one of the workers."""
    environment = os.environ if env is None else env
    return any(marker in environment for marker in WORKER_MARKERS)


def is_main_process() -> bool:
    """Rank 0, or the only rank there is.

    Reads the distributed environment without building an ``Accelerator``, so
    the answer is available before the loop exists -- which is when the manifest
    is written and the command line is echoed.
    """
    try:
        from accelerate import PartialState

        return bool(PartialState().is_main_process)
    except Exception:  # noqa: BLE001 - no distributed environment means one process
        return True


def accelerate_argv(cfg: ExperimentConfig) -> list[str]:
    """The `accelerate launch` flags implied by the configuration.

    Derived, not configured. A second place to write "two GPUs, fp16" is a
    second place for it to disagree with the batch arithmetic the protocol
    checks.
    """
    argv = [
        "--num_processes",
        str(cfg.train.num_processes),
        "--num_machines",
        "1",
        "--mixed_precision",
        cfg.train.precision,
        "--dynamo_backend",
        "no",
    ]
    if cfg.train.num_processes > 1:
        argv.insert(0, "--multi_gpu")
    return argv


def _check_devices(cfg: ExperimentConfig) -> None:
    """Refuse a topology the machine cannot provide.

    Running two processes on one GPU is not an error accelerate reports; it is a
    run that trains at half speed, or dies on out-of-memory an hour in. And
    quietly training a cell with fewer processes than it declares would break
    the effective batch of 64 that every other cell used, which is exactly the
    comparability `train.num_processes` is a locked key to protect.
    """
    import torch

    wanted = cfg.train.num_processes
    available = torch.cuda.device_count()
    if available >= wanted:
        return

    raise LaunchError(
        f"{cfg.id} declares train.num_processes={wanted} but this machine exposes "
        f"{available} CUDA device(s). Pick the accelerator this campaign was launched "
        f"with, or re-balance the effective batch of 64 for every cell at once, e.g. "
        f"train.num_processes={max(available, 1)} "
        f"train.grad_accumulation={64 // (cfg.train.batch_size * max(available, 1))}. "
        "Mixing topologies across cells is reported as confounded."
    )


def launch_training(
    cfg: ExperimentConfig,
    *,
    run_dir: str | Path,
    resume: bool = False,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Train one cell on ``cfg.train.num_processes`` processes.

    Single-process configurations, and the workers of a distributed one, train
    in this process. Everything else re-enters the CLI under `accelerate launch`
    and waits.
    """
    from .run import run_training

    run_dir = Path(run_dir)

    if cfg.train.num_processes <= 1 or inside_accelerate():
        return run_training(cfg, run_dir=run_dir, resume=resume, command=command)

    _check_devices(cfg)

    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / SUMMARY_NAME
    summary_path.unlink(missing_ok=True)

    # The workers are handed the resolved configuration, not the file the cell
    # came from plus its overrides. One resolution, one hash, no chance of the
    # ranks disagreeing about what they are training.
    config_path = run_dir / "config.launch.yaml"
    write_yaml(config_path, to_dict(cfg))

    argv = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        *accelerate_argv(cfg),
        "-m",
        "panocnn",
        "train",
        "--config",
        str(config_path),
        "--run-dir",
        str(run_dir),
        *(["--resume"] if resume else []),
    ]

    # The package is importable here, so it must be importable in the worker --
    # a notebook that put the repository on sys.path did not put it on PYTHONPATH.
    env = dict(os.environ)
    package_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join([package_root, env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )

    print(" ".join(argv), flush=True)
    completed = subprocess.run(argv, env=env, check=False)
    if completed.returncode != 0:
        raise LaunchError(
            f"{cfg.id}: accelerate launch exited {completed.returncode}. "
            f"The worker log is above; {run_dir / 'history.csv'} shows how far it got, "
            "and re-running with --resume continues from the last epoch."
        )

    if not summary_path.is_file():
        raise LaunchError(
            f"{cfg.id}: the launched run wrote no {SUMMARY_NAME}, so it did not finish "
            "its training call cleanly."
        )
    return read_json(summary_path)
