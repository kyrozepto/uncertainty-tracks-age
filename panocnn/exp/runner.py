"""Execute a sweep: verify first, then train, predict, and evaluate each cell.

Isolation is checked for every cell **before** anything trains. A sweep whose
arms differ in more than the factor they declare is a sweep whose results cannot
support a directional conclusion, and finding that out after the GPU time is
spent helps nobody.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..config import ExperimentConfig, config_hash
from ..utils import write_json
from .isolation import IsolationReport, verify_isolation
from .sweep import Cell, Sweep

__all__ = ["CellPlan", "plan_sweep", "verify_sweep", "run_sweep", "evaluate_run"]


@dataclass(frozen=True, slots=True)
class CellPlan:
    """What will happen for one cell, decided before anything runs."""

    cell: Cell
    cfg: ExperimentConfig
    isolation: IsolationReport | None
    reuses: str | None = None

    @property
    def needs_training(self) -> bool:
        return self.reuses is None

    def describe(self) -> str:
        if self.reuses:
            return f"{self.cell.id}: reuses {self.reuses}"
        status = f" [{self.isolation.status}]" if self.isolation else ""
        return f"{self.cell.id}: train{status}"


def plan_sweep(sweep: Sweep, extra_overrides: tuple[str, ...] = ()) -> list[CellPlan]:
    """Resolve every cell and check it against the group's reference."""
    reference_cell = sweep.reference()
    reference_cfg = (
        reference_cell.resolve(extra_overrides) if reference_cell is not None else None
    )

    plans: list[CellPlan] = []
    for cell in sweep.cells:
        cfg = cell.resolve(extra_overrides)
        isolation = (
            verify_isolation(cfg, reference_cfg, declared_factor=sweep.declared_factor)
            if reference_cfg is not None
            else None
        )
        plans.append(CellPlan(cell=cell, cfg=cfg, isolation=isolation, reuses=cell.reuse_run))
    return plans


def verify_sweep(sweep: Sweep, extra_overrides: tuple[str, ...] = ()) -> list[IsolationReport]:
    """Isolation reports for every cell that has a reference to compare against."""
    return [p.isolation for p in plan_sweep(sweep, extra_overrides) if p.isolation is not None]


def run_sweep(
    sweep: Sweep,
    *,
    only: tuple[str, ...] = (),
    extra_overrides: tuple[str, ...] = (),
    resume: bool = False,
    dry_run: bool = False,
    runs_dir: str | Path | None = None,
    strict_isolation: bool = True,
) -> dict[str, Any]:
    """Run the whole group, or the subset named by ``only``."""
    plans = plan_sweep(sweep, extra_overrides)
    if only:
        selected = {*only}
        unknown = selected - {p.cell.id for p in plans}
        if unknown:
            raise ValueError(f"--only names unknown cell(s): {sorted(unknown)}")
        plans = [p for p in plans if p.cell.id in selected]

    confounded = [p for p in plans if p.isolation and not p.isolation.is_isolated]
    if confounded and strict_isolation and not dry_run:
        details = "\n  ".join(p.isolation.explain() for p in confounded)  # type: ignore[union-attr]
        raise RuntimeError(
            "refusing to run a sweep with confounded cells; their results could not support a "
            f"directional conclusion:\n  {details}\n"
            "Fix the specification, or pass --allow-confounded to run them as reported "
            "exploratory cells."
        )

    results: list[dict[str, Any]] = []
    for plan in plans:
        entry: dict[str, Any] = {
            "cell_id": plan.cell.id,
            "config_hash": config_hash(plan.cfg),
            "reuses": plan.reuses,
            "isolation": plan.isolation.as_dict() if plan.isolation else None,
        }

        if dry_run:
            entry["planned_stages"] = list(sweep.stages) if plan.needs_training else []
            results.append(entry)
            continue

        if not plan.needs_training:
            results.append(entry)
            continue

        entry.update(_execute(plan, sweep, runs_dir=runs_dir, resume=resume))
        results.append(entry)

    outcome: dict[str, Any] = {
        "sweep_id": sweep.id,
        "layer": sweep.layer,
        "protocol": sweep.protocol,
        "cells": results,
        "trainings_required": sum(1 for p in plans if p.needs_training),
    }

    # Protocol B is not finished when its folds are: the deliverable is the
    # concatenation, and the pairing precondition has to be checked before the
    # comparison over it is read as paired (ch03:282, ch03:1654).
    if sweep.aggregate and not dry_run and not only:
        outcome["aggregate"] = _aggregate(sweep, runs_dir)

    return outcome


def _aggregate(sweep: Sweep, runs_dir: str | Path | None) -> dict[str, Any]:
    from ..eval.oof import OOFError, aggregate_oof

    base = Path(runs_dir) if runs_dir else Path(sweep.cells[0].resolve().paths.runs_dir)
    try:
        return aggregate_oof(sweep, base)
    except OOFError as exc:
        # A half-finished campaign is the normal state on a time-capped Kaggle
        # session, so this reports rather than discards the cells that did run.
        return {"status": "incomplete", "error": str(exc)}


def _execute(
    plan: CellPlan, sweep: Sweep, *, runs_dir: str | Path | None, resume: bool
) -> dict[str, Any]:
    """Run the requested stages for one cell, in order.

    Training is the only distributed stage: `launch_training` starts the
    processes the cell's configuration asks for. Everything after it writes
    files into the run directory and runs in this process alone, because two
    ranks writing one prediction table is a corrupted table, not a faster one.
    """
    from ..eval.predict import run_prediction
    from ..train.launch import launch_training

    cfg = _labelled(plan.cfg, sweep)
    run_dir = Path(runs_dir or cfg.paths.runs_dir) / cfg.id
    run_dir.mkdir(parents=True, exist_ok=True)

    if plan.isolation is not None:
        write_json(run_dir / "isolation.json", plan.isolation.as_dict())

    outcome: dict[str, Any] = {"run_dir": str(run_dir)}

    if "train" in sweep.stages:
        outcome["training"] = launch_training(cfg, run_dir=run_dir, resume=resume)
    if "predict" in sweep.stages:
        # The full K-vector per image is persisted for every cell that has one.
        # This has to be decided here, before the cell runs: recovering the
        # curves afterwards means reloading the checkpoint and running inference
        # again, which is the one thing the file-based downstream never does.
        # Logged in experiments/deviations.md. The scalar anchor predicts no
        # distribution, and asking for one there raises rather than writing an
        # empty file, so the head kind decides.
        distributional = cfg.model.head.kind == "distribution"
        outcome["predictions"] = str(
            run_prediction(
                cfg, run_dir=run_dir, subset="test", save_distributions=distributional
            )
        )
    if "evaluate" in sweep.stages:
        from ..train.tracking import log_held_out_metrics

        result = evaluate_run(cfg, run_dir)
        outcome["metrics"] = result["aggregate"]
        # The W&B run that holds this cell's training curve was closed when
        # training finished, and possibly in another process. Reopening it by its
        # derived id is what puts the held-out numbers beside the curve that
        # produced them instead of only in metrics_test.json.
        log_held_out_metrics(cfg, run_dir=run_dir, metrics=result, subset="test")

    return outcome


def _labelled(cfg: ExperimentConfig, sweep: Sweep) -> ExperimentConfig:
    """Tell the monitoring which group this cell belongs to.

    An arm is only readable on a dashboard next to the arms it is compared
    against, and the thing that defines that set is the sweep -- which the cell's
    own configuration does not name. Filled in here rather than written into each
    cell so the two cannot disagree, and carried through
    ``config.launch.yaml`` to the workers of a distributed run.

    Both labels are overwritten rather than filled in only when empty. A cell
    inherits its base model's ``logging`` block, so an ablation arm built on
    ``m2_dldl_fixed.yaml`` arrives here already carrying that model's name and
    group -- and every arm of such a sweep would report under the name of the
    model it varies, inside the group of the sweep it is not part of. The cell
    id and the sweep id are what the arm actually is.

    Safe to set after isolation has been verified: ``logging.*`` is ignored by
    the isolation diff and excluded from the config hash, so labelling a cell
    changes what it is called and nothing about what it is.
    """
    logging = replace(
        cfg.logging,
        group=sweep.id,
        run_name=cfg.id,
        tags=tuple(dict.fromkeys((*cfg.logging.tags, f"sweep-{sweep.id}", f"layer-{sweep.layer}"))),
    )
    return replace(cfg, logging=logging)


def evaluate_run(cfg: ExperimentConfig, run_dir: Path) -> dict[str, Any]:
    """Everything `panocnn evaluate` writes, for a cell run by the sweep engine.

    The two commands used to disagree: a campaign runs through here, not through
    that command, so the width saturation (ch03:1533) and the calibration read
    F0010 is written from were absent from every metrics file the campaign
    actually produced. Both are computed by the same functions the command calls.

    Public because a cell can also arrive here outside a sweep: a session
    interrupted between the predict and evaluate stages leaves the prediction
    table and no metrics, and the repair (notebook 05) has to write the same
    file the campaign would have written rather than a second version of it.
    """
    from ..eval.calibration import calibration_report
    from ..eval.metrics import evaluate_rows
    from ..eval.predict import read_predictions
    from ..eval.stats import saturation_fraction

    rows = read_predictions(run_dir / "predictions_test.csv")
    result = evaluate_rows(rows, cfg.eval)

    # Exploratory, and labelled as such inside the payload so a later reader
    # cannot mistake it for a registered quantity.
    result["calibration"] = calibration_report(rows, cfg.eval)

    if cfg.model.sigma.mode == "adaptive":
        result["saturation_fraction"] = saturation_fraction(
            [r.sigma for r in rows], cfg.model.sigma.max, tolerance=cfg.eval.saturation_tol
        )

    write_json(run_dir / "metrics_test.json", result)
    return result
