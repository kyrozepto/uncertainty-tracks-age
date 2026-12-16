"""Published OPG literature benchmark evaluator, OOF builder & W&B publisher (B1, F0047).

Compares eight replicated forensic OPG / deep age estimation methods against the
canonical thesis models (``M1_scalar``, ``M2_dldl_fixed``, ``M3_dldl_adaptive``)
on identical splits, producing:

1. Per-model point accuracy with 95% bootstrap CIs (MAE, RMSE, R^2, signed error,
   CS@1/2/3/5/10, per-decade MAE, MAE by sex, parameter count, wall-clock cost).
2. Paired bootstrap 95% CIs and Wilcoxon signed-rank p-values for every literature
   model against ``M1_scalar``, ``M2_dldl_fixed``, and ``M3_dldl_adaptive``.
3. Publication-ready Markdown, JSON, and LaTeX (``booktabs``) tables, plus live
   W&B summary table and artifact uploads.
4. Protocol B 5-fold OOF sweep generator (``oof_document``) for full n=5202
   robustness confirmation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import EvalConfig
from ..eval.metrics import evaluate_rows
from ..eval.predict import PredictionRow, read_predictions
from ..eval.stats import bootstrap_ci, paired_bootstrap, wilcoxon_signed_rank
from ..utils import write_json

__all__ = [
    "ArmSpec",
    "ARMS",
    "CANONICAL_REFS",
    "OOF_FOLDS",
    "finished",
    "oof_cell_id",
    "oof_document",
    "oof_cells",
    "build_benchmark_report",
    "format_markdown",
    "format_latex",
    "write_report",
    "log_report_to_wandb",
]


@dataclass(frozen=True, slots=True)
class ArmSpec:
    arm: str
    cell_id: str
    label: str
    citation: str
    venue: str
    paradigm: str
    backbone: str
    distributional: bool


ARMS: dict[str, ArmSpec] = {
    "DANET": ArmSpec(
        arm="DANET",
        cell_id="B1_DANET",
        label="DANet",
        citation="Vila-Blanco et al. (2020)",
        venue="IEEE TMI",
        paradigm="Custom CNN (Scalar L1)",
        backbone="5-block VGG CNN (scratch)",
        distributional=False,
    ),
    "DASNET": ArmSpec(
        arm="DASNET",
        cell_id="B1_DASNET",
        label="DASNet",
        citation="Vila-Blanco et al. (2020)",
        venue="IEEE TMI",
        paradigm="Multi-task Age+Sex CNN",
        backbone="Dual 5-block CNN (scratch)",
        distributional=False,
    ),
    "DENSEN": ArmSpec(
        arm="DENSEN",
        cell_id="B1_DENSEN",
        label="DENSEN (SSR-Net)",
        citation="Wang et al. (2022)",
        venue="BMC Bioinformatics",
        paradigm="Soft Stagewise Regression",
        backbone="Dual-stream 3-stage CNN (scratch)",
        distributional=False,
    ),
    "DENTAGE": ArmSpec(
        arm="DENTAGE",
        cell_id="B1_DENTAGE",
        label="DentAge",
        citation="Bizjak & Robic (2024)",
        venue="J. Forensic Sci.",
        paradigm="Transfer CNN (Scalar L1)",
        backbone="ResNet-50 (IN1k)",
        distributional=False,
    ),
    "INCEPTIONV4": ArmSpec(
        arm="INCEPTIONV4",
        cell_id="B1_INCEPTIONV4",
        label="Inception-V4",
        citation="Oliveira et al. (2024)",
        venue="Scientific Reports",
        paradigm="Multi-scale CNN (Scalar L1)",
        backbone="Inception-V4 (IN1k)",
        distributional=False,
    ),
    "RESNET_VIT": ArmSpec(
        arm="RESNET_VIT",
        cell_id="B1_RESNET_VIT",
        label="ResNet50-ViT",
        citation="Yeom et al. (2023)",
        venue="Scientific Reports",
        paradigm="CNN + Transformer Hybrid",
        backbone="ResNet-50 + 4L ViT",
        distributional=False,
    ),
    "CORAL": ArmSpec(
        arm="CORAL",
        cell_id="B1_CORAL",
        label="CORAL",
        citation="Cao et al. (2020)",
        venue="Pattern Recognit. Lett.",
        paradigm="Ordinal Regression",
        backbone="ResNeXt-50 SWSL",
        distributional=True,
    ),
    "DEX": ArmSpec(
        arm="DEX",
        cell_id="B1_DEX",
        label="DEX",
        citation="Rothe et al. (2018)",
        venue="IJCV",
        paradigm="Hard CE + Expectation",
        backbone="ResNeXt-50 SWSL",
        distributional=True,
    ),
}

CANONICAL_REFS: tuple[tuple[str, str, str], ...] = (
    ("M1_scalar", "M1 Scalar (Baseline)", "Smooth-L1 scalar anchor"),
    ("M2_dldl_fixed", "M2 DLDL-Fixed (Ours)", "Fixed-width DLDL (sigma=2.0)"),
    ("M3_dldl_adaptive", "M3 DLDL-Adaptive (Ours)", "Adaptive-width DLDL"),
)

OOF_FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)


def finished(run_dir: Path) -> bool:
    """True when ``training.json`` and ``checkpoints/best.pt`` both exist."""
    return (run_dir / "training.json").is_file() and (run_dir / "checkpoints" / "best.pt").is_file()


def oof_cell_id(arm: str, fold: int, seed: int = 42) -> str:
    return f"B1_{arm}_f{fold}_s{seed}"


def oof_cells(arms: Sequence[str] | None = None, seed: int = 42) -> list[str]:
    selected = list(arms) if arms is not None else list(ARMS)
    return [oof_cell_id(arm, fold, seed) for arm in selected for fold in OOF_FOLDS]


def _arm_override_spec(arm: str) -> tuple[str | None, dict[str, Any]]:
    if arm == "DANET":
        return None, {
            "model.literature.kind": "danet",
            "train.optim.lr_backbone": 1.0e-3,
            "train.optim.lr_head": 1.0e-3,
        }
    if arm == "DASNET":
        return None, {
            "model.literature.kind": "dasnet",
            "model.literature.sex_weight": 1.0,
            "train.optim.lr_backbone": 1.0e-3,
            "train.optim.lr_head": 1.0e-3,
        }
    if arm == "DENSEN":
        return None, {
            "model.literature.kind": "densen",
            "train.optim.lr_backbone": 1.0e-3,
            "train.optim.lr_head": 1.0e-3,
        }
    if arm == "DENTAGE":
        return None, {"model.backbone.timm_name": "resnet50", "model.backbone.pretrained": True}
    if arm == "INCEPTIONV4":
        return None, {"model.backbone.timm_name": "inception_v4", "model.backbone.pretrained": True}
    if arm == "RESNET_VIT":
        return None, {
            "model.backbone.timm_name": "resnet50",
            "model.backbone.pretrained": True,
            "model.literature.kind": "resnet_vit",
            "model.literature.vit_dim": 384,
            "model.literature.vit_depth": 4,
            "model.literature.vit_heads": 6,
            "model.literature.vit_dropout": 0.1,
        }
    if arm == "CORAL":
        return "configs/models/m2_dldl_fixed.yaml", {
            "model.bins.num_bins": 101,
            "model.literature.kind": "coral",
            "model.literature.coral_bins": 101,
        }
    if arm == "DEX":
        return "configs/models/m2_dldl_fixed.yaml", {
            "model.bins.num_bins": 101,
            "model.literature.kind": "dex",
            "model.literature.dex_bins": 101,
        }
    raise KeyError(f"unknown B1 arm: {arm!r}")


def oof_document(
    arms: Sequence[str] | None = None,
    *,
    seed: int = 42,
    project: str = "panocnn-exp",
) -> dict[str, Any]:
    """Build a Protocol B 5-fold OOF sweep YAML document for the selected literature arms."""
    selected = list(arms) if arms is not None else list(ARMS)
    cells: list[dict[str, Any]] = []
    for arm in selected:
        base_override, extra = _arm_override_spec(arm)
        for fold in OOF_FOLDS:
            entry: dict[str, Any] = {
                "id": oof_cell_id(arm, fold, seed),
                "overrides": {
                    "seed": seed,
                    "split.fold": fold,
                    **extra,
                },
            }
            if base_override is not None:
                entry["base"] = base_override
            cells.append(entry)

    return {
        "sweep": {
            "id": "B1_literature_oof",
            "layer": "protocol_b",
            "protocol": "B",
            "base": "configs/models/m1_scalar_l1.yaml",
            "common_config": "configs/protocol_b.yaml",
            "significance": "descriptive_only",
            "stages": ["train", "predict", "evaluate"],
            "common": {
                "train.epochs": 80,
                "train.early_stopping_patience": 20,
                "train.batch_size": 16,
                "train.grad_accumulation": 2,
                "train.num_processes": 2,
                "train.selection_metric": "val_mae",
                "logging.project": project,
                "logging.group": "B1_literature_oof",
                "eval.bootstrap_n": 1000,
                "eval.bootstrap_seed": 20260808,
            },
            "cells": cells,
            "report": {
                "table": "b1_literature_oof",
                "secondary_buckets": ["50-60", "60+"],
            },
        }
    }


def _read_training_meta(run_dir: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    train_json = run_dir / "training.json"
    if train_json.is_file():
        data = json.loads(train_json.read_text(encoding="utf-8"))
        meta["best_epoch"] = data.get("best_epoch")
        meta["epochs_ran"] = data.get("epochs_ran")
        meta["best_val_mae"] = data.get("best_score")
        meta["wall_seconds"] = data.get("wall_seconds")
    manifest_json = run_dir / "manifest.json"
    if manifest_json.is_file():
        data = json.loads(manifest_json.read_text(encoding="utf-8"))
        meta["params_trainable"] = data.get("model", {}).get("trainable_parameters")
        meta["config_hash"] = data.get("config_hash")
    return meta


def _paired_contrast(
    cand_rows: list[PredictionRow],
    ref_rows: list[PredictionRow],
    eval_cfg: EvalConfig,
) -> dict[str, Any]:
    cand_map = {r.id: r.abs_err for r in cand_rows}
    ref_map = {r.id: r.abs_err for r in ref_rows}
    common = sorted(set(cand_map) & set(ref_map))
    if not common:
        return {"n_paired": 0}
    cand_err = [cand_map[i] for i in common]
    ref_err = [ref_map[i] for i in common]
    # delta = candidate - reference (negative means candidate has lower MAE than reference)
    ci = paired_bootstrap(
        cand_err,
        ref_err,
        n_resamples=eval_cfg.bootstrap_n,
        level=eval_cfg.ci_level,
        seed=eval_cfg.bootstrap_seed,
    )
    stat, p_val = wilcoxon_signed_rank(cand_err, ref_err)
    return {
        "n_paired": len(common),
        "delta_mae": ci.estimate,
        "ci_low": ci.low,
        "ci_high": ci.high,
        "wilcoxon_stat": stat,
        "wilcoxon_p": p_val,
    }


def _evaluate_with_ci(rows: list[PredictionRow], eval_cfg: EvalConfig) -> dict[str, Any]:
    metrics = evaluate_rows(rows, eval_cfg)
    abs_err = [r.abs_err for r in rows]
    mae_ci = bootstrap_ci(
        abs_err,
        n_resamples=eval_cfg.bootstrap_n,
        level=eval_cfg.ci_level,
        seed=eval_cfg.bootstrap_seed,
    )
    metrics["mae_ci"] = {"point": mae_ci.estimate, "ci_low": mae_ci.low, "ci_high": mae_ci.high}
    metrics["bucket_map"] = {b["bucket"]: b["mae"] for b in metrics.get("buckets", [])}
    return metrics


def build_benchmark_report(
    runs_dir: str | Path,
    *,
    subset: str = "test",
    canonical_runs_dir: str | Path | None = None,
    arms: Sequence[str] | None = None,
    bootstrap_n: int = 1000,
    bootstrap_seed: int = 20260808,
) -> dict[str, Any]:
    """Assemble per-arm metrics and paired contrasts against canonical M1/M2/M3."""
    runs_root = Path(runs_dir)
    ref_root = Path(canonical_runs_dir) if canonical_runs_dir is not None else runs_root
    eval_cfg = EvalConfig(bootstrap_n=bootstrap_n, bootstrap_seed=bootstrap_seed)
    selected = list(arms) if arms is not None else list(ARMS)

    # Load available canonical reference predictions (M1_scalar, M2_dldl_fixed, M3_dldl_adaptive).
    ref_preds: dict[str, list[PredictionRow]] = {}
    ref_entries: list[dict[str, Any]] = []
    for ref_id, label, desc in CANONICAL_REFS:
        pred_file = ref_root / ref_id / f"predictions_{subset}.csv"
        if pred_file.is_file():
            rows = read_predictions(pred_file)
            ref_preds[ref_id] = rows
            metrics = _evaluate_with_ci(rows, eval_cfg)
            ref_entries.append({
                "id": ref_id,
                "label": label,
                "paradigm": desc,
                "metrics": metrics,
                "meta": _read_training_meta(ref_root / ref_id),
            })

    arm_entries: list[dict[str, Any]] = []
    missing_cells: list[str] = []
    for arm in selected:
        spec = ARMS[arm]
        run_dir = runs_root / spec.cell_id
        pred_file = run_dir / f"predictions_{subset}.csv"
        if not pred_file.is_file():
            missing_cells.append(spec.cell_id)
            continue
        rows = read_predictions(pred_file)
        metrics = _evaluate_with_ci(rows, eval_cfg)
        contrasts: dict[str, Any] = {}
        for ref_id, ref_rows in ref_preds.items():
            contrasts[ref_id] = _paired_contrast(rows, ref_rows, eval_cfg)
        arm_entries.append({
            "arm": spec.arm,
            "id": spec.cell_id,
            "label": spec.label,
            "citation": spec.citation,
            "venue": spec.venue,
            "paradigm": spec.paradigm,
            "backbone": spec.backbone,
            "metrics": metrics,
            "meta": _read_training_meta(run_dir),
            "paired_vs": contrasts,
        })

    status = "complete" if not missing_cells else "in_progress"
    return {
        "finding": "F0047",
        "sweep": "B1_literature_benchmark",
        "subset": subset,
        "status": status,
        "completed_count": len(arm_entries),
        "total_count": len(selected),
        "missing_cells": missing_cells,
        "canonical_refs": ref_entries,
        "arms": arm_entries,
    }


def _fmt_ci(est: dict[str, Any], digits: int = 3) -> str:
    return f"{est['point']:.{digits}f} [{est['ci_low']:.{digits}f}, {est['ci_high']:.{digits}f}]"


def format_markdown(payload: dict[str, Any]) -> str:
    """Render a publication-grade Markdown comparison table."""
    lines = [
        "# B1 Published OPG Age Estimation Benchmark (F0047)",
        "",
        f"- **Subset**: `{payload['subset']}`",
        f"- **Status**: `{payload['status']}` ({payload['completed_count']}/{payload['total_count']} arms)",
        "",
        "## Point Accuracy Comparison",
        "",
        "| Model | Reference | Paradigm | MAE [95% CI] | RMSE | R² | Bias | CS@5 (%) | MAE 50-60 | MAE 60+ |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in payload.get("canonical_refs", []):
        m = entry["metrics"]
        agg = m["aggregate"]
        b = m.get("bucket_map", {})
        b50 = b.get("50-60", float("nan"))
        b60 = b.get("60+", float("nan"))
        cs5 = 100.0 * agg.get("cs@5", 0.0)
        lines.append(
            f"| **{entry['label']}** | Thesis | {entry['paradigm']} | "
            f"{_fmt_ci(m['mae_ci'])} | {agg['rmse']:.3f} | {agg['r2']:.4f} | "
            f"{agg['signed_error']:+.3f} | {cs5:.1f} | {b50:.2f} | {b60:.2f} |"
        )
    for entry in payload.get("arms", []):
        m = entry["metrics"]
        agg = m["aggregate"]
        b = m.get("bucket_map", {})
        b50 = b.get("50-60", float("nan"))
        b60 = b.get("60+", float("nan"))
        cs5 = 100.0 * agg.get("cs@5", 0.0)
        lines.append(
            f"| {entry['label']} | {entry['citation']} ({entry['venue']}) | {entry['paradigm']} | "
            f"{_fmt_ci(m['mae_ci'])} | {agg['rmse']:.3f} | {agg['r2']:.4f} | "
            f"{agg['signed_error']:+.3f} | {cs5:.1f} | {b50:.2f} | {b60:.2f} |"
        )

    # Paired contrasts against M2_dldl_fixed (and M1_scalar) when available.
    if payload.get("canonical_refs") and payload.get("arms"):
        lines.extend([
            "",
            "## Paired Contrasts (Delta MAE = Method - Reference; negative favours method)",
            "",
            "| Method | vs M1_scalar (Delta [95% CI], p) | vs M2_dldl_fixed (Delta [95% CI], p) |",
            "|---|---|---|",
        ])
        for entry in payload["arms"]:
            pv = entry.get("paired_vs", {})

            def _fmt_pair(key: str) -> str:
                c = pv.get(key)
                if not c or not c.get("n_paired"):
                    return "--"
                return (
                    f"{c['delta_mae']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] "
                    f"(p={c['wilcoxon_p']:.4g})"
                )

            lines.append(f"| {entry['label']} | {_fmt_pair('M1_scalar')} | {_fmt_pair('M2_dldl_fixed')} |")

    if payload.get("missing_cells"):
        lines.extend(["", f"Pending cells: `{', '.join(payload['missing_cells'])}`"])
    return "\n".join(lines) + "\n"


def format_latex(payload: dict[str, Any]) -> str:
    """Emit a journal-ready LaTeX booktabs comparison table."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Comparison of published OPG age estimation methods and our models on the identical held-out test set ($n=521$, Protocol A).}",
        r"\label{tab:b1-literature-benchmark}",
        r"\footnotesize",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Method & Paradigm & MAE [95\% CI] & RMSE & $R^2$ & CS@5 (\%) & MAE$_{60+}$ \\",
        r"\midrule",
    ]
    for entry in payload.get("arms", []):
        m = entry["metrics"]
        agg = m["aggregate"]
        ci = m["mae_ci"]
        cs5 = 100.0 * agg.get("cs@5", 0.0)
        b60 = m.get("bucket_map", {}).get("60+", float("nan"))
        lines.append(
            f"{entry['label']} ({entry['citation']}) & {entry['paradigm']} & "
            f"{ci['point']:.2f} [{ci['ci_low']:.2f}, {ci['ci_high']:.2f}] & "
            f"{agg['rmse']:.2f} & {agg['r2']:.4f} & {cs5:.1f} & {b60:.2f} \\\\"
        )
    if payload.get("canonical_refs"):
        lines.append(r"\midrule")
        for entry in payload["canonical_refs"]:
            m = entry["metrics"]
            agg = m["aggregate"]
            ci = m["mae_ci"]
            cs5 = 100.0 * agg.get("cs@5", 0.0)
            b60 = m.get("bucket_map", {}).get("60+", float("nan"))
            lines.append(
                f"\\textbf{{{entry['label']}}} & {entry['paradigm']} & "
                f"{ci['point']:.2f} [{ci['ci_low']:.2f}, {ci['ci_high']:.2f}] & "
                f"{agg['rmse']:.2f} & {agg['r2']:.4f} & {cs5:.1f} & {b60:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def write_report(payload: dict[str, Any], out_dir: str | Path, *, stem: str = "b1_report") -> dict[str, Path]:
    """Write JSON, Markdown, and LaTeX benchmark reports."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    tex_path = out / f"{stem}.tex"
    write_json(json_path, payload)
    md_path.write_text(format_markdown(payload), encoding="utf-8")
    tex_path.write_text(format_latex(payload), encoding="utf-8")
    return {"json": json_path, "markdown": md_path, "latex": tex_path}


def log_report_to_wandb(
    payload: dict[str, Any],
    paths: dict[str, Path],
    *,
    run_dir: str | Path,
    project: str = "panocnn-exp",
    group: str = "B1_literature_benchmark",
    enabled: bool = True,
) -> None:
    """Upload the live literature comparison table and artifacts to a dedicated W&B summary run."""
    if not enabled:
        return
    try:
        import wandb
    except Exception:  # noqa: BLE001
        return

    run_root = Path(run_dir)
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = f"{group}-summary-{payload['subset']}"
    try:
        run = wandb.init(
            project=project,
            group=group,
            job_type="benchmark-summary",
            id=run_id,
            name=f"{group} ({payload['subset']} summary)",
            resume="allow",
            dir=str(run_root),
            tags=["B1", "literature-benchmark", f"subset-{payload['subset']}"],
        )
        columns = [
            "model",
            "citation",
            "paradigm",
            "backbone",
            "mae",
            "mae_ci_low",
            "mae_ci_high",
            "rmse",
            "r2",
            "signed_error",
            "cs_at_5",
            "mae_50_60",
            "mae_60_plus",
            "params_M",
            "wall_min",
        ]
        table = wandb.Table(columns=columns)
        for entry in payload.get("arms", []):
            m = entry["metrics"]
            agg = m["aggregate"]
            ci = m["mae_ci"]
            meta = entry.get("meta", {})
            b = m.get("bucket_map", {})
            params_m = (
                round(meta["params_trainable"] / 1e6, 2)
                if isinstance(meta.get("params_trainable"), (int, float))
                else None
            )
            wall_m = (
                round(meta["wall_seconds"] / 60.0, 1)
                if isinstance(meta.get("wall_seconds"), (int, float))
                else None
            )
            table.add_data(
                entry["label"],
                entry["citation"],
                entry["paradigm"],
                entry["backbone"],
                round(ci["point"], 4),
                round(ci["ci_low"], 4),
                round(ci["ci_high"], 4),
                round(agg["rmse"], 4),
                round(agg["r2"], 5),
                round(agg["signed_error"], 4),
                round(100.0 * agg.get("cs@5", 0.0), 2),
                round(b.get("50-60", float("nan")), 4),
                round(b.get("60+", float("nan")), 4),
                params_m,
                wall_m,
            )
        run.log({
            "benchmark/table": table,
            "benchmark/completed": payload["completed_count"],
            "benchmark/total": payload["total_count"],
        })
        artifact = wandb.Artifact(name=f"{group}-{payload['subset']}-report", type="report")
        for file_path in paths.values():
            if file_path.is_file():
                artifact.add_file(str(file_path))
        run.log_artifact(artifact)
        run.finish()
    except Exception as exc:  # noqa: BLE001
        print(f"W&B summary logging skipped ({type(exc).__name__}: {exc})", flush=True)
