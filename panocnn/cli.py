"""Command line entry point.

One parser, one subcommand per pipeline stage. Subcommand implementations are
imported lazily so that ``panocnn doctor`` works without torch installed.

Every subcommand takes ``--config`` plus trailing dotted ``a.b.c=value``
overrides; there are no per-hyperparameter flags to keep in sync with the schema.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .config import ConfigError, config_hash, resolve, to_dict
from .data.metadata import LabelError
from .data.offline import CacheError
from .data.splits import SplitError
from .eval.oof import OOFError
from .eval.report import DescriptiveOnlyError, VocabularyViolation
from .eval.warp import WarpError
from .exp.sweep import SweepError
from .utils import write_yaml

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="panocnn",
        description="Age estimation from panoramic dental radiographs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser(
        "doctor",
        help="resolve a config, validate it, and print it with its identity hash",
    )
    _add_config_args(doctor)
    doctor.add_argument("--out", help="also write the resolved config to this YAML path")
    doctor.set_defaults(func=_cmd_doctor)

    cache = sub.add_parser(
        "build-cache",
        help="build the offline image cache (all resolutions in one pass)",
    )
    cache.add_argument("--config", required=True, help="path to a cache build spec YAML")
    cache.add_argument(
        "--source-root",
        help="replace the parent directory of every source dir (for local runs)",
    )
    cache.add_argument("--output-dir", help="override the cache output directory")
    cache.set_defaults(func=_cmd_build_cache)

    split = sub.add_parser("split", help="build (or reuse) the deterministic split file")
    _add_config_args(split)
    split.add_argument("--force", action="store_true", help="rebuild even if a valid split exists")
    split.set_defaults(func=_cmd_split)

    train = sub.add_parser("train", help="train one experiment cell")
    _add_config_args(train)
    train.add_argument("--run-dir", help="override the run directory (default: <runs_dir>/<id>)")
    train.add_argument("--resume", action="store_true", help="continue from latest.pt if present")
    train.set_defaults(func=_cmd_train)

    describe = sub.add_parser(
        "describe-data",
        help="population statistics and split composition (no GPU, no images read)",
    )
    _add_config_args(describe)
    describe.add_argument("--out", help="also write the statistics to this JSON path")
    describe.add_argument(
        "--splits",
        action="store_true",
        help="also report the composition of each subset or fold",
    )
    describe.set_defaults(func=_cmd_describe_data)

    predict = sub.add_parser("predict", help="write the per-sample prediction table")
    _add_config_args(predict)
    predict.add_argument("--run-dir", help="run directory (default: <runs_dir>/<id>)")
    predict.add_argument("--checkpoint", help="checkpoint to load (default: <run>/checkpoints/best.pt)")
    predict.add_argument("--subset", default="test", choices=["train", "val", "test"])
    predict.add_argument(
        "--save-distributions",
        action="store_true",
        help="also write distributions_<subset>.npz with the full K-vector per image; "
        "recovering it later means re-running inference",
    )
    predict.add_argument(
        "--tta",
        default="none",
        choices=["none", "flip"],
        help="flip: average with the horizontal mirror into predictions_<subset>_flip.csv",
    )
    predict.set_defaults(func=_cmd_predict)

    explain = sub.add_parser(
        "explain",
        help="write the pooled features and the attribution maps the figures read",
    )
    _add_config_args(explain)
    explain.add_argument("--run-dir", help="run directory (default: <runs_dir>/<id>)")
    explain.add_argument("--checkpoint", help="checkpoint to load (default: <run>/checkpoints/best.pt)")
    explain.add_argument("--subset", default="test", choices=["train", "val", "test"])
    explain.add_argument(
        "--cases",
        type=int,
        default=1,
        help="cases per error band (smallest, median, largest) to attribute; each costs "
        "a forward and a backward pass at full resolution",
    )
    explain.add_argument(
        "--no-features",
        action="store_true",
        help="skip features_<subset>.npz and write only the attribution maps",
    )
    explain.add_argument(
        "--no-attribution",
        action="store_true",
        help="skip gradcam_<subset>.npz and write only the pooled features",
    )
    explain.set_defaults(func=_cmd_explain)

    warp = sub.add_parser(
        "fit-warp",
        help="fit the age warp phi from persisted pooled features and write its config fragment",
    )
    _add_config_args(warp)
    warp.add_argument("--run-dir", help="run directory holding features_<subset>.npz")
    warp.add_argument("--subset", default="train", choices=["train", "val", "test"])
    warp.add_argument(
        "--method",
        default="geodesic",
        choices=["geodesic", "matched-power"],
        help="geodesic reads the features; matched-power is the feature-free control "
        "and needs --reference",
    )
    warp.add_argument("--k", type=int, default=15, help="neighbours in the kNN graph")
    warp.add_argument("--slices", type=int, default=40, help="equal-count age slices")
    warp.add_argument("--knots", type=int, default=21, help="knots sampled from the fitted curve")
    warp.add_argument(
        "--reference",
        help="sidecar JSON of the fit whose departure from the identity the control matches",
    )
    warp.add_argument("--cell-id", help="id written into the fragment (default: the file stem)")
    warp.add_argument(
        "--base",
        default="configs/models/m2_dldl_fixed.yaml",
        help="config the emitted fragment bases on",
    )
    warp.add_argument("--no-figure", action="store_true", help="skip the diagnostic plot")
    warp.add_argument("--out", required=True, help="config fragment to write")
    warp.set_defaults(func=_cmd_fit_warp)

    emit = sub.add_parser(
        "emit-warp-sweep",
        help="assemble the M4 sweep from the fitted warps under a directory",
    )
    _add_config_args(emit)
    emit.add_argument(
        "--warps", required=True, help="directory holding the fit sidecars"
    )
    emit.add_argument(
        "--protocol",
        default="A",
        choices=["A", "B"],
        help="A expects one geodesic fit and its control; B expects one pair per fold",
    )
    emit.add_argument(
        "--base",
        default="configs/models/m2_dldl_fixed.yaml",
        help="config the emitted cells base on",
    )
    emit.add_argument(
        "--expect-n",
        type=int,
        default=5202,
        help="size the out-of-fold set must come to (protocol B only)",
    )
    emit.add_argument("--out", required=True, help="sweep file to write")
    emit.set_defaults(func=_cmd_emit_warp_sweep)

    evaluate = sub.add_parser("evaluate", help="compute metrics from a prediction table")
    _add_config_args(evaluate)
    evaluate.add_argument("--run-dir", help="run directory (default: <runs_dir>/<id>)")
    evaluate.add_argument("--subset", default="test", choices=["train", "val", "test", "oof"])
    evaluate.add_argument(
        "--tta",
        default="none",
        choices=["none", "flip"],
        help="read predictions_<subset>_flip.csv and write metrics_<subset>_flip.json",
    )
    evaluate.set_defaults(func=_cmd_evaluate)

    aggregate = sub.add_parser(
        "aggregate-oof",
        help="concatenate the per-fold tables into one out-of-fold set (Protocol B)",
    )
    aggregate.add_argument("--sweep", required=True, help="the Protocol B sweep specification")
    aggregate.add_argument("--runs-dir", help="directory holding the run directories")
    aggregate.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    aggregate.set_defaults(func=_cmd_aggregate_oof)

    verify = sub.add_parser(
        "verify-isolation",
        help="check every ablation cell varies exactly one factor (no GPU needed)",
    )
    verify.add_argument("--sweep", help="a single sweep specification")
    verify.add_argument("--all-sweeps", action="store_true", help="check configs/sweeps/*.yaml")
    verify.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    verify.set_defaults(func=_cmd_verify_isolation)

    run = sub.add_parser("run-sweep", help="run an experiment group end to end")
    run.add_argument("--sweep", required=True)
    run.add_argument("--only", nargs="*", default=[], help="run only these cell ids")
    run.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--runs-dir", help="override the run output directory")
    run.add_argument(
        "--allow-confounded",
        action="store_true",
        help="run cells that fail isolation, reporting them as exploratory",
    )
    run.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    run.set_defaults(func=_cmd_run_sweep)

    report = sub.add_parser("report", help="assemble the result tables, or lint an existing file")
    report.add_argument("--runs", help="directory holding the run directories")
    report.add_argument("--out", help="write the report here (default: <report_dir>/report.md)")
    report.add_argument("--subset", default="test", choices=["train", "val", "test", "oof"])
    report.add_argument(
        "--lint",
        metavar="FILE",
        help="check a file for comparative language instead of building a report",
    )
    report.add_argument("--config", default=None, help="config supplying the eval settings")
    report.add_argument(
        "--format",
        default="markdown",
        choices=["markdown", "latex"],
        help="markdown for reading, latex for the thesis table rows and macros",
    )
    report.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    report.set_defaults(func=_cmd_report)

    exploratory = sub.add_parser(
        "report-exploratory",
        help="assemble the post-registration comparisons (Lampiran G); never writes "
        "report.md or report_oof.md",
    )
    exploratory.add_argument("--runs", help="directory holding the run directories")
    exploratory.add_argument(
        "--out", help="write here (default: <report_dir>/report_exploratory.md)"
    )
    exploratory.add_argument("--subset", default="oof", choices=["test", "oof"])
    exploratory.add_argument("--config", default=None, help="config supplying the eval settings")
    exploratory.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    exploratory.set_defaults(func=_cmd_report_exploratory)

    figures = sub.add_parser(
        "figures", help="render the chapter-four figures from persisted artifacts"
    )
    figures.add_argument("--runs", help="directory holding the run directories")
    figures.add_argument("--out", help="figure output directory (default: <report_dir>/figures)")
    figures.add_argument("--subset", default="test", choices=["train", "val", "test", "oof"])
    figures.add_argument(
        "--no-data",
        action="store_true",
        help="skip the dataset exploration figures (they need metadata.csv)",
    )
    figures.add_argument(
        "--cache",
        default=None,
        help="image cache root, for the preprocessing panel and the case radiographs "
        "(default: the config's cache_root; skipped when it is not mounted)",
    )
    figures.add_argument(
        "--no-schematic",
        action="store_true",
        help="skip the method schematic, which needs no run at all",
    )
    figures.add_argument(
        "--per-fold",
        action="store_true",
        help="also draw the single-cell figures for every Protocol B fold arm; off by "
        "default because fifteen fold directories produce figures no chapter cites",
    )
    figures.add_argument("--config", default=None, help="config supplying paths and eval settings")
    figures.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    figures.set_defaults(func=_cmd_figures)

    return parser


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="path to a YAML experiment config")
    parser.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help="dotted config overrides, e.g. model.bins.num_bins=401",
    )


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = resolve(args.config, args.overrides)
    data = to_dict(cfg)

    import yaml

    print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False))
    print(f"config_hash        : {config_hash(cfg)}")
    print(f"effective batch    : {cfg.train.effective_batch_size}")
    print(
        f"topology           : {cfg.train.num_processes} process(es) x "
        f"batch {cfg.train.batch_size} x accumulation {cfg.train.grad_accumulation}, "
        f"{cfg.train.precision}"
    )
    bins = cfg.model.bins
    if bins.warp.kind == "none":
        print(f"bins               : K={bins.num_bins}, delta={bins.delta:g} y")
    else:
        # Under a warp `delta` is the step in the warped coordinate, so the
        # number that matters for quantisation is the widest gap in years.
        print(
            f"bins               : K={bins.num_bins}, delta={bins.delta:g} warped, "
            f"gap<={bins.max_gap:.4g} y"
        )
        print(
            f"warp               : {bins.warp.kind}, {len(bins.warp.knots)} knots, "
            f"bound {bins.warp.quantization_max:g} y"
        )
    if cfg.model.sigma.mode == "adaptive":
        sigma = cfg.model.sigma
        print(f"sigma branch       : v0={sigma.v0:.4f}, bias_init={sigma.bias_init:+.4f}")
    print(f"oldest buckets     : {list(cfg.eval.oldest_buckets)}")

    if args.out:
        write_yaml(args.out, data)
        print(f"written            : {args.out}")
    return 0


# --------------------------------------------------------------------------
# build-cache
# --------------------------------------------------------------------------


def _cmd_build_cache(args: argparse.Namespace) -> int:
    import dataclasses
    from pathlib import Path

    from .data.offline import build_cache, load_cache_spec

    spec = load_cache_spec(args.config)
    replacements: dict[str, object] = {}
    if args.source_root:
        root = Path(args.source_root)
        replacements["source_dirs"] = tuple(root / d.name for d in spec.source_dirs)
    if args.output_dir:
        replacements["output_dir"] = Path(args.output_dir)
    if replacements:
        spec = dataclasses.replace(spec, **replacements)

    print(f"sources     : {[str(d) for d in spec.source_dirs]}")
    print(f"output      : {spec.output_dir}")
    print(f"resolutions : {[t.dirname for t in spec.targets]}")

    manifest = build_cache(spec)

    counts = manifest["sex_counts"]
    total = manifest["n_images"]
    print(f"\nimages      : {total}")
    print(f"sex         : F={counts['F']} ({counts['F'] / total:.2%}), M={counts['M']}")
    print(f"age range   : {manifest['age_min']:.2f} - {manifest['age_max']:.2f}")
    print(f"listing sha : {manifest['source_listing_sha256']}")
    print(f"protocol sha: {manifest['protocol_sha256']}")
    print(f"metadata sha: {manifest['metadata_sha256']}")
    return 0


# --------------------------------------------------------------------------
# split
# --------------------------------------------------------------------------


def _cmd_split(args: argparse.Namespace) -> int:
    from .data.splits import load_or_build_split

    cfg = resolve(args.config, args.overrides)
    table, path = load_or_build_split(
        cfg.paths.metadata_csv, cfg.paths.splits_dir, cfg.split, force=args.force
    )

    print(f"protocol    : {table.protocol}  seed={table.seed}")
    print(f"split file  : {path}")
    print(f"metadata sha: {table.metadata_sha256}")
    print(f"n           : {len(table)}")

    if table.protocol == "A":
        counts = table.counts()
        print(f"counts      : train={counts['train']} val={counts['val']} test={counts['test']}")
    else:
        per_fold = {f: len(table.fold_ids(f)) for f in sorted({r.fold for r in table.rows})}
        print(f"folds       : {per_fold}")
    return 0


# --------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------


def _cmd_train(args: argparse.Namespace) -> int:
    from .train.launch import is_main_process, launch_training

    cfg = resolve(args.config, args.overrides)

    # Every rank runs this command. Only one of them narrates.
    speak = is_main_process()
    if speak:
        print(f"run id      : {cfg.id}")
        print(f"config hash : {config_hash(cfg)}")
        print(f"processes   : {cfg.train.num_processes} x {cfg.train.precision}")

    # `launch_training` trains here when this process is a worker or the cell
    # asks for one process, and re-enters this command under `accelerate launch`
    # otherwise. Either way the summary below describes the run that happened.
    summary = launch_training(
        cfg,
        run_dir=_run_dir(cfg, args.run_dir),
        resume=args.resume,
        command=["panocnn", *(sys.argv[1:])],
    )

    if speak:
        print(f"\nrun dir     : {summary['run_dir']}")
        print(f"n train     : {summary['n_train']}  ({summary['steps_per_epoch']} steps/epoch)")
        print(f"epochs run  : {summary['epochs_run']}")
        print(f"best epoch  : {summary['best_epoch']}  val_mae={summary['best_val_mae']:.4f}")
        print(f"checkpoint  : {summary['best_checkpoint']}")
    return 0


# --------------------------------------------------------------------------
# predict / evaluate
# --------------------------------------------------------------------------


def _run_dir(cfg, override: str | None):
    from pathlib import Path

    return Path(override) if override else Path(cfg.paths.runs_dir) / cfg.id


def _cmd_describe_data(args: argparse.Namespace) -> int:
    from .data.describe import describe_dataset, describe_splits
    from .utils import write_json

    cfg = resolve(args.config, args.overrides)
    result = describe_dataset(cfg.paths.metadata_csv)

    age = result["age"]
    print(f"metadata    : {result['metadata_csv']}")
    print(f"sha256      : {result['metadata_sha256']}")
    print(f"n images    : {result['n_images']}")
    for sex, count in result["sex_counts"].items():
        print(f"sex {sex:<7s} : {count} ({result['sex_fractions'][sex]:.2%})")
    print(
        f"age         : mean={age['mean']:.2f} sd={age['std']:.2f} median={age['median']:.2f} "
        f"q1={age['q1']:.2f} q3={age['q3']:.2f} range={age['min']:.2f}-{age['max']:.2f}"
    )

    print("\nper decade")
    for label, count in result["decade_counts"].items():
        print(f"  {label:>6s}  n={count:5d}  ({count / result['n_images']:.2%})")

    if args.splits:
        splits = describe_splits(cfg.paths.metadata_csv, cfg.paths.splits_dir, cfg.split)
        result["splits"] = splits
        print(f"\nsplit       : {splits['split_file']}  protocol {splits['protocol']}")
        print(f"strata      : {splits['n_strata']}")
        # Stratification is a claim about comparability, so the parts are printed
        # side by side: if it held, these lines agree to within rounding.
        for name, part in splits["parts"].items():
            share = ", ".join(f"{s}={f:.2%}" for s, f in part["sex_fractions"].items())
            print(
                f"  {name:<7s} n={part['n']:5d}  {share}  "
                f"mean={part['age']['mean']:.2f}  median={part['age']['median']:.2f}"
            )

    if args.out:
        write_json(args.out, result)
        print(f"\nwritten     : {args.out}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from .eval.predict import run_prediction, tta_suffix

    cfg = resolve(args.config, args.overrides)
    run_dir = _run_dir(cfg, args.run_dir)
    path = run_prediction(
        cfg,
        run_dir=run_dir,
        checkpoint=args.checkpoint,
        subset=args.subset,
        save_distributions=args.save_distributions,
        tta=args.tta,
    )
    print(f"predictions : {path}")
    if args.save_distributions:
        name = f"distributions_{args.subset}{tta_suffix(args.tta)}.npz"
        print(f"distributions: {run_dir / name}")
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    """The one reporting artifact that costs a checkpoint, written once."""
    from .eval.explain import run_explain

    cfg = resolve(args.config, args.overrides)
    run_dir = _run_dir(cfg, args.run_dir)

    written = run_explain(
        cfg,
        run_dir=run_dir,
        subset=args.subset,
        checkpoint=args.checkpoint,
        n_cases=args.cases,
        features=not args.no_features,
        attribution=not args.no_attribution,
    )
    for path in written:
        print(f"explain     : {path}")
    return 0


def _cmd_fit_warp(args: argparse.Namespace) -> int:
    """Estimate phi offline and emit it as config, never as run-time state.

    Deliberately a separate stage from training: the knots it writes are part of
    a cell's identity hash, so a cell cannot refit its own axis mid-campaign and
    keep its name.
    """
    from .eval.warp import run_fit_warp

    cfg = resolve(args.config, args.overrides)
    run_dir = _run_dir(cfg, args.run_dir)

    written = run_fit_warp(
        cfg,
        run_dir=run_dir,
        out=args.out,
        subset=args.subset,
        method=args.method,
        k=args.k,
        slices=args.slices,
        num_knots=args.knots,
        reference=args.reference,
        cell_id=args.cell_id,
        base=args.base,
        figure=not args.no_figure,
    )
    print(f"fit-warp    : {written}")
    return 0


def _cmd_emit_warp_sweep(args: argparse.Namespace) -> int:
    """Turn the fitted axes into the sweep that trains against them.

    Separate from `fit-warp` because a sweep needs every arm of every fold, and
    one fit is one axis. Under Protocol B that is ten fits behind fifteen cells.
    """
    from .eval.warp import run_emit_warp_sweep

    cfg = resolve(args.config, args.overrides)
    written = run_emit_warp_sweep(
        cfg,
        warps_dir=args.warps,
        out=args.out,
        protocol=args.protocol,
        base=args.base,
        expect_n=args.expect_n,
    )
    print(f"emit-warp-sweep: {written}")
    return 0


def _cmd_aggregate_oof(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .config import ExperimentConfig, from_dict, to_dict
    from .config.loader import apply_overrides
    from .eval.oof import aggregate_oof
    from .exp.sweep import load_sweep

    sweep = load_sweep(args.sweep)
    # No --config here: the defaults carry the paths, and the launcher's
    # `paths.*=` tail redirects them the same way it does for every other command.
    cfg = from_dict(apply_overrides(to_dict(ExperimentConfig()), args.overrides))
    runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)

    summary = aggregate_oof(sweep, runs_dir)
    print(f"sweep       : {summary['sweep_id']} (protocol {summary['protocol']})")
    for group in summary["groups"]:
        print(f"  {group['model']:<22s} n={group['n']:5d}  -> {group['predictions']}")

    match = summary["fold_match"]
    if summary["paired_tests_apply"]:
        print("\nfold-matched: yes -- paired bootstrap and Wilcoxon apply (ch03:282)")
        return 0

    # Not an error: ch03:1654 defines the fallback. But it changes what may be
    # reported, so it must not be a line the reader can miss.
    print("\nfold-matched: NO -- report as an unpaired comparison (ch03:1654)")
    for violation in match["violations"]:
        print(f"  {violation}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .eval.calibration import calibration_report
    from .eval.metrics import evaluate_rows
    from .eval.predict import read_predictions, tta_suffix
    from .eval.stats import bootstrap_ci, saturation_fraction
    from .utils import write_json

    cfg = resolve(args.config, args.overrides)
    run_dir = _run_dir(cfg, args.run_dir)
    suffix = tta_suffix(args.tta)
    rows = read_predictions(run_dir / f"predictions_{args.subset}{suffix}.csv")

    result = evaluate_rows(rows, cfg.eval)
    mae_ci = bootstrap_ci(
        [r.abs_err for r in rows],
        n_resamples=cfg.eval.bootstrap_n,
        level=cfg.eval.ci_level,
        seed=cfg.eval.bootstrap_seed,
    )
    result["mae_ci"] = {"low": mae_ci.low, "high": mae_ci.high, "level": mae_ci.level}

    # Exploratory, and labelled as such inside the payload so a later reader of
    # the JSON cannot mistake it for a registered quantity.
    result["calibration"] = calibration_report(rows, cfg.eval)

    if cfg.model.sigma.mode == "adaptive":
        fraction = saturation_fraction(
            [r.sigma for r in rows], cfg.model.sigma.max, tolerance=cfg.eval.saturation_tol
        )
        result["saturation_fraction"] = fraction

    write_json(run_dir / f"metrics_{args.subset}{suffix}.json", result)

    aggregate = result["aggregate"]
    print(f"n           : {aggregate['n']}")
    print(f"MAE         : {aggregate['mae']:.4f}  [{mae_ci.low:.4f}, {mae_ci.high:.4f}]")
    print(f"RMSE        : {aggregate['rmse']:.4f}")
    print(f"R2          : {aggregate['r2']:.4f}")
    print(f"signed err  : {aggregate['signed_error']:+.4f}")

    # Saturation is printed before the per-bucket table for the same reason the
    # report places it above the correlations: a saturated width makes every
    # sigma-based reading downstream uninterpretable.
    if "saturation_fraction" in result:
        print(f"sigma satur.: {result['saturation_fraction']:.1%}")

    print("\nper-age-group MAE")
    for bucket in result["buckets"]:
        mae = bucket["mae"]
        shown = "n/a" if mae != mae else f"{mae:.4f}"  # NaN check without importing math
        print(f"  {bucket['bucket']:>6s}  n={bucket['n']:5d}  MAE={shown}")

    print("\nMAE by sex")
    for entry in result["sex"]:
        print(f"  {entry['sex']:>6s}  n={entry['n']:5d}  MAE={entry['mae']:.4f}")

    calibration = result["calibration"]
    if calibration.get("available"):
        print("\ninterval coverage (exploratory, post-hoc -- see experiments/deviations.md)")
        for row in calibration["coverage"]:
            print(
                f"  z={row['z']:<5g} nominal={row['nominal']:.1%}  "
                f"empirical={row['empirical']:.1%}  gap={row['gap']:+.1%}"
            )
    return 0


# --------------------------------------------------------------------------
# verify-isolation / run-sweep
# --------------------------------------------------------------------------


def _sweep_paths(args: argparse.Namespace) -> list:
    from pathlib import Path

    if args.sweep:
        return [Path(args.sweep)]
    if getattr(args, "all_sweeps", False):
        return sorted((Path(__file__).resolve().parents[1] / "configs" / "sweeps").glob("*.yaml"))
    raise SystemExit("specify --sweep <file> or --all-sweeps")


def _cmd_verify_isolation(args: argparse.Namespace) -> int:
    from .exp.runner import verify_sweep
    from .exp.sweep import load_sweep

    failures = 0
    for path in _sweep_paths(args):
        sweep = load_sweep(path)
        reports = verify_sweep(sweep, tuple(args.overrides))

        print(f"\n{sweep.id}  ({sweep.layer}, protocol {sweep.protocol})")
        if not reports:
            print("  no reference cell declared; nothing to verify")
            continue

        for report in reports:
            print(f"  {report.explain()}")
            failures += not report.is_isolated

    print(f"\n{failures} confounded cell(s)")
    return 1 if failures else 0


def _cmd_run_sweep(args: argparse.Namespace) -> int:
    from .exp.runner import run_sweep
    from .exp.sweep import load_sweep

    # `--only` takes a variable number of cell ids, so a KEY=VALUE override
    # written after it is consumed as a cell id and the run dies naming the
    # override as an unknown cell. Anything with an `=` was meant as an
    # override wherever it appeared on the line.
    only = [token for token in args.only if "=" not in token]
    overrides = [*args.overrides, *(token for token in args.only if "=" in token)]

    sweep = load_sweep(args.sweep)
    print(f"sweep       : {sweep.id} ({sweep.layer}, protocol {sweep.protocol})")
    print(f"cells       : {len(sweep.cells)}  ({sweep.trainings_required()} need training)")
    print(f"stages      : {', '.join(sweep.stages)}")
    print(f"significance: {sweep.significance}\n")

    result = run_sweep(
        sweep,
        only=tuple(only),
        extra_overrides=tuple(overrides),
        resume=args.resume,
        dry_run=args.dry_run,
        runs_dir=args.runs_dir,
        strict_isolation=not args.allow_confounded,
    )

    for cell in result["cells"]:
        isolation = cell.get("isolation")
        status = isolation["status"] if isolation else "no reference"
        if cell.get("reuses"):
            print(f"  {cell['cell_id']:<18s} reuses {cell['reuses']}")
        elif args.dry_run:
            print(f"  {cell['cell_id']:<18s} [{status}]  -> {', '.join(cell['planned_stages'])}")
        else:
            metrics = cell.get("metrics") or {}
            mae = f"MAE {metrics['mae']:.4f}" if "mae" in metrics else "done"
            print(f"  {cell['cell_id']:<18s} [{status}]  {mae}")

    return 0


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def _cmd_report(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .config import ExperimentConfig
    from .eval.report import lint_file, write_checked
    from .eval.tables import build_report

    if args.lint:
        findings = lint_file(args.lint)
        for finding in findings:
            print(finding)
        print(f"\n{len(findings)} instance(s) of reserved comparative language")
        return 1 if findings else 0

    cfg = resolve(args.config, args.overrides) if args.config else ExperimentConfig()
    runs_dir = Path(args.runs) if args.runs else Path(cfg.paths.runs_dir)

    if args.format == "latex":
        from .eval.latex import build_latex_tables

        out = Path(args.out) if args.out else Path(cfg.paths.report_dir) / "results.tex"
        text = build_latex_tables(runs_dir, cfg.eval, subset=args.subset)
    else:
        out = Path(args.out) if args.out else Path(cfg.paths.report_dir) / "report.md"
        text = build_report(runs_dir, cfg.eval, subset=args.subset, sigma_max=cfg.model.sigma.max)

    # The vocabulary check runs inside write_checked: a report that uses language
    # it has not earned never reaches disk. It binds the generated .tex too, since
    # that file is included directly into the thesis.
    write_checked(out, text)
    print(f"report      : {out}")
    return 0


def _cmd_report_exploratory(args: argparse.Namespace) -> int:
    """The Lampiran G report.

    Deliberately a separate subcommand rather than a flag on ``report``: the
    output path is fixed by this command and cannot be pointed at the registered
    files, so no invocation of it can overwrite Chapter IV's evidence.

    ``write_checked`` still applies. An appendix that used comparative language it
    has not earned would be exactly the leak the linter exists to catch, and an
    exploratory file is the likeliest place for one.
    """
    from pathlib import Path

    from .config import ExperimentConfig
    from .eval.exploratory import build_exploratory_report
    from .eval.report import write_checked

    cfg = resolve(args.config, args.overrides) if args.config else ExperimentConfig()
    runs_dir = Path(args.runs) if args.runs else Path(cfg.paths.runs_dir)
    out = Path(args.out) if args.out else Path(cfg.paths.report_dir) / "report_exploratory.md"

    text = build_exploratory_report(
        runs_dir, cfg.eval, subset=args.subset, sigma_max=cfg.model.sigma.max
    )
    write_checked(out, text)
    print(f"exploratory : {out}")
    return 0


def _cmd_figures(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .config import ExperimentConfig
    from .eval.figures import build_figures

    cfg = resolve(args.config, args.overrides) if args.config else ExperimentConfig()
    runs_dir = Path(args.runs) if args.runs else Path(cfg.paths.runs_dir)
    out_dir = Path(args.out) if args.out else Path(cfg.paths.report_dir) / "figures"

    cache_root = Path(args.cache) if args.cache else Path(cfg.paths.cache_root)

    written = build_figures(
        runs_dir,
        out_dir,
        cfg.eval,
        subset=args.subset,
        metadata_csv=None if args.no_data else cfg.paths.metadata_csv,
        cache_root=cache_root if cache_root.is_dir() else None,
        sigma_max=cfg.model.sigma.max,
        schematic=not args.no_schematic,
        per_fold=args.per_fold,
    )
    for path in written:
        print(f"  {path}")
    print(f"\nfigures     : {len(written)} written to {out_dir}")
    return 0


# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except (LabelError, CacheError) as exc:
        print(f"cache error: {exc}", file=sys.stderr)
        return 3
    except SplitError as exc:
        print(f"split error: {exc}", file=sys.stderr)
        return 4
    except SweepError as exc:
        print(f"sweep error: {exc}", file=sys.stderr)
        return 5
    except OOFError as exc:
        print(f"out-of-fold error: {exc}", file=sys.stderr)
        return 7
    except (DescriptiveOnlyError, VocabularyViolation) as exc:
        print(f"reporting rule violated: {exc}", file=sys.stderr)
        return 6
    except WarpError as exc:
        print(f"warp error: {exc}", file=sys.stderr)
        return 8


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
