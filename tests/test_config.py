"""Config resolution, coercion, invariants, and hashing.

The previous codebase had zero tests here, and its string-sniffing coercion
silently turned any value containing a dot into a float -- which would have
mangled a timm backbone name. These tests pin the replacement behaviour.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest

from panocnn.config import (
    ConfigError,
    ExperimentConfig,
    PathsConfig,
    config_hash,
    from_dict,
    resolve,
    snapshot,
    to_dict,
)
from panocnn.config.loader import apply_overrides, flatten, load_raw, parse_override

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


# --------------------------------------------------------------------------
# Shipped configs
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["m1_scalar", "m2_dldl_fixed", "m3_dldl_adaptive"])
def test_shipped_model_configs_resolve(name: str) -> None:
    cfg = resolve(CONFIGS / "models" / f"{name}.yaml")
    assert cfg.id
    assert cfg.train.effective_batch_size == 64


def test_m3_inherits_from_reference_via_base() -> None:
    m2 = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    m3 = resolve(CONFIGS / "models" / "m3_dldl_adaptive.yaml")

    # Inherited unchanged from the reference...
    assert m3.model.bins.num_bins == m2.model.bins.num_bins == 201
    assert m3.loss.lambda_kl == m2.loss.lambda_kl
    # ...and the child wins where it overrides.
    assert m2.model.sigma.mode == "fixed"
    assert m3.model.sigma.mode == "adaptive"
    assert m3.id == "M3_dldl_adaptive"


def test_protocol_b_config_requires_a_fold() -> None:
    cfg = resolve(CONFIGS / "protocol_b.yaml")
    assert cfg.split.protocol == "B"
    assert cfg.split.fold == 0


# --------------------------------------------------------------------------
# _base_ inheritance
# --------------------------------------------------------------------------


def test_base_chain_child_wins(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "id: base\nmodel:\n  bins:\n    num_bins: 201\n  head:\n    hidden: 512\n",
        encoding="utf-8",
    )
    (tmp_path / "child.yaml").write_text(
        "_base_: base.yaml\nid: child\nmodel:\n  bins:\n    num_bins: 401\n",
        encoding="utf-8",
    )

    raw = load_raw(tmp_path / "child.yaml")
    assert raw["id"] == "child"
    assert raw["model"]["bins"]["num_bins"] == 401
    # Deep merge: a sibling key the child never mentions survives.
    assert raw["model"]["head"]["hidden"] == 512


def test_circular_base_chain_raises(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("_base_: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("_base_: a.yaml\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="circular"):
        load_raw(tmp_path / "a.yaml")


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        resolve(tmp_path / "nope.yaml")


# --------------------------------------------------------------------------
# Overrides and type-directed coercion
# --------------------------------------------------------------------------


def test_parse_override_rejects_missing_equals() -> None:
    with pytest.raises(ConfigError, match="key.path=value"):
        parse_override("model.bins.num_bins")


def test_override_coerces_by_field_annotation() -> None:
    cfg = resolve(
        CONFIGS / "models" / "m2_dldl_fixed.yaml",
        [
            "model.bins.num_bins=401",
            "train.optim.lr_head=1e-3",
            "logging.wandb=false",
            "train.limit_batches=4",
        ],
    )
    assert cfg.model.bins.num_bins == 401 and isinstance(cfg.model.bins.num_bins, int)
    assert cfg.train.optim.lr_head == pytest.approx(1e-3)
    assert cfg.logging.wandb is False
    assert cfg.train.limit_batches == 4


def test_dotted_string_value_stays_a_string() -> None:
    """The old ``_coerce`` turned anything containing a dot into a float."""
    cfg = resolve(
        CONFIGS / "models" / "m2_dldl_fixed.yaml",
        ["model.backbone.timm_name=convnext_tiny.fb_in22k"],
    )
    assert cfg.model.backbone.timm_name == "convnext_tiny.fb_in22k"


def test_optional_field_accepts_null_token() -> None:
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["train.limit_batches=none"])
    assert cfg.train.limit_batches is None


def test_sequence_override_parses_bracketed_list() -> None:
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["eval.tolerance_years=[1,2,5]"])
    assert cfg.eval.tolerance_years == (1.0, 2.0, 5.0)


def test_literal_field_rejects_an_unlisted_value() -> None:
    with pytest.raises(ConfigError, match="expected one of"):
        resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["train.precision=fp8"])


def test_int_field_rejects_a_non_integer() -> None:
    with pytest.raises(ConfigError, match="expected an int"):
        resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["model.bins.num_bins=201.5"])


def test_unknown_key_raises_and_names_the_key() -> None:
    with pytest.raises(ConfigError, match="model.bins.n_bins"):
        resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["model.bins.n_bins=401"])


def test_unknown_top_level_key_raises() -> None:
    with pytest.raises(ConfigError, match="unknown config key"):
        from_dict({"modell": {}})


def test_apply_overrides_creates_intermediate_levels() -> None:
    data = apply_overrides({}, ["model.bins.num_bins=401"])
    assert data == {"model": {"bins": {"num_bins": "401"}}}


# --------------------------------------------------------------------------
# Protocol invariants -- these must fail at load, not after a GPU hour
# --------------------------------------------------------------------------


def test_effective_batch_size_is_locked_at_64() -> None:
    with pytest.raises(ConfigError, match="locked at 64"):
        resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["train.num_processes=1"])


def test_effective_batch_size_may_be_rebalanced() -> None:
    """16x2x2 and 32x1x2 are both 64; the product is what is locked, not the parts."""
    cfg = resolve(
        CONFIGS / "models" / "m2_dldl_fixed.yaml",
        ["train.batch_size=32", "train.grad_accumulation=1"],
    )
    assert cfg.train.effective_batch_size == 64


def test_adaptive_sigma_requires_strict_bounds() -> None:
    # sigma_max == sigma_init sends v0 to 1 and the bias to +inf. This is exactly
    # what pins the smallest testable upper bound in ablation A3 at sigma_max = 3.
    with pytest.raises(ConfigError, match="min < init < max"):
        resolve(CONFIGS / "models" / "m3_dldl_adaptive.yaml", ["model.sigma.max=2.0"])


def test_a3_smallest_testable_upper_bound_is_accepted() -> None:
    cfg = resolve(CONFIGS / "models" / "m3_dldl_adaptive.yaml", ["model.sigma.max=3.0"])
    assert cfg.model.sigma.v0 == pytest.approx(0.6)
    assert cfg.model.sigma.bias_init == pytest.approx(math.log(1.5), abs=1e-9)


def test_reference_sigma_bias_init_matches_chapter() -> None:
    # ch03:598-599 -- v0 = (2.0-0.5)/(5.0-0.5) = 0.3333, b0 = ln 0.5 = -0.6931.
    cfg = resolve(CONFIGS / "models" / "m3_dldl_adaptive.yaml")
    assert cfg.model.sigma.v0 == pytest.approx(1.0 / 3.0)
    assert cfg.model.sigma.bias_init == pytest.approx(-0.6931, abs=1e-4)


def test_scalar_head_rejects_a_distribution_loss() -> None:
    with pytest.raises(ConfigError, match="scalar head requires"):
        resolve(CONFIGS / "models" / "m1_scalar.yaml", ["loss.name=dldl_joint"])


def test_distribution_head_rejects_sigma_mode_none() -> None:
    with pytest.raises(ConfigError, match="requires model.sigma.mode"):
        resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["model.sigma.mode=none"])


def test_photometric_jitter_is_pinned_off() -> None:
    with pytest.raises(ConfigError, match="pinned at 0.0"):
        resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["augment.brightness_limit=0.2"])


def test_bin_range_must_match_data_range() -> None:
    with pytest.raises(ConfigError, match="must match data age range"):
        resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["model.bins.age_max=90"])


def test_protocol_b_without_a_fold_raises() -> None:
    with pytest.raises(ConfigError, match="split.fold must be set"):
        resolve(CONFIGS / "protocol_b.yaml", ["split.fold=none"])


def test_declared_factor_requires_a_reference() -> None:
    with pytest.raises(ConfigError, match="requires reference_config"):
        resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["declared_factor=bins"])


# --------------------------------------------------------------------------
# Derived quantities
# --------------------------------------------------------------------------


def test_bin_centers_span_the_age_range_on_a_half_year_grid() -> None:
    bins = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml").model.bins
    centers = bins.centers
    assert len(centers) == 201
    assert centers[0] == pytest.approx(0.0)
    assert centers[-1] == pytest.approx(100.0)
    assert bins.delta == pytest.approx(0.5)


def test_oldest_buckets_are_the_two_decade_tails() -> None:
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    assert cfg.eval.buckets[0] == (None, 20.0)
    assert cfg.eval.oldest_buckets == ((50.0, 60.0), (60.0, None))


# --------------------------------------------------------------------------
# Hashing and snapshotting
# --------------------------------------------------------------------------


def test_hash_is_stable_across_key_order() -> None:
    a = from_dict({"model": {"bins": {"num_bins": 401}}, "id": "x"})
    b = from_dict({"id": "x", "model": {"bins": {"num_bins": 401}}})
    assert config_hash(a) == config_hash(b)


def test_hash_ignores_where_and_how_the_run_was_launched() -> None:
    base = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    moved = resolve(
        CONFIGS / "models" / "m2_dldl_fixed.yaml",
        [
            "paths.cache_dir=/kaggle/input/datasets/bahiskaraananda/panocnn-data-v1/cache/img_384x768",
            "paths.runs_dir=/kaggle/working/runs",
            "logging.run_name=something_else",
            "id=renamed",
        ],
    )
    assert config_hash(base) == config_hash(moved)


def test_hash_changes_with_a_substantive_factor() -> None:
    base = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    ablated = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["model.bins.num_bins=401"])
    assert config_hash(base) != config_hash(ablated)


def test_snapshot_round_trips_to_an_equal_config(tmp_path: Path) -> None:
    cfg = resolve(CONFIGS / "models" / "m3_dldl_adaptive.yaml")
    path = snapshot(cfg, tmp_path)
    assert path.is_file()

    restored = resolve(path)
    assert restored == cfg
    assert config_hash(restored) == config_hash(cfg)


def test_flatten_produces_dotted_leaves() -> None:
    flat = flatten(to_dict(resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")))
    assert flat["model.bins.num_bins"] == 201
    assert flat["train.optim.warmup_steps"] == 250


# --------------------------------------------------------------------------
# Portability -- the old package could not run outside Kaggle
# --------------------------------------------------------------------------


def test_default_paths_are_relative_and_platform_neutral() -> None:
    for value in dataclasses.asdict(PathsConfig()).values():
        assert not value.startswith("/"), f"{value!r} is absolute"
        assert "kaggle" not in value.lower(), f"{value!r} names Kaggle in a library default"


def test_a_bare_default_config_is_valid() -> None:
    cfg = ExperimentConfig()
    assert cfg.train.effective_batch_size == 64
    assert cfg.model.bins.num_bins == 201


# --------------------------------------------------------------------------
# The cache directory follows the resolution
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("height", "width", "expected"),
    [(384, 768, "img_384x768"), (320, 640, "img_320x640"), (256, 512, "img_256x512")],
)
def test_the_cache_directory_is_derived_from_the_input_resolution(
    height: int, width: int, expected: str
) -> None:
    """Naming follows panocnn.data.offline.TargetSize.dirname, one pass, one cache."""
    cfg = resolve(
        CONFIGS / "models" / "m2_dldl_fixed.yaml",
        [f"data.image_height={height}", f"data.image_width={width}"],
    )
    assert cfg.paths.cache_dir == f"data/cache/{expected}"


def test_the_derived_cache_directory_follows_the_cache_root() -> None:
    """A launcher injects the root; the resolution decides the directory under it."""
    cfg = resolve(
        CONFIGS / "models" / "m2_dldl_fixed.yaml",
        ["paths.cache_root=/kaggle/input/panocnn-data-v1/cache", "data.image_height=256",
         "data.image_width=512"],
    )
    assert cfg.paths.cache_dir == "/kaggle/input/panocnn-data-v1/cache/img_256x512"


def test_an_explicit_cache_directory_is_left_alone() -> None:
    """The escape hatch for a cache that does not follow the builder's naming."""
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["paths.cache_dir=/somewhere/else"])
    assert cfg.paths.cache_dir == "/somewhere/else"


def test_the_snapshot_records_the_derived_directory(tmp_path: Path) -> None:
    """Provenance is the concrete path read, not the rule that produced it."""
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml", ["data.image_height=320",
                                                             "data.image_width=640"])
    snapshot(cfg, tmp_path)
    text = (tmp_path / "config.snapshot.yaml").read_text(encoding="utf-8")
    assert "img_320x640" in text


def test_the_launcher_injects_the_cache_root_not_a_resolution() -> None:
    """Injecting a resolution directory would flatten the A4 arms onto one cache."""
    from panocnn.platform import kaggle_overrides

    keys = [o.split("=", 1)[0] for o in kaggle_overrides(Path("/kaggle/input/data/cache"))]
    assert "paths.cache_root" in keys
    assert "paths.cache_dir" not in keys
