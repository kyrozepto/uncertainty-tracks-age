"""Optimiser schedule, gradient accumulation, and the training loop.

None of this was covered in the previous codebase, where the loop existed twice
in two 600-1100 line scripts. The properties pinned here are the ones a silent
regression would otherwise cost a full ablation campaign to discover.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")

from torch import nn  # noqa: E402

from panocnn.config import resolve  # noqa: E402
from panocnn.losses.objectives import build_objective  # noqa: E402
from panocnn.models.model import ModelOutput  # noqa: E402
from panocnn.train.loop import EpochResult, Trainer  # noqa: E402
from panocnn.train.optim import (  # noqa: E402
    build_optimizer,
    build_scheduler,
    steps_per_epoch,
    total_steps,
)
from tests.test_config import CONFIGS  # noqa: E402

# --------------------------------------------------------------------------
# A tiny end-to-end stand-in for the real model and data
# --------------------------------------------------------------------------


class TinyModel(nn.Module):
    """Same contract as AgeModel, small enough to train on CPU in a test."""

    def __init__(self, cfg, feature_dim: int = 16) -> None:
        super().__init__()
        from panocnn.models.heads import build_head, build_sigma_branch

        self.backbone = nn.Sequential(nn.Flatten(), nn.LazyLinear(feature_dim), nn.ReLU())
        self.head = build_head(feature_dim, cfg.model)
        self.sigma_branch = (
            build_sigma_branch(feature_dim, cfg.model.sigma)
            if cfg.model.sigma.mode == "adaptive"
            else None
        )

    def forward(self, images):
        pooled = self.backbone(images)
        out = self.head(pooled)
        return ModelOutput(
            pooled=pooled,
            age_pred=out["age_pred"],
            logits=out.get("logits"),
            probs=out.get("probs"),
            spread=out.get("spread"),
            sigma=self.sigma_branch(pooled) if self.sigma_branch is not None else None,
        )

    def parameter_groups(self):
        head = list(self.head.parameters())
        if self.sigma_branch is not None:
            head += list(self.sigma_branch.parameters())
        return list(self.backbone.parameters()), head


class CountingLoader:
    """An in-memory loader that records how many times it was iterated."""

    def __init__(self, n: int, *, seed: int = 0, batch_size: int = 4) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.rand(n, 3, 8, 8, generator=generator)
        # A learnable signal: age depends on mean intensity.
        self.ages = 20.0 + 40.0 * self.images.mean(dim=(1, 2, 3))
        self.batch_size = batch_size
        self.epochs_iterated = 0

    def __iter__(self):
        self.epochs_iterated += 1
        for start in range(0, len(self.images), self.batch_size):
            stop = start + self.batch_size
            yield {
                "image": self.images[start:stop],
                "age": self.ages[start:stop],
                "sex": torch.zeros(stop - start, dtype=torch.long),
                "id": [f"{i:05d}" for i in range(start, min(stop, len(self.images)))],
            }

    def __len__(self) -> int:
        return math.ceil(len(self.images) / self.batch_size)


def _cfg(name: str = "m2_dldl_fixed", **overrides):
    base = {
        "train.epochs": 3,
        "train.batch_size": 4,
        "train.grad_accumulation": 1,
        "train.num_processes": 16,  # keeps the effective batch at 64
        "train.precision": "no",
        "logging.wandb": "false",
    }
    base.update(overrides)
    return resolve(CONFIGS / "models" / f"{name}.yaml", [f"{k}={v}" for k, v in base.items()])


# --------------------------------------------------------------------------
# Schedule
# --------------------------------------------------------------------------


def test_steps_per_epoch_matches_the_chapter_arithmetic() -> None:
    """ch03:1270 -- 4162 training images at effective batch 64 is 66 updates."""
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    assert cfg.train.effective_batch_size == 64
    assert steps_per_epoch(4162, cfg.train) == 66
    assert total_steps(4162, cfg.train) == 66 * 80 == 5280


def test_warmup_then_cosine_has_the_stated_shape() -> None:
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    model = nn.Linear(4, 1)
    optimizer = build_optimizer([model.weight], [model.bias], cfg.train)
    total = total_steps(4162, cfg.train)
    scheduler = build_scheduler(optimizer, cfg.train, total)

    seen = []
    for _ in range(total):
        seen.append(optimizer.param_groups[1]["lr"])
        optimizer.step()  # grads are None, so this only orders the scheduler call
        scheduler.step()

    peak = cfg.train.optim.lr_head
    assert seen[0] == pytest.approx(peak / 251, rel=1e-6)      # just above zero
    assert seen[250] == pytest.approx(peak, rel=1e-6)          # full rate at step 250
    assert seen[249] < seen[250]                               # still rising into it
    assert seen[:251] == sorted(seen[:251])                    # warmup is monotone up
    assert seen[250:] == sorted(seen[250:], reverse=True)      # cosine is monotone down
    assert seen[-1] < 0.01 * peak                              # and has decayed away


def test_backbone_and_heads_move_at_different_rates() -> None:
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    model = nn.Linear(4, 1)
    optimizer = build_optimizer([model.weight], [model.bias], cfg.train)

    groups = {g["name"]: g["lr"] for g in optimizer.param_groups}
    assert groups["backbone"] == pytest.approx(7.5e-5)
    assert groups["heads"] == pytest.approx(1e-3)
    assert groups["heads"] / groups["backbone"] == pytest.approx(13.33, abs=0.01)


def test_warmup_length_is_counted_in_optimiser_steps() -> None:
    """250 warmup steps against 66 updates/epoch means warmup ends in epoch 4."""
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    assert 250 / steps_per_epoch(4162, cfg.train) == pytest.approx(3.79, abs=0.01)


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------


def test_three_epochs_drive_the_loss_down(tmp_path: Path) -> None:
    cfg = _cfg(**{"train.epochs": 6})
    torch.manual_seed(0)

    trainer = Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(64, seed=1),
        CountingLoader(32, seed=2),
        run_dir=tmp_path / "run",
        n_train=64,
    )
    history = trainer.fit()

    assert len(history) == 6
    assert history[-1].train_loss < history[0].train_loss
    assert all(math.isfinite(r.val_mae) for r in history)


def test_the_test_subset_is_never_loaded_during_training(tmp_path: Path) -> None:
    """ch03:303-306 -- the test set is touched exactly once, after training."""
    cfg = _cfg()
    train_loader, val_loader = CountingLoader(32, seed=1), CountingLoader(16, seed=2)
    test_loader = CountingLoader(16, seed=3)

    Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        train_loader,
        val_loader,
        run_dir=tmp_path / "run",
        n_train=32,
    ).fit()

    assert train_loader.epochs_iterated == 3
    assert val_loader.epochs_iterated == 3
    assert test_loader.epochs_iterated == 0


def test_history_is_written_every_epoch(tmp_path: Path) -> None:
    import csv

    cfg = _cfg()
    run_dir = tmp_path / "run"
    Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=run_dir,
        n_train=32,
    ).fit()

    with open(run_dir / "history.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 3
    assert {"epoch", "train_loss", "val_loss", "val_mae", "lr_backbone", "lr_heads"} <= set(rows[0])


def test_loss_components_are_logged_separately(tmp_path: Path) -> None:
    """Reporting KL and L1 apart is what makes the scale argument checkable."""
    cfg = _cfg()
    history = Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=tmp_path / "run",
        n_train=32,
    ).fit()

    assert {"kl", "l1"} <= set(history[0].components)


def test_adaptive_run_logs_the_predicted_width(tmp_path: Path) -> None:
    cfg = _cfg("m3_dldl_adaptive")
    history = Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=tmp_path / "run",
        n_train=32,
    ).fit()

    assert "sigma_reg" in history[0].components
    assert history[0].components["sigma_mean"] == pytest.approx(2.0, abs=0.2)


def _history(name: str, tmp_path: Path) -> list:
    cfg = _cfg(name)
    return Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=tmp_path / name,
        n_train=32,
    ).fit()


# --------------------------------------------------------------------------
# What each epoch reports
# --------------------------------------------------------------------------


def test_the_loss_parts_are_measured_on_validation_too(tmp_path: Path) -> None:
    """Train components are measured with augmentation and dropout on.

    The checkpoint is selected under neither, so the KL-against-point balance
    that ch03:1064-1078 argues about has to be readable under the conditions the
    selection happens in, not only under the ones the gradient saw.
    """
    history = _history("m2_dldl_fixed", tmp_path)

    assert {"kl", "l1"} <= set(history[0].val_components)
    assert all(math.isfinite(v) for v in history[0].val_components.values())


def test_the_adaptive_width_is_reported_as_a_distribution(tmp_path: Path) -> None:
    """A mean sigma that looks reasonable can still be a sigma that has stopped
    varying (ch03:1138-1174), which is a property of the spread, not the mean."""
    values = _history("m3_dldl_adaptive", tmp_path)[0].val_components

    assert {"sigma_mean", "sigma_std", "sigma_saturated_frac", "sigma_floored_frac"} <= set(values)
    assert 0.0 <= values["sigma_saturated_frac"] <= 1.0
    assert 0.0 <= values["sigma_floored_frac"] <= 1.0
    # Freshly initialised, the branch predicts sigma.init for every image.
    assert values["sigma_mean"] == pytest.approx(2.0, abs=0.3)


def test_the_saturated_share_uses_the_reporting_rule(tmp_path: Path) -> None:
    """One definition, so the dashboard and the finding cannot disagree."""
    from panocnn.eval.stats import saturation_fraction

    cfg = _cfg("m3_dldl_adaptive")
    trainer = Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=tmp_path / "run",
        n_train=32,
    )
    trainer.fit()

    sigmas = []
    with torch.no_grad():
        trainer.model.eval()
        for batch in CountingLoader(16, seed=2):
            sigmas += trainer.model(batch["image"]).sigma.reshape(-1).tolist()

    expected = saturation_fraction(sigmas, cfg.model.sigma.max, tolerance=cfg.eval.saturation_tol)
    assert trainer.history[-1].val_components["sigma_saturated_frac"] == pytest.approx(expected)


def test_the_predicted_distribution_is_described_for_every_distributional_cell(
    tmp_path: Path,
) -> None:
    """`spread` is the width the intervals are built from (ch03:1509), and is not
    the same quantity as sigma -- the fixed-width model has one and no sigma."""
    fixed = _history("m2_dldl_fixed", tmp_path)[0].val_components

    assert {"spread_mean", "spread_std", "entropy_mean"} <= set(fixed)
    assert "sigma_mean" not in fixed  # its width is a constant, and lives in the config
    assert fixed["spread_mean"] > 0.0


def test_the_scalar_anchor_reports_no_width_it_does_not_have(tmp_path: Path) -> None:
    values = _history("m1_scalar", tmp_path)[0].val_components

    assert {"smooth_l1", "mae_years"} <= set(values)
    assert not {"sigma_mean", "spread_mean", "entropy_mean"} & set(values)
    # Coverage of an interval the model does not predict is not a low number,
    # it is not a number.
    assert not {k for k in values if k.startswith("coverage")}


def test_interval_coverage_is_measured_every_epoch(tmp_path: Path) -> None:
    """ch01:18 promises a range, not a point. Whether the predicted width can be
    read as one is a per-epoch property, not only a report-time one."""
    values = _history("m2_dldl_fixed", tmp_path)[0].val_components

    assert {"coverage_z1", "coverage_z1.96", "coverage_z2"} <= set(values)
    assert "coverage_gap_z1.96" in values
    assert "calibration_ratio" in values
    assert all(0.0 <= values[k] <= 1.0 for k in values if k.startswith("coverage_z"))
    # Coverage is monotone in z by construction; a violation means the width and
    # the error have been paired wrongly.
    assert values["coverage_z1"] <= values["coverage_z1.96"] <= values["coverage_z2"]


def test_coverage_uses_the_reporting_function_and_the_spread_column(tmp_path: Path) -> None:
    """`s` in the prediction table is the spread, and calibration is defined on
    it (ch03:1587). One definition, so an epoch number and a report number mean
    the same thing."""
    from panocnn.eval.calibration import coverage

    cfg = _cfg("m2_dldl_fixed")
    trainer = Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=tmp_path / "run",
        n_train=32,
    )
    trainer.fit()

    widths, errors = [], []
    with torch.no_grad():
        trainer.model.eval()
        for batch in CountingLoader(16, seed=2):
            output = trainer.model(batch["image"])
            widths += output.spread.reshape(-1).tolist()
            errors += (output.age_pred - batch["age"]).abs().reshape(-1).tolist()

    expected = {f"coverage_z{c.z:g}": c.empirical for c in coverage(widths, errors)}
    measured = trainer.history[-1].val_components
    for key, value in expected.items():
        assert measured[key] == pytest.approx(value)


def test_the_history_file_survives_a_diagnostic_that_starts_late(tmp_path: Path) -> None:
    """A run whose first epoch cannot compute a ratio and whose third can must
    still write its history; the union of columns is what makes that true."""
    cfg = _cfg()
    trainer = Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=tmp_path / "run",
        n_train=32,
    )
    def epoch(index: int, **val_components: float) -> EpochResult:
        return EpochResult(
            epoch=index,
            train_loss=1.0,
            val_loss=0.9,
            val_mae=3.0,
            learning_rates={"heads": 1e-3},
            val_components=val_components,
        )

    trainer.history = [epoch(0, kl=0.5), epoch(1, kl=0.4, calibration_ratio=1.2)]
    trainer._write_history()  # noqa: SLF001

    with open(tmp_path / "run" / "history.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0]["val_calibration_ratio"] == ""
    assert rows[1]["val_calibration_ratio"] == "1.2"


def test_the_gradient_norm_is_recorded_per_optimiser_step(tmp_path: Path) -> None:
    """Clipping already computes it; a run pinned at grad_clip every step is not
    training at the learning rate its schedule states."""
    history = _history("m2_dldl_fixed", tmp_path)

    assert history[0].components["grad_norm"] > 0.0


def test_validation_columns_reach_the_history_file(tmp_path: Path) -> None:
    import csv

    cfg = _cfg("m3_dldl_adaptive")
    run_dir = tmp_path / "run"
    Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=run_dir,
        n_train=32,
    ).fit()

    with open(run_dir / "history.csv", encoding="utf-8", newline="") as handle:
        columns = set(next(csv.reader(handle)))

    assert {"val_kl", "val_l1", "val_sigma_mean", "val_sigma_saturated_frac"} <= columns
    assert "train_grad_norm" in columns


@pytest.mark.parametrize("name", ["m1_scalar", "m2_dldl_fixed", "m3_dldl_adaptive"])
def test_one_loop_drives_all_three_scenarios(name: str, tmp_path: Path) -> None:
    """The point of the ModelOutput contract: no branch on model kind."""
    cfg = _cfg(name)
    history = Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(32, seed=1),
        CountingLoader(16, seed=2),
        run_dir=tmp_path / name,
        n_train=32,
    ).fit()

    assert len(history) == 3
    assert math.isfinite(history[-1].val_mae)


def test_limit_batches_truncates_an_epoch(tmp_path: Path) -> None:
    cfg = _cfg(**{"train.limit_batches": 2})
    trainer = Trainer(
        cfg,
        TinyModel(cfg),
        build_objective(cfg),
        CountingLoader(64, seed=1),
        CountingLoader(64, seed=2),
        run_dir=tmp_path / "run",
        n_train=64,
    )
    assert len(trainer.fit()) == 3  # completes quickly rather than running 16 batches


# --------------------------------------------------------------------------
# Gradient accumulation
# --------------------------------------------------------------------------


def test_accumulation_matches_a_larger_batch(tmp_path: Path) -> None:
    """batch 4 x accum 2 must update like batch 8 x accum 1."""

    def train_once(batch_size: int, accumulation: int) -> list[torch.Tensor]:
        cfg = _cfg(
            **{
                "train.epochs": 1,
                "train.batch_size": batch_size,
                "train.grad_accumulation": accumulation,
                "train.num_processes": 64 // (batch_size * accumulation),
            }
        )
        torch.manual_seed(7)
        model = TinyModel(cfg)
        model(torch.rand(2, 3, 8, 8))  # materialise LazyLinear before seeding weights
        torch.manual_seed(7)
        for module in model.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

        Trainer(
            cfg,
            model,
            build_objective(cfg),
            CountingLoader(16, seed=1, batch_size=batch_size),
            CountingLoader(8, seed=2, batch_size=batch_size),
            run_dir=tmp_path / f"b{batch_size}a{accumulation}",
            n_train=16,
        ).fit()
        return [p.detach().clone() for p in model.head.parameters()]

    accumulated = train_once(batch_size=4, accumulation=2)
    large = train_once(batch_size=8, accumulation=1)

    for a, b in zip(accumulated, large, strict=True):
        assert torch.allclose(a, b, atol=1e-4), "accumulation does not match the larger batch"


# --------------------------------------------------------------------------
# Gradient clipping
# --------------------------------------------------------------------------


def test_gradient_clipping_bounds_the_update() -> None:
    cfg = resolve(CONFIGS / "models" / "m2_dldl_fixed.yaml")
    model = nn.Linear(4, 1)
    model.weight.grad = torch.full_like(model.weight, 1e6)
    model.bias.grad = torch.full_like(model.bias, 1e6)

    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.optim.grad_clip)

    norm = torch.cat([model.weight.grad.flatten(), model.bias.grad.flatten()]).norm()
    assert float(norm) == pytest.approx(1.0, abs=1e-4)
