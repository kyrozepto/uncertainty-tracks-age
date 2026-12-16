"""F0090: end-to-end heteroscedastic Laplace NLL heads (dental ResNeXt and OpenBHB SFCN)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from panocnn.config import config_hash
from panocnn.d2.model import SFCN, D2Config, d2_loss
from panocnn.exp.sweep import load_sweep
from panocnn.losses.objectives import LaplaceNllLoss, build_objective
from panocnn.models.model import build_model

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "configs" / "research" / "f0090_laplace_nll.yaml"
B1 = ROOT / "configs" / "research" / "b1_literature_benchmark.yaml"


def _flat(obj, prefix=""):
    import dataclasses

    out = {}
    for k, v in (dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else obj).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_recipe_matches_b1_dex_except_head_and_seed() -> None:
    ref = _flat(load_sweep(B1).cell("B1_DEX").resolve())
    for cell in load_sweep(SWEEP).cells:
        c = _flat(cell.resolve())
        diff = {k for k in set(ref) | set(c) if ref.get(k) != c.get(k)}
        assert diff <= {"id", "seed", "logging.group", "logging.name", "logging.run_name",
                        "model.literature.kind", "model.bins.num_bins", "model.literature.dex_bins"}, diff
        assert c["model.literature.kind"] == "laplace_nll"


def test_dental_head_forward_backward_and_gradient_reaches_location() -> None:
    cfg = load_sweep(SWEEP).cell("H1_LAPLACE_seed42").resolve(("model.backbone.pretrained=false",))
    assert len({config_hash(c.resolve()) for c in load_sweep(SWEEP).cells}) == 3
    model = build_model(cfg.model)
    objective = build_objective(cfg)
    assert isinstance(objective, LaplaceNllLoss)
    out = model(torch.randn(2, 3, 192, 384))
    assert out.age_pred.shape == (2,) and out.spread.shape == (2,)
    # A fresh scale unit predicts b close to 3 y, so spread close to 3 sqrt 2.
    assert torch.allclose(out.spread, torch.full((2,), 3 * math.sqrt(2)), atol=0.5)
    assert torch.allclose(out.probs.sum(-1), torch.ones(2))
    ages = torch.tensor([14.5, 58.2])
    age = out.age_pred
    age.retain_grad()
    res = objective(out, ages)
    res.total.backward()
    # No stop-gradient: d/d a_hat of |a - a_hat| / b is -sign(a - a_hat) / (2 b) per image.
    b = torch.exp(out.extras["log_scale"]).detach()
    expected = -torch.sign(ages - age.detach()) / (2 * b)
    assert torch.allclose(age.grad, expected, atol=1e-5)
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, unused[:5]


@pytest.mark.parametrize("head,location_grad", [("laplace", "l1_only"), ("laplace_e2e", "nll_only")])
def test_openbhb_heads_differ_only_in_the_stop_gradient(head: str, location_grad: str) -> None:
    torch.manual_seed(0)
    cfg = D2Config(head=head, channels=(4, 4, 4, 4, 4, 4))
    out = {"age_pred": torch.tensor([30.0, 50.0], requires_grad=True),
           "log_scale": torch.tensor([0.0, math.log(2.0)], requires_grad=True)}
    ages = torch.tensor([33.0, 45.0])
    loss, parts = d2_loss(cfg, out, ages)
    loss.backward()
    sign = -torch.sign(ages - out["age_pred"].detach())
    if location_grad == "l1_only":          # L1 mean + stop-gradient NLL
        expected = sign / 2
        assert "nll" in parts and loss.item() > parts["nll"]
    else:                                   # NLL alone, no stop-gradient
        expected = sign / (2 * torch.exp(out["log_scale"].detach()))
        assert loss.item() == pytest.approx(parts["nll"])
    assert torch.allclose(out["age_pred"].grad, expected)
    net = SFCN(cfg)
    o = net(torch.randn(2, 1, 32, 32, 32))
    assert set(o) == {"age_pred", "log_scale"}


class _TinyLaplace(torch.nn.Module):
    """AgeModel contract with the F0090 head on a tiny backbone, for a CPU training loop."""

    def __init__(self, cfg) -> None:
        super().__init__()
        from panocnn.models.literature import LaplaceNllHead

        self.backbone = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(16), torch.nn.ReLU())
        self.head = LaplaceNllHead(16, cfg.model)

    def forward(self, images):
        from panocnn.models.model import ModelOutput

        pooled = self.backbone(images)
        out = self.head(pooled)
        return ModelOutput(pooled=pooled, age_pred=out["age_pred"], logits=out["logits"], probs=out["probs"],
                           spread=out["spread"], extras={"log_scale": out["log_scale"], "age_norm": out["age_norm"]})

    def parameter_groups(self):
        return list(self.backbone.parameters()), list(self.head.parameters())


def test_the_training_loop_drives_the_laplace_head(tmp_path: Path) -> None:
    pytest.importorskip("accelerate")
    from panocnn.train.loop import Trainer
    from tests.test_train_loop import CountingLoader

    cfg = load_sweep(SWEEP).cell("H1_LAPLACE_seed42").resolve((
        "model.backbone.pretrained=false", "train.epochs=6", "train.batch_size=4",
        "train.grad_accumulation=1", "train.num_processes=16", "train.precision=no", "logging.wandb=false"))
    torch.manual_seed(0)
    trainer = Trainer(cfg, _TinyLaplace(cfg), build_objective(cfg), CountingLoader(64, seed=1),
                      CountingLoader(32, seed=2), run_dir=tmp_path / "run", n_train=64)
    history = trainer.fit()
    assert len(history) == 6
    assert history[-1].train_loss < history[0].train_loss
    assert all(math.isfinite(r.val_mae) for r in history)


def test_openbhb_laplace_e2e_trains_and_writes_the_scale(tmp_path, monkeypatch) -> None:
    import csv

    import panocnn.d2.train as tr
    from tests.test_d2 import _meta, _pack

    pack, split_csv = _pack(tmp_path, _meta(40, 6, 6))
    monkeypatch.setattr(tr, "D2Config", lambda head: D2Config(head=head, channels=(4, 8, 8, 8, 8, 8)))
    out = tmp_path / "run"
    summary = tr.main(["--pack", str(pack), "--split", str(split_csv), "--head", "laplace_e2e",
                       "--out", str(out), "--epochs", "2", "--batch", "4", "--workers", "0"])
    assert summary["epochs_run"] == 2
    for role in ("tune", "cal", "internal_test", "external_test"):
        rows = list(csv.DictReader(open(out / f"predictions_{role}.csv")))
        assert rows and {"id", "a", "a_hat", "log_scale"} <= set(rows[0])


def test_openbhb_beta_nll_head_restores_the_l1_location_gradient() -> None:
    """F0092: beta = 0.5 weights each NLL by the stop-gradient b, so d loss / d a_hat = -sign(e) / n."""
    cfg = D2Config(head="laplace_beta", channels=(4, 4, 4, 4, 4, 4))
    out = {"age_pred": torch.tensor([30.0, 50.0], requires_grad=True),
           "log_scale": torch.tensor([0.0, math.log(2.0)], requires_grad=True)}
    ages = torch.tensor([33.0, 45.0])
    loss, parts = d2_loss(cfg, out, ages)
    loss.backward()
    e = (ages - out["age_pred"].detach()).abs()
    b = torch.exp(out["log_scale"].detach())
    assert torch.allclose(out["age_pred"].grad, -torch.sign(ages - out["age_pred"].detach()) / 2)
    # d/d ln b of b_sg * (ln b + |e| / b) = b * (1 - |e| / b) / n = (b - |e|) / n: zero at b = |e|
    assert torch.allclose(out["log_scale"].grad, (b - e) / 2)
    assert parts["nll"] == pytest.approx(float((torch.log(b) + e / b).mean()))
    net = SFCN(cfg)
    o = net(torch.randn(2, 1, 32, 32, 32))
    assert set(o) == {"age_pred", "log_scale"}


def test_openbhb_laplace_beta_trains_and_writes_the_scale(tmp_path, monkeypatch) -> None:
    import csv

    import panocnn.d2.train as tr
    from tests.test_d2 import _meta, _pack

    pack, split_csv = _pack(tmp_path, _meta(40, 6, 6))
    monkeypatch.setattr(tr, "D2Config", lambda head: D2Config(head=head, channels=(4, 8, 8, 8, 8, 8)))
    out = tmp_path / "run"
    summary = tr.main(["--pack", str(pack), "--split", str(split_csv), "--head", "laplace_beta",
                       "--out", str(out), "--epochs", "2", "--batch", "4", "--workers", "0"])
    assert summary["epochs_run"] == 2
    rows = list(csv.DictReader(open(out / "predictions_internal_test.csv")))
    assert rows and {"id", "a", "a_hat", "log_scale"} <= set(rows[0])
