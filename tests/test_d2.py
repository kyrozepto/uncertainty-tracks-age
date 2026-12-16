"""D2 (OpenBHB brain MRI) split, model, loss and an end-to-end CPU smoke run."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from panocnn.d2.data import PackedGM
from panocnn.d2.model import HEADS, SFCN, D2Config, d2_loss
from panocnn.d2.split import assign
from panocnn.d2.train import main as train_main
from panocnn.losses.targets import bin_centers, gaussian_target

ASSET = Path(__file__).resolve().parents[1] / "configs" / "research" / "d2_assets" / "openbhb_split_seed42.csv"


def _meta(n_train=200, n_int=20, n_ext=20):
    rows, rng = [], np.random.default_rng(0)
    for split, n in (("train", n_train), ("internal_test", n_int), ("external_test", n_ext)):
        for i in range(n):
            rows.append({"participant_id": f"{split[:2]}{i:04d}", "split": split, "row": str(i),
                         "age": f"{rng.uniform(6, 85):.1f}", "study": str(i % 3), "sex": "f", "site": "1",
                         "src_sha256": f"{split}{i}"})
    return rows


def test_split_roles_ratios_and_determinism():
    rows = _meta()
    a, b = assign(rows, seed=42), assign(rows, seed=42)
    assert [r["role"] for r in a] == [r["role"] for r in b]
    roles = [r["role"] for r in a if r["split"] == "train"]
    assert set(roles) == {"fit", "tune", "cal"}
    assert 0.6 < roles.count("fit") / len(roles) < 0.8
    assert all(r["role"] == r["split"] for r in a if r["split"] != "train")
    assert [r["role"] for r in assign(rows, seed=7)] != [r["role"] for r in a]


def test_split_drops_byte_identical_duplicate():
    rows = _meta()
    rows[5]["src_sha256"] = rows[9]["src_sha256"]
    out = {r["participant_id"]: r for r in assign(rows)}
    dup = [r for r in out.values() if r.get("role") == "excluded_duplicate"]
    assert len(dup) == 1 and dup[0]["duplicate_of"] in (rows[5]["participant_id"], rows[9]["participant_id"])


@pytest.mark.skipif(not ASSET.is_file(), reason="frozen OpenBHB split not present")
def test_frozen_split_asset():
    if not ASSET.exists():
        pytest.skip('regenerate the split from OpenBHB metadata, see README')
    rows = list(csv.DictReader(open(ASSET)))
    roles = {}
    for r in rows:
        roles[r["role"]] = roles.get(r["role"], 0) + 1
    assert roles == {"fit": 2257, "tune": 319, "cal": 650, "internal_test": 362,
                     "external_test": 395, "excluded_duplicate": 1}
    assert len({r["participant_id"] for r in rows}) == len(rows) == 3984
    meta = json.loads(Path(str(ASSET) + ".meta.json").read_text())
    from panocnn.utils import sha256_file
    assert sha256_file(ASSET) == meta["sha256"]


@pytest.mark.parametrize("head", HEADS)
def test_heads_forward_and_loss(head):
    torch.manual_seed(0)
    cfg = D2Config(head=head, channels=(4, 8, 8, 8, 8, 8))
    model = SFCN(cfg)
    out = model(torch.rand(3, 1, 32, 32, 32))
    assert out["age_pred"].shape == (3,)
    loss, parts = d2_loss(cfg, out, torch.tensor([10.0, 40.0, 70.0]))
    assert torch.isfinite(loss) and "l1" in parts
    loss.backward()
    if head == "adaptive":
        assert torch.allclose(out["sigma"], torch.full((3,), 2.0), atol=1e-5)  # init at sigma_init
    if head in ("dldl", "adaptive"):
        assert torch.allclose(out["probs"].sum(-1), torch.ones(3), atol=1e-5)
        assert (out["spread"] > 0).all()


def test_dldl_loss_matches_panocnn_target():
    cfg = D2Config(head="dldl")
    ages = torch.tensor([20.0, 55.5])
    centers = bin_centers(201, 0.0, 100.0)
    q = gaussian_target(ages, centers, 2.0)
    out = {"probs": q.clone(), "age_pred": (q * centers).sum(-1)}
    loss, parts = d2_loss(cfg, out, ages)
    assert parts["kl"] == pytest.approx(0.0, abs=1e-6)  # KL(q || q) = 0
    assert parts["l1"] < 1e-3 and math.isfinite(loss.item())


def _pack(tmp: Path, rows: list[dict], shape=(32, 32, 32)) -> tuple[Path, Path]:
    pack = tmp / "pack"
    pack.mkdir()
    (pack / "manifest.json").write_text(json.dumps({"scale": 0.02}))
    rng = np.random.default_rng(1)
    for split in ("train", "internal_test", "external_test"):
        n = sum(r["split"] == split for r in rows)
        np.save(pack / f"{split}_gm_u8.npy", rng.integers(0, 80, size=(n, *shape), dtype=np.uint8))
    split_csv = tmp / "split.csv"
    assigned = assign(rows)
    with open(split_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["participant_id", "split", "row", "role", "age"], extrasaction="ignore")
        w.writeheader()
        w.writerows(assigned)
    return pack, split_csv


def test_dataset_reads_scaled_volume(tmp_path):
    pack, split_csv = _pack(tmp_path, _meta(40, 4, 4))
    ds = PackedGM(pack, split_csv, "fit", train=True)
    x, a, pid = ds[0]
    assert x.shape == (1, 32, 32, 32) and x.dtype == torch.float32
    assert float(x.max()) <= 80 * 0.02 + 1e-6 and isinstance(pid, str)


def test_train_end_to_end_cpu(tmp_path, monkeypatch):
    import panocnn.d2.train as tr

    pack, split_csv = _pack(tmp_path, _meta(40, 6, 6))
    monkeypatch.setattr(tr, "D2Config", lambda head: D2Config(head=head, channels=(4, 8, 8, 8, 8, 8)))
    out = tmp_path / "run"
    summary = train_main(["--pack", str(pack), "--split", str(split_csv), "--head", "adaptive",
                          "--out", str(out), "--epochs", "2", "--batch", "4", "--workers", "0"])
    assert summary["epochs_run"] == 2
    for role in ("tune", "cal", "internal_test", "external_test"):
        rows = list(csv.DictReader(open(out / f"predictions_{role}.csv")))
        assert rows and {"id", "a", "a_hat", "spread", "sigma"} <= set(rows[0])
        assert (out / f"predictions_{role}.npz").is_file()


def test_train_pause_and_resume(tmp_path, monkeypatch):
    import panocnn.d2.train as tr

    pack, split_csv = _pack(tmp_path, _meta(40, 6, 6))
    monkeypatch.setattr(tr, "D2Config", lambda head: D2Config(head=head, channels=(4, 8, 8, 8, 8, 8)))
    out = tmp_path / "run"
    base = ["--pack", str(pack), "--split", str(split_csv), "--head", "laplace", "--out", str(out),
            "--epochs", "3", "--patience", "99", "--batch", "4", "--workers", "0", "--resume"]
    first = train_main(base + ["--max-minutes", "1e-6"])
    assert first["status"] == "paused" and first["epochs_run"] == 1
    assert (out / "last.pt").is_file() and not (out / "summary.json").exists()
    second = train_main(base)
    assert second["status"] == "done" and second["epochs_run"] == 3
    assert not (out / "last.pt").exists() and (out / "predictions_external_test.csv").is_file()
    assert [h["epoch"] for h in json.loads((out / "history.json").read_text())] == [0, 1, 2]
    assert train_main(base)["status"] == "done"  # finished runs are not retrained


def test_analysis_conformal_and_readings():
    from panocnn.d2 import analysis as A

    assert A.conformal_q(np.arange(1, 10, dtype=float), 0.10) == 9.0  # ceil(10*0.9)=9th of 9
    assert A.conformal_q(np.arange(1, 5, dtype=float), 0.10) == math.inf
    rng = np.random.default_rng(0)
    n = 4000
    a_hat = rng.uniform(10, 80, n)
    b = 1 + a_hat / 20  # error scale grows with age; u is pure age (mimics uncertainty)
    a = a_hat + rng.laplace(0, b)
    tab = {"id": np.array([str(i) for i in range(n)]), "a": a, "a_hat": a_hat,
           "spread": b * np.exp(rng.normal(0, 0.01, n))}
    tune, cal, test = (A.subset(tab, np.arange(n) % 3 == k) for k in range(3))
    sc = A.fit_scales(tune, "spread")
    iv = A.intervals(sc, cal, test, 0.10)
    assert abs(iv["age_only"]["cover"].mean() - 0.9) < 0.03
    diff = 100 * (iv["age+u"]["half"] - iv["age_only"]["half"]) / iv["age_only"]["half"].mean()
    ci = A.bootstrap_ci(diff, 0.95)
    assert A.classify(ci, True) == "no_useful_narrowing"
    assert A.mechanism(test, "spread")["r2_logu_on_ahat_quadratic"] > 0.95
    assert A.classify((-9.0, -6.0), True) == "useful_narrowing"
    assert A.classify((-9.0, -6.0), False) == "inconclusive"
    assert A.d2_reading({"dldl": "no_useful_narrowing", "laplace": "inconclusive"}) == \
        "age_mimics_uncertainty_replicated"
    assert A.d2_reading({"dldl": "inconclusive", "laplace": "useful_narrowing"}) == "not_replicated"
    half = A.e1_halves(np.array([str(i) for i in range(11)]))
    assert half.sum() == 5 and np.array_equal(half, A.e1_halves(np.array([str(i) for i in range(11)])))


def test_train_wandb_offline_tune_only(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    import panocnn.d2.train as tr

    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    logged, inits = [], []

    class FakeRun:
        summary: dict = {}

        def define_metric(self, *a, **k):
            pass

        def log(self, d):
            logged.append(d)

        def finish(self, **k):
            pass

    import wandb

    monkeypatch.setattr(wandb, "init", lambda **k: inits.append(k) or FakeRun())
    pack, split_csv = _pack(tmp_path, _meta(40, 6, 6))
    monkeypatch.setattr(tr, "D2Config", lambda head: D2Config(head=head, channels=(4, 8, 8, 8, 8, 8)))
    base = ["--pack", str(pack), "--split", str(split_csv), "--head", "adaptive", "--out", str(tmp_path / "r"),
            "--epochs", "2", "--patience", "99", "--batch", "4", "--workers", "0", "--resume",
            "--wandb-project", "test"]
    assert train_main(base + ["--max-minutes", "1e-6"])["status"] == "paused"
    assert train_main(base)["status"] == "done"
    assert len(inits) == 2 and inits[0]["id"] == inits[1]["id"] and inits[0]["resume"] == "allow"
    assert [d["epoch"] for d in logged] == [0, 1]
    keys = set().union(*logged)
    assert {"tune/mae", "train/kl", "tune/mean_sigma"} <= keys
    assert not any(k.startswith(("test", "cal", "internal", "external")) for k in keys)
