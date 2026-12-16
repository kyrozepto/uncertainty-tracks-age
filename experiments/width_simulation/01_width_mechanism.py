"""W1 (F0042): mechanism of the adaptive DLDL width. Steps A to E of the registered protocol.

    python experiments/width_simulation/01_width_mechanism.py [--steps ABCDE] [--quick]

Local, CPU. Reads the out-of-fold tables in ``result/runs`` of the thesis repository and writes
``result/nb12``. ``--quick`` shrinks every step to a smoke test and writes ``result/nb12/quick``,
which is never cited.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from panocnn.exp import width_mechanism as wm
from panocnn.losses.targets import gaussian_target

ROOT = Path(__file__).resolve().parents[2] / "result"
FOLDS = range(5)
SEEDS = (0, 1, 2)
SIZES = (1000, 5000, 25000)
POOL = 20000


def oof_table() -> pd.DataFrame:
    frames = [pd.read_csv(ROOT / "runs" / f"m3_dldl_adaptive_fold{k}" / "predictions_test.csv",
                          dtype={"id": str}) for k in FOLDS]
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- A

def step_a(draws: int, rng: np.random.Generator) -> dict:
    torch.set_default_dtype(torch.float64)
    c = torch.as_tensor(wm.GRID)
    worst, worst_abs = 0.0, 0.0
    for _ in range(draws):
        # smooth random logits: a random walk, so p has GP-like structure
        logits = np.cumsum(rng.normal(0, 0.3, size=len(wm.GRID)))
        p = np.exp(logits - logits.max())
        p /= p.sum()
        a = float(rng.uniform(0, 100))
        s = float(rng.uniform(*wm.SIGMA_RANGE))
        sig = torch.tensor(s, requires_grad=True)
        q = torch.exp(-((c - a) ** 2) / (2 * sig**2))
        q = q / q.sum()
        kl = (q * (torch.log(q.clamp_min(1e-300)) - torch.log(torch.as_tensor(p)))).sum()
        (g_auto,) = torch.autograd.grad(kl, sig)
        g_form = float(wm.width_gradient(p, a, s))
        diff = abs(float(g_auto) - g_form)
        worst_abs = max(worst_abs, diff)
        worst = max(worst, diff / max(abs(float(g_auto)), 1e-6))
    torch.set_default_dtype(torch.float32)
    # the float64 target is the implemented one
    ages = torch.as_tensor(rng.uniform(0, 100, 64), dtype=torch.float32)
    sigmas = torch.as_tensor(rng.uniform(*wm.SIGMA_RANGE, 64), dtype=torch.float32)
    impl = gaussian_target(ages, torch.as_tensor(wm.GRID, dtype=torch.float32), sigmas).numpy()
    ours = wm.target64(ages.numpy(), sigmas.numpy())
    return {"draws": draws, "max_relative_error": worst, "max_absolute_error": worst_abs,
            "pass": worst < 1e-4, "target_max_abs_diff_vs_gaussian_target": float(np.abs(impl - ours).max())}


# --------------------------------------------------------------------------- B

def step_b(step: float) -> pd.DataFrame:
    rows = []
    residuals = np.round(np.arange(-10, 10.0001, 0.5), 3)
    for kind in ("gaussian", "skew"):
        for spread in (2.0, 4.0, 6.0):
            for age in (4.0, 40.0, 95.0):
                for r in residuals:
                    mean = age - r
                    p = wm.gaussian_p(mean, spread) if kind == "gaussian" else wm.skew_p(mean, spread, 4.0)
                    rows.append({"p": kind, "s": spread, "age": age, "r": r,
                                 "sigma_star": wm.sigma_star(p, age, step=step)})
    return pd.DataFrame(rows)


def summarise_b(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (kind, s, age), g in df.groupby(["p", "s", "age"]):
        base = float(g.loc[g.r == 0, "sigma_star"].iloc[0])
        dev = float((g.sigma_star - base).abs().max())
        out.append({"p": kind, "s": s, "age": age, "sigma_star_r0": base,
                    "max_abs_change": dev, "max_rel_change": dev / base,
                    "min": float(g.sigma_star.min()), "max": float(g.sigma_star.max())})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- C

def step_c(sds) -> pd.DataFrame:
    rows = []
    for m in (5.0, 30.0, 85.0):
        for sd in sds:
            rows.append({"m": m, "sd": sd, "sigma_star": wm.fixed_point(m, sd**2),
                         "sigma_star_gaussian": wm.fixed_point_gaussian(sd**2)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- D

def step_d() -> dict:
    d = oof_table()
    return {
        "n": int(len(d)),
        "corr_sigma_s": float(np.corrcoef(d.sigma, d.s)[0, 1]),
        "median_s_over_sigma": float((d.s / d.sigma).median()),
        "corr_sigma_age": float(np.corrcoef(d.sigma, d.a)[0, 1]),
        "partial_spearman_sigma_abs_err_given_age": wm.partial_spearman(d.sigma.values, d.abs_err.values, d.a.values),
        "partial_spearman_s_abs_err_given_age": wm.partial_spearman(d.s.values, d.abs_err.values, d.a.values),
        "share_sigma_at_upper_bound_5": float((d.sigma >= 4.999).mean()),
    }


# --------------------------------------------------------------------------- E

class Trunk(nn.Module):
    def __init__(self, d_in: int = 18, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())

    def forward(self, x):
        return self.net(x)


class DldlNet(nn.Module):
    """Distribution head plus the implemented sigma branch, range [0.5, 8], start 2.0."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk()
        self.head = nn.Linear(256, len(wm.GRID))
        self.sigma = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))
        lo, hi = wm.SIGMA_RANGE
        v0 = (wm.SIGMA_PRIOR - lo) / (hi - lo)
        nn.init.xavier_uniform_(self.sigma[-1].weight, gain=0.01)
        nn.init.constant_(self.sigma[-1].bias, math.log(v0 / (1 - v0)))
        self.register_buffer("centers", torch.as_tensor(wm.GRID, dtype=torch.float32))

    def forward(self, x):
        h = self.trunk(x)
        p = torch.softmax(self.head(h), dim=-1)
        lo, hi = wm.SIGMA_RANGE
        sigma = lo + (hi - lo) * torch.sigmoid(self.sigma(h).squeeze(-1))
        pred = (p * self.centers).sum(-1)
        spread = torch.sqrt(((p * self.centers**2).sum(-1) - pred**2).clamp_min(0))
        return pred, {"sigma": sigma, "s": spread, "p": p}

    def loss(self, x, a):
        pred, out = self(x)
        q = gaussian_target(a, self.centers, out["sigma"])
        kl = (q * (torch.log(q.clamp_min(1e-12)) - torch.log(out["p"].clamp_min(1e-12)))).sum(-1).mean()
        anchor = ((torch.log(out["sigma"]) - math.log(wm.SIGMA_PRIOR)) ** 2).mean()
        return kl + (a - pred).abs().mean() + wm.LAMBDA_SIGMA * anchor


class NllNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = Trunk()
        self.mean = nn.Linear(256, 1)
        self.log_scale = nn.Linear(256, 1)
        nn.init.constant_(self.mean.bias, 0.0)
        nn.init.constant_(self.log_scale.bias, math.log(5.0))

    def forward(self, x):
        h = self.trunk(x)
        pred = 30.0 + 20.0 * self.mean(h).squeeze(-1)
        scale = torch.exp(self.log_scale(h).squeeze(-1).clamp(-5, 5))
        return pred, {"scale": scale}

    def loss(self, x, a):
        pred, out = self(x)
        s = out["scale"]
        return (torch.log(s) + 0.5 * ((a - pred) / s) ** 2).mean()


def train(model: nn.Module, x: np.ndarray, a: np.ndarray, seed: int, *, epochs: int, patience: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    n = len(a)
    perm = torch.randperm(n, generator=g).numpy()
    nv = int(round(0.15 * n))
    vi, ti = perm[:nv], perm[nv:]
    xt, at = torch.as_tensor(x[ti]), torch.as_tensor(a[ti], dtype=torch.float32)
    xv, av = torch.as_tensor(x[vi]), torch.as_tensor(a[vi], dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, best_epoch, wait = float("inf"), None, -1, 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(ti), generator=g)
        for start in range(0, len(ti), 128):
            idx = order[start:start + 128]
            opt.zero_grad()
            model.loss(xt[idx], at[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float((model(xv)[0] - av).abs().mean())
        if val < best - 1e-6:
            best, best_epoch, wait = val, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_mae = float((model(xt)[0] - at).abs().mean())
    return {"best_epoch": best_epoch, "epochs_run": epoch + 1, "val_mae": best, "train_mae": train_mae}


def step_e(gen: wm.Generator, sizes, seeds, pool: int, epochs: int, patience: int, log) -> pd.DataFrame:
    rows = []
    for scenario in wm.SCENARIOS:
        for seed in seeds:
            rng = np.random.default_rng(1000 * seed + wm.SCENARIOS.index(scenario))
            test = gen.draw(scenario, pool, rng)
            idx = rng.permutation(pool)
            parts = (idx[: pool // 4], idx[pool // 4: pool // 2], idx[pool // 2:])
            for n in sizes:
                data = gen.draw(scenario, n, rng)
                for kind in ("DLDL", "NLL"):
                    torch.manual_seed(seed)
                    model = DldlNet() if kind == "DLDL" else NllNet()
                    t0 = time.time()
                    fit = train(model, data.x, data.age.astype(np.float32), seed, epochs=epochs, patience=patience)
                    with torch.no_grad():
                        pred, out = model(torch.as_tensor(test.x))
                    pred = pred.numpy().astype(float)
                    candidates = {k: v.numpy().astype(float) for k, v in out.items() if k != "p"}
                    candidates["oracle"] = test.oracle_sd
                    if scenario == "S3":
                        candidates["oracle_seen"] = test.oracle_seen_sd
                    base = wm.conformal_delta(pred, test.age, None, parts)
                    row = {"scenario": scenario, "seed": seed, "n": n, "model": kind, **fit,
                           "test_mae": float(np.abs(pred - test.age).mean()),
                           "W_age": base["width"], "cov_age": base["coverage"], "seconds": time.time() - t0}
                    for name, u in candidates.items():
                        res = wm.conformal_delta(pred, test.age, u, parts)
                        row[f"dW_{name}"] = res["width"] / base["width"] - 1.0
                        row[f"cov_{name}"] = res["coverage"]
                    rows.append(row)
                    log(f"{scenario} seed {seed} n {n} {kind}: test MAE {row['test_mae']:.3f}, "
                        f"train {fit['train_mae']:.3f}, epochs {fit['epochs_run']}, "
                        + ", ".join(f"dW_{k} {row[f'dW_{k}']:+.4f}" for k in candidates)
                        + f" ({row['seconds']:.0f}s)")
    return pd.DataFrame(rows)


def summarise_e(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    ucols = [c for c in df.columns if c.startswith("dW_")]
    for (scenario, n, model), g in df.groupby(["scenario", "n", "model"]):
        row = {"scenario": scenario, "n": n, "model": model,
               "test_mae": g.test_mae.mean(), "train_mae": g.train_mae.mean(), "cov_age": g.cov_age.mean()}
        for c in ucols:
            if g[c].notna().any():
                row[f"{c}_mean"], row[f"{c}_min"], row[f"{c}_max"] = g[c].mean(), g[c].min(), g[c].max()
        ok = g.dW_oracle <= -0.02
        for name in ("sigma", "s", "scale"):
            col = f"dW_{name}"
            if col in g and ok.any() and g[col].notna().any():
                r = (g.loc[ok, col] / g.loc[ok, "dW_oracle"])
                row[f"R_{name}_mean"], row[f"R_{name}_min"], row[f"R_{name}_max"] = r.mean(), r.min(), r.max()
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="ABCDE")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = ROOT / "nb12" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    torch.set_num_threads(4)
    rng = np.random.default_rng(20261111)
    if "A" in args.steps:
        res = step_a(50 if args.quick else 2000, rng)
        (out / "step_a.json").write_text(json.dumps(res, indent=2))
        log(f"A: {res}")
    if "B" in args.steps:
        df = step_b(0.01 if args.quick else 0.001)
        df.to_csv(out / "step_b.csv", index=False)
        summ = summarise_b(df)
        summ.to_csv(out / "step_b_summary.csv", index=False)
        log("B:\n" + summ.round(4).to_string(index=False))
    if "C" in args.steps:
        df = step_c(np.arange(0, 10.01, 2.0 if args.quick else 0.5))
        df.to_csv(out / "step_c.csv", index=False)
        log("C:\n" + df.round(3).to_string(index=False))
    if "D" in args.steps:
        res = step_d()
        (out / "step_d.json").write_text(json.dumps(res, indent=2))
        log(f"D: {res}")
    if "E" in args.steps:
        gen = wm.Generator(oof_table().a.values)
        if args.quick:
            df = step_e(gen, (500,), (0,), 4000, 5, 3, log)
        else:
            df = step_e(gen, SIZES, SEEDS, POOL, 300, 30, log)
        df.to_csv(out / "step_e_fits.csv", index=False)
        summ = summarise_e(df)
        summ.to_csv(out / "step_e_summary.csv", index=False)
        log("E:\n" + summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
