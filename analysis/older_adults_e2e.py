"""Post hoc BRAR 60+ tradeoff for the dental end-to-end Laplace head (F0090), same bootstrap as verify_f68_brar.py."""
import csv
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import precision as V  # noqa: F401  (sets sys.path for run_sensitivity)
from sensitivity import WS, dental as D

PREDS = WS / "result/nb21/f0090/f0090/preds"
BANDS = WS / "result/nb21/analysis/bands.csv"
HEAD = "H1_LAPLACE"


def load(seed):
    stem = f"{HEAD}_s{seed}"
    val = np.load(PREDS / f"{stem}_val.npz")
    test = np.load(PREDS / f"{stem}_test.npz")
    brar = np.load(PREDS / f"{stem}_brar.npz")
    return {"val": D.table(val, val["age"]), "test": D.table(test, test["age"]),
            "brar": D.table(brar, np.load(PREDS / f"{stem}_brar_age.npy"))}


def audit():
    with BANDS.open(encoding="utf-8") as f:
        refs = list(csv.DictReader(f))
    rng = np.random.default_rng(68018)
    roles = []
    for seed in D.SEEDS:
        t, pops = D.populations(load(seed))
        c, e = pops["external_E0"]
        roles.append((t, c, D.A.subset(e, e["a"] >= 60)))
    for group in zip(*roles):
        for m in group[1:]:
            np.testing.assert_array_equal(group[0]["id"], m["id"])
    sizes = [len(r["id"]) for r in roles[0]]
    assert sizes == [260, 260, 153], sizes

    def metrics(indices):
        out = []
        for triple in roles:
            t, c, e = [D.A.subset(table, i) for table, i in zip(triple, indices)]
            iv = D.A.intervals(D.A.fit_scales(t, "s"), c, e, .10)
            out.append([[100 * iv[k]["cover"].mean(), 2 * iv[k]["half"].mean()] for k in ("u", "age_only")])
        return np.mean(out, axis=0)

    point = metrics([np.arange(n) for n in sizes])
    for j, scale in enumerate(("u", "age_only")):
        r, = [r for r in refs if (r["arm"], r["population"], r["alpha"], r["band"], r["scale"])
              == (HEAD, "external_E0", "0.1", "60+", scale)]
        np.testing.assert_allclose(point[j], [100 * float(r["coverage"]), float(r["mean_width"])])
    draws = []
    for _ in range(4000):
        scores = metrics([rng.integers(n, size=n) for n in sizes])
        draws.append(scores[1] - scores[0])
    result = {HEAD: dict(raw=point[0].tolist(), age_only=point[1].tolist(),
                         difference=(point[1] - point[0]).tolist(),
                         pointwise95=np.percentile(draws, [2.5, 97.5], axis=0).T.tolist())}
    print(result, flush=True)
    _result("F0068_brar_e2e.json").write_text(json.dumps(result, indent=2))


def _result(name):
    path = Path(__file__).resolve().parents[1] / "result" / "analysis" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        audit()
