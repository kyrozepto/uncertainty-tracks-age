"""Subject-level fit / tune / calibration split of the OpenBHB official train set.

The official ``internal_test`` and ``external_test`` splits are kept unchanged. The train
split is divided by a seeded SHA-256 ordering inside strata of (age band x source study),
so the assignment depends on nothing but the participant ids, the seed and the ratios --
no RNG implementation can drift it. Byte-identical source volumes (same ``src_sha256``)
are collapsed to one kept row; the others are marked ``excluded_duplicate``.
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

ROLES = ("fit", "tune", "cal")
DEFAULT_RATIOS = (0.70, 0.10, 0.20)
AGE_BANDS = (0, 10, 20, 30, 40, 50, 60)  # last band is 60+


def age_band(age: float) -> int:
    return max(b for b in AGE_BANDS if age >= b)


def order_key(seed: int, pid: str) -> str:
    return hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest()


def assign(rows: list[dict], *, seed: int = 42, ratios=DEFAULT_RATIOS) -> list[dict]:
    """Return rows with a ``role`` column: fit/tune/cal for train, the official split otherwise."""
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1, got {ratios}")
    out = [dict(r) for r in rows]

    first_by_hash: dict[str, str] = {}
    for r in sorted(out, key=lambda r: r["participant_id"]):
        h = r.get("src_sha256") or ""
        if h and h in first_by_hash:
            r["role"] = "excluded_duplicate"
            r["duplicate_of"] = first_by_hash[h]
        elif h:
            first_by_hash[h] = r["participant_id"]

    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in out:
        if r.get("role") == "excluded_duplicate":
            continue
        if r["split"] != "train":
            r["role"] = r["split"]
            continue
        strata[(age_band(float(r["age"])), r["study"])].append(r)

    for members in strata.values():
        members.sort(key=lambda r: order_key(seed, r["participant_id"]))
        n = len(members)
        cut_fit = round(n * ratios[0])
        cut_tune = cut_fit + round(n * ratios[1])
        for i, r in enumerate(members):
            r["role"] = "fit" if i < cut_fit else "tune" if i < cut_tune else "cal"
    return out


def write_split(metadata_csv: str | Path, out_csv: str | Path, *, seed: int = 42, ratios=DEFAULT_RATIOS) -> Path:
    with open(metadata_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    assigned = assign(rows, seed=seed, ratios=ratios)
    cols = ["participant_id", "split", "row", "role", "age", "sex", "site", "study", "duplicate_of"]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in sorted(assigned, key=lambda r: (r["split"], int(r["row"]))):
            w.writerow({c: r.get(c, "") for c in cols})
    return out_csv


if __name__ == "__main__":  # pragma: no cover
    import argparse
    import json

    from panocnn.utils import sha256_file

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metadata")
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    path = write_split(a.metadata, a.out, seed=a.seed)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["role"]] += 1
    meta = {"source": str(a.metadata), "source_sha256": sha256_file(Path(a.metadata)), "seed": a.seed,
            "ratios": DEFAULT_RATIOS, "counts": dict(counts), "sha256": sha256_file(path)}
    Path(str(path) + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
