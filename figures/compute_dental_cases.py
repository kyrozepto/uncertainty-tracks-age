"""Dental qualitative cases and saliency (CPU): adaptive-width DLDL (M3, seed 42) on BRAR.

Case selection uses only the stored predictions (result/nb17/b1_unc/b1_unc/preds) and the tune
half of the validation set (SHA-256 halving, seed 20261206, as in result/nb17/tmi_cpu):
  * gallery: predicted age in [30, 40] y, the 3 lowest and 3 highest residual spreads z;
  * saliency sample: 34 further BRAR images drawn with a fixed seed.
The selected images are then re-inferred from best.pt on CPU. The run stops if the re-inferred
predicted age departs from the stored one by more than 0.05 y. For each image it writes the
Grad-CAM maps (last ResNeXt stage, ReLU, upsampled) of the predicted age and of the spread, and
their Spearman correlation over pixels.

    python compute_dental_cases.py --brar <BRAR dir> --ckpt <best.pt> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
PANO = WS
sys.path.insert(0, str(PANO))

PREDS = WS / "result" / "nb17" / "b1_unc" / "b1_unc" / "preds"
MODEL = "M3_dldl_adaptive"
WINDOW = (30.0, 40.0)
N_SIDE = 3
N_SAMPLE = 34
SEED = 20261210
TUNE_CAL_SEED = 20261206


def table(z: dict, ages: np.ndarray) -> dict[str, np.ndarray]:
    return {"id": z["ids"].astype(str), "a": ages.astype(float), "a_hat": z["a_hat"].astype(float),
            "s": z["s"].astype(float), "probs": z["probs"].astype(np.float32), "centers": z["centers"]}


def select() -> tuple[dict, dict]:
    from panocnn.d2 import analysis as A

    val = np.load(PREDS / f"{MODEL}_val.npz")
    brar = np.load(PREDS / f"{MODEL}_brar.npz")
    v = table(val, val["age"])
    b = table(brar, np.load(PREDS / f"{MODEL}_brar_age.npy"))
    keys = np.array([hashlib.sha256(f"{TUNE_CAL_SEED}:{i}".encode()).hexdigest() for i in v["id"]])
    tune_idx = np.argsort(keys, kind="stable")[: len(keys) // 2]
    tune = {k: v[k][tune_idx] for k in ("a", "a_hat", "s")}
    sc = A.fit_scales(tune, "s")
    z = sc.z(np.maximum(b["s"], 1e-6), b["a_hat"])
    inwin = np.flatnonzero((b["a_hat"] >= WINDOW[0]) & (b["a_hat"] <= WINDOW[1]))
    order = inwin[np.argsort(z[inwin])]
    low, high = order[:N_SIDE].tolist(), order[-N_SIDE:][::-1].tolist()
    rest = np.setdiff1d(np.arange(len(z)), low + high)
    sample = np.random.default_rng(SEED).choice(rest, N_SAMPLE, replace=False).tolist()
    sel = {"window": WINDOW, "beta": sc.beta, "g": sc.co.tolist(),
           "low": low, "high": high, "sample": sample}
    b["z"] = z
    return sel, b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--brar", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True, help="best.pt or published .safetensors")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    from scipy.stats import spearmanr

    from panocnn.data.dataset import build_dataloader, build_dataset
    from panocnn.data.offline import CacheSpec, TargetSize, build_cache
    from panocnn.exp.external_age import stage_blind, staged_rows
    from panocnn.exp.sweep import load_sweep
    from panocnn.models.model import build_model
    from panocnn.train.checkpoint import load_model_weights

    sel, b = select()
    idx = sel["low"] + sel["high"] + sel["sample"]
    names = [b["id"][i] for i in idx]
    images = []
    for n in names:
        found = sorted(args.brar.glob(f"**/{n}"))
        if not found:
            raise SystemExit(f"{n} not found under {args.brar}")
        images.append(found[0])

    stage = args.out / "stage"
    mapping = stage_blind(images, stage)
    cache = args.out / "cache"
    build_cache(CacheSpec(source_dirs=(stage,), output_dir=cache, targets=(TargetSize(768, 384),)))
    rows = staged_rows(mapping)
    source_of = {m["id"]: m["source"] for m in mapping}

    sweep = load_sweep(PANO / "configs" / "sweeps" / "layer1_main.yaml")
    cfg = sweep.cell(MODEL).resolve((f"paths.cache_root={cache.as_posix()}", "data.num_workers=0"))
    net = build_model(cfg.model)
    if args.ckpt.suffix == ".safetensors":   # published weights (hf-space/tools/publish_weights.py)
        from safetensors.torch import load_file
        net.load_state_dict(load_file(str(args.ckpt)), strict=True)
    else:
        load_model_weights(net, args.ckpt)
    net.eval()

    feats = {}
    layer = net.backbone.layer4
    layer.register_forward_hook(lambda m, i, o: feats.__setitem__("f", o))

    loader = build_dataloader(build_dataset(cfg, list(rows), train=False), cfg.data, 1, shuffle=False)
    pos = {b["id"][i]: i for i in idx}
    records, cams, inputs = [], {}, {}
    for batch in loader:
        x = batch["image"] if isinstance(batch, dict) else batch[0]
        rid = batch["id"][0] if isinstance(batch, dict) else batch[-1][0]
        src = source_of[rid]
        x = x.float().requires_grad_(False)
        out = net(x)
        age, spread = out.age_pred.squeeze(), out.spread.squeeze()
        maps = {}
        for name, target in (("age", age), ("spread", spread)):
            net.zero_grad()
            grad = torch.autograd.grad(target, feats["f"], retain_graph=True)[0]
            w = grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((w * feats["f"]).sum(1, keepdim=True))
            cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam.squeeze().detach().numpy()
            maps[name] = cam / (cam.max() + 1e-12)
        i = pos[src]
        gap = abs(float(age) - b["a_hat"][i])
        if gap > 0.05:
            raise SystemExit(f"{src}: re-inferred age differs from stored by {gap:.3f} y")
        rho = float(spearmanr(maps["age"].ravel(), maps["spread"].ravel()).correlation)
        group = "low" if i in sel["low"] else "high" if i in sel["high"] else "sample"
        records.append({"id": src, "group": group, "a": float(b["a"][i]), "a_hat": float(b["a_hat"][i]),
                        "s": float(b["s"][i]), "z": float(b["z"][i]), "gap": gap, "rho_cam": rho})
        cams[src] = np.stack([maps["age"], maps["spread"]]).astype(np.float16)
        inputs[src] = x.squeeze().numpy().astype(np.float16)
        print(f"{src} {group} rho={rho:.3f} gap={gap:.4f}", flush=True)

    np.savez_compressed(args.out / "dental_cams.npz", **{f"cam__{k}": v for k, v in cams.items()},
                        **{f"img__{k}": v for k, v in inputs.items()})
    np.savez_compressed(args.out / "dental_dists.npz", ids=b["id"][idx], probs=b["probs"][idx],
                        centers=b["centers"], a=b["a"][idx], a_hat=b["a_hat"][idx], s=b["s"][idx], z=b["z"][idx])
    (args.out / "dental_cases.json").write_text(json.dumps({"selection": sel, "records": records}, indent=2))


if __name__ == "__main__":
    main()
