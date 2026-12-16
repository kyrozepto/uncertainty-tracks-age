"""Train / predict one D2 run. Selection on tune MAE; predictions written for every role.

    python -m panocnn.d2.train --pack PACK --split SPLIT.csv --head dldl --out runs/D2_dldl_s42

With ``--resume`` a run continues from ``last.pt`` (written after every epoch), so one fit may
span several Kaggle sessions. When ``--max-minutes`` runs out the run is *paused*: ``last.pt`` is
kept, no predictions or ``summary.json`` are written, and the returned summary has
``status == "paused"``. A finished run has ``summary.json`` with ``status == "done"``.

W&B (``--wandb-project``) logs fit/tune curves only -- never test or calibration outcomes, so the
dashboard cannot unblind F0048. The run id is ``D2_<head>_s<seed>-<hash8>`` of the training
settings, so a paused run resumes the same curve in the next session (logged step = epoch).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from panocnn.d2.data import PackedGM
from panocnn.d2.model import HEADS, SFCN, D2Config, d2_loss

PRED_ROLES = ("tune", "cal", "internal_test", "external_test")


def loader(ds, batch: int, shuffle: bool, workers: int, persistent: bool = True) -> DataLoader:
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=shuffle,
                      persistent_workers=persistent and workers > 0)


def shutdown(*dls: DataLoader) -> None:
    """Stop persistent workers now instead of whenever the loader is garbage-collected."""
    for dl in dls:
        it = getattr(dl, "_iterator", None)
        if it is not None and hasattr(it, "_shutdown_workers"):
            it._shutdown_workers()
        dl._iterator = None


@torch.no_grad()
def predict(model, dl, device, amp: bool) -> list[dict]:
    model.eval()
    rows = []
    for x, a, ids in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x.to(device, non_blocking=True))
        n = len(ids)
        for i in range(n):
            r = {"id": ids[i], "a": float(a[i]), "a_hat": float(out["age_pred"][i])}
            for k in ("spread", "sigma", "log_scale"):
                if k in out:
                    r[k] = float(out[k][i])
            if "probs" in out:
                r["_probs"] = out["probs"][i].float().cpu().numpy()
            rows.append(r)
    return rows


def write_preds(rows: list[dict], path: Path) -> None:
    cols = [c for c in ("id", "a", "a_hat", "spread", "sigma", "log_scale") if c in rows[0]]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if "_probs" in rows[0]:
        np.savez_compressed(path.with_suffix(".npz"), ids=np.array([r["id"] for r in rows]),
                            probs=np.stack([r["_probs"] for r in rows]).astype(np.float16))


IDENTITY_KEYS = ("head", "seed", "epochs", "patience", "batch", "lr", "wd", "limit")


def wandb_start(args, cfg: D2Config, split_sha: str):
    """Open (or reattach to) this fit's W&B run; ``None`` when W&B is off or unavailable."""
    if not args.wandb_project or os.environ.get("WANDB_MODE", "").lower() == "disabled":
        return None
    try:
        import wandb
    except ImportError:
        print("W&B: wandb not installed; not logging", flush=True)
        return None
    ident = {k: getattr(args, k) for k in IDENTITY_KEYS} | {"split_sha256": split_sha}
    digest = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:8]
    name = f"D2_{args.head}_s{args.seed}"
    if not os.environ.get("WANDB_API_KEY") and not os.environ.get("WANDB_MODE"):
        os.environ["WANDB_MODE"] = "offline"  # never block on an interactive login
    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                     id=f"{name}-{digest}", name=name, resume="allow", job_type="train",
                     tags=["D2", "openbhb", f"head:{args.head}", f"seed:{args.seed}"],
                     config={**ident, "model": asdict(cfg), "finding": "F0048"},
                     dir=str(Path(args.out)), reinit=True)
    run.define_metric("epoch")
    run.define_metric("*", step_metric="epoch")
    run.define_metric("tune/mae", summary="min")
    return run


def run(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = D2Config(head=args.head)

    split_sha = hashlib.sha256(Path(args.split).read_bytes()).hexdigest()
    fit = PackedGM(args.pack, args.split, "fit", train=True, limit=args.limit)
    tune = PackedGM(args.pack, args.split, "tune", limit=args.limit)
    model = SFCN(cfg).to(device)
    if torch.cuda.device_count() > 1 and not args.single_gpu:
        model = torch.nn.DataParallel(model)
    core = model.module if isinstance(model, torch.nn.DataParallel) else model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    dl_fit = loader(fit, args.batch, True, args.workers)
    dl_tune = loader(tune, args.batch, False, args.workers)
    steps = args.epochs * len(dl_fit)
    warm = min(250, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best, best_epoch, bad, history = float("inf"), -1, 0, []
    start_epoch, minutes_before = 0, 0.0
    last = out_dir / "last.pt"
    if (out_dir / "summary.json").is_file():
        done = json.loads((out_dir / "summary.json").read_text())
        if done.get("status") == "done":
            print(f"{out_dir} already finished", flush=True)
            return done
    if args.resume and last.is_file():
        ck = torch.load(last, map_location=device, weights_only=False)
        core.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        best, best_epoch, bad, history = ck["best"], ck["best_epoch"], ck["bad"], ck["history"]
        start_epoch, minutes_before = ck["epoch"] + 1, ck["minutes"]
        torch.set_rng_state(ck["rng_torch"])
        np.random.set_state(ck["rng_numpy"])
        print(f"resumed {out_dir} at epoch {start_epoch} (best {best:.3f} @ {best_epoch})", flush=True)
    wb = wandb_start(args, cfg, split_sha)
    if wb is not None:
        wb.summary["resumed_at_epoch"] = start_epoch
    t_start = time.time()
    stopped_early = bad >= args.patience
    paused = False
    for epoch in range(start_epoch, args.epochs):
        if stopped_early:
            break
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        part_sums: dict[str, float] = {}
        for x, a, _ in dl_fit:
            x, a = x.to(device, non_blocking=True), a.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
            loss, parts = d2_loss(cfg, out, a)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(a)
            n += len(a)
            for k, v in parts.items():
                part_sums[k] = part_sums.get(k, 0.0) + v * len(a)
        rows = predict(model, dl_tune, device, amp)
        mae = float(np.mean([abs(r["a"] - r["a_hat"]) for r in rows]))
        rec = {"epoch": epoch, "train_loss": tot / max(n, 1), "tune_mae": mae, "epoch_sec": time.time() - t0,
               "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if amp else 0.0}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        lr_now = opt.param_groups[0]["lr"]
        if mae < best:
            best, best_epoch, bad = mae, epoch, 0
            torch.save(core.state_dict(), out_dir / "best.pt")
        else:
            bad += 1
        stopped_early = bad >= args.patience
        torch.save({"model": core.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "bad": bad, "history": history, "minutes": minutes_before + (time.time() - t_start) / 60,
                    "rng_torch": torch.get_rng_state(), "rng_numpy": np.random.get_state()}, last)
        if wb is not None:
            log = {"epoch": epoch, "train/loss": rec["train_loss"], "tune/mae": mae, "tune/best_mae": best,
                   "tune/bias": float(np.mean([r["a_hat"] - r["a"] for r in rows])),
                   "lr": lr_now, "sys/epoch_sec": rec["epoch_sec"], "sys/max_mem_gb": rec["max_mem_gb"],
                   "early_stop/bad_epochs": bad}
            log.update({f"train/{k}": v / max(n, 1) for k, v in part_sums.items()})
            for k in ("spread", "sigma", "log_scale"):
                if k in rows[0]:
                    log[f"tune/mean_{k}"] = float(np.mean([r[k] for r in rows]))
            wb.log(log)
        if stopped_early:
            break
        if (epoch + 1 < args.epochs and args.max_minutes
                and (time.time() - t_start) / 60 + rec["epoch_sec"] / 60 > args.max_minutes):
            paused = True
            print("time limit reached; run paused (resume with --resume)", flush=True)
            break

    shutdown(dl_fit, dl_tune)
    minutes = minutes_before + (time.time() - t_start) / 60
    if paused:
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
        if wb is not None:
            wb.summary.update({"status": "paused", "epochs_run": len(history), "minutes": minutes})
            wb.finish(exit_code=0)
        return {"status": "paused", "epochs_run": len(history), "best_tune_mae": best, "minutes": minutes}

    core.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    for role in PRED_ROLES:
        ds = PackedGM(args.pack, args.split, role, limit=args.limit)
        write_preds(predict(model, loader(ds, args.batch, False, args.workers, persistent=False), device, amp),
                    out_dir / f"predictions_{role}.csv")
    summary = {"status": "done", "config": asdict(cfg), "args": vars(args), "best_tune_mae": best,
               "best_epoch": best_epoch, "epochs_run": len(history),
               "minutes": minutes_before + (time.time() - t_start) / 60}
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    last.unlink(missing_ok=True)
    if wb is not None:  # tune-only summary; test/cal predictions stay off the dashboard
        wb.summary.update({"status": "done", "best_tune_mae": best, "best_epoch": best_epoch,
                           "epochs_run": len(history), "minutes": summary["minutes"]})
        wb.finish(exit_code=0)
    return summary


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--head", choices=HEADS, default="dldl")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="rows per role (smoke tests)")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--single-gpu", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from last.pt if present")
    p.add_argument("--wandb-project", default=None, help="log fit/tune curves to this W&B project")
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--wandb-group", default="D2_openbhb")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    main()
