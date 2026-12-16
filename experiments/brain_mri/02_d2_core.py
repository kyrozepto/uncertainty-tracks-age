"""Notebook 18c -- D2 OpenBHB core fits for F0048 (GPU T4 x2, multi-session).

Trains the registered D2 grid -- SFCN with the scalar, dldl, adaptive and laplace heads, seeds
42 / 1337 / 2718 -- on the frozen split `configs/research/d2_assets/openbhb_split_seed42.csv`
(fit 2257 / tune 319 / cal 650 / internal_test 362 / external_test 395). Checkpoints are chosen
on tune MAE only. Every run writes predictions for tune, cal, internal_test and external_test;
nothing here reads test outcomes. The analysis is `experiments/brain_mri/03_d2_analysis.py`, which refuses
to run unless F0048 froze its code hash first.

A run that does not fit in the session is paused at an epoch boundary (`last.pt`) and resumed by
the next session, which mounts this kernel's own output.

Inputs: dataset `panocnn-repo`, kernel output `panocnn-openbhb-pack` (+ own output on --continue).

W&B: attach the Kaggle secret `WANDB_API_KEY` (Add-ons -> Secrets) or the kernel stops in Cell 1.
Project `panocnn-thesis`, group `D2_openbhb`, one run per fit (`D2_<head>_s<seed>-<hash8>`); a
paused fit reattaches to the same run next session. Only fit/tune curves are logged.

Push with:
    python experiments/brain_mri/push_openbhb.py --core                 # all 12 runs, one kernel
    python experiments/brain_mri/push_openbhb.py --core --continue      # next session of the same kernel
    python experiments/brain_mri/push_openbhb.py --core --runs dldl,adaptive   # own kernel per head group
"""

# %% Cell 1 -- configuration and W&B secret
import os
import time

SESSION_START = time.time()
SESSION_HOURS = 11.5
RESERVE_MIN = 20          # left for prediction, copying and the continuation note
OWNER = "bahiskaraananda"
HEADS = ("dldl", "adaptive", "laplace", "scalar")  # RUN_HEADS
SEEDS = (42, 1337, 2718)
EPOCHS = 60
PATIENCE = 15
BATCH = 8
LR = 1e-3
WD = 1e-3
SPLIT_SHA256 = "0d1156509c8dc4abdffe3bbbb2e54baf73eb267afbc7a873f7b4b88a127f884a"
PACK_REVISION = "db110bd518a1436d346a45a659e48b490981ee04"
WANDB_PROJECT = "panocnn-thesis"
WANDB_GROUP = "D2_openbhb"

REQUIRE_WANDB = True     # False for the F0090 laplace_e2e arm (set by push_openbhb.py)
USE_WANDB = False
try:
    from kaggle_secrets import UserSecretsClient

    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
    os.environ.setdefault("WANDB__SERVICE_WAIT", "300")
    USE_WANDB = True
except Exception as exc:  # noqa: BLE001 -- fail before any GPU time is spent
    if REQUIRE_WANDB:
        raise RuntimeError("attach the WANDB_API_KEY secret (Add-ons -> Secrets), then click Save & Run All") from exc
print("W&B", "on" if USE_WANDB else "off (no WANDB_API_KEY secret)")

# %% Cell 2 -- inputs and integrity gates
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def find_all(pattern: str) -> list[Path]:
    return sorted(Path("/kaggle/input").glob(pattern))


REPO = find_all("**/panocnn/d2/__init__.py")[0].parents[2]
PACK = find_all("**/openbhb/manifest.json")[0].parent
sys.path.insert(0, str(REPO))
print("repo", REPO, "| pack", PACK)

import torch  # noqa: E402

from panocnn.utils import sha256_file  # noqa: E402

SPLIT = REPO / "configs" / "research" / "d2_assets" / "openbhb_split_seed42.csv"
assert sha256_file(SPLIT) == SPLIT_SHA256, "frozen OpenBHB split drifted"
manifest = json.loads((PACK / "manifest.json").read_text())
assert manifest["revision"] == PACK_REVISION and all(v["packed"] == v["n"] for v in manifest["summary"].values())
assert torch.cuda.is_available(), "D2 core needs a GPU"
if USE_WANDB:
    import wandb  # noqa: E402

    assert wandb.login(key=os.environ["WANDB_API_KEY"], verify=True), "W&B rejected WANDB_API_KEY"
print("GPUs:", torch.cuda.device_count(), torch.cuda.get_device_name(0), "| torch", torch.__version__)

OUT = Path("/kaggle/working/d2_core")
OUT.mkdir(parents=True, exist_ok=True)

# %% Cell 3 -- resume: copy this kernel's previous output (mounted by --continue)
for run in find_all("**/d2_core/D2_*"):
    dst = OUT / run.name
    if run.is_dir() and not dst.exists():
        shutil.copytree(run, dst)
        print("restored", run.name)

# %% Cell 4 -- page the memmaps into the OS cache once
t0 = time.time()
for f in sorted(PACK.glob("*_gm_u8.npy")):
    subprocess.run(["cat", str(f)], stdout=subprocess.DEVNULL, check=True)
print(f"warm read {time.time() - t0:.0f}s")

# %% Cell 5 -- train the grid (seed-major so every head gets seed 42 first)
# Every fit runs in its own Python process. In v1 all fits shared the notebook process; host RAM
# grew run by run (persistent DataLoader workers from earlier fits were never reaped), epoch time
# rose from 35 s to 170 s during the 4th fit and the kernel was OOM-killed after 2.5 h. A child
# process returns all of its memory when it exits. Seeds are set inside train.run, so the fits are
# numerically the same as in-process ones.


def remaining_min() -> float:
    return (SESSION_HOURS * 3600 - (time.time() - SESSION_START)) / 60


def status(run_dir: Path) -> str:
    s = run_dir / "summary.json"
    if s.is_file() and json.loads(s.read_text()).get("status") == "done":
        return "done"
    return "partial" if (run_dir / "last.pt").is_file() else "todo"


runs = [(h, s) for s in SEEDS for h in HEADS]
for head, seed in runs:
    tag = f"D2_{head}_s{seed}"
    if status(OUT / tag) == "done":
        continue
    budget = remaining_min() - RESERVE_MIN
    if budget < 15:
        print(f"{budget:.0f} min left; stopping before {tag}", flush=True)
        break
    print(f"== {tag} ({status(OUT / tag)}), budget {budget:.0f} min", flush=True)
    proc = subprocess.run(
        [sys.executable, "-m", "panocnn.d2.train", "--pack", str(PACK), "--split", str(SPLIT),
         "--head", head, "--seed", str(seed), "--out", str(OUT / tag), "--epochs", str(EPOCHS),
         "--patience", str(PATIENCE), "--batch", str(BATCH), "--lr", str(LR), "--wd", str(WD),
         "--workers", "4", "--resume", "--max-minutes", f"{budget:.1f}"]
        + (["--wandb-project", WANDB_PROJECT, "--wandb-group", WANDB_GROUP] if USE_WANDB else []),
        cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)})
    if proc.returncode != 0:
        print(f"{tag} exited with code {proc.returncode}; stopping (last.pt keeps the progress)", flush=True)
        break
    st = status(OUT / tag)
    if st == "done":
        best = json.loads((OUT / tag / "summary.json").read_text())["best_tune_mae"]
        print(tag, "done best tune MAE", round(best, 3), flush=True)
    else:
        print(tag, "paused", flush=True)
        break

# %% Cell 6 -- run ledger and continuation note
ledger = {}
for head, seed in runs:
    d = OUT / f"D2_{head}_s{seed}"
    st = status(d)
    entry = {"status": st}
    if st == "done":
        s = json.loads((d / "summary.json").read_text())
        entry.update(best_tune_mae=s["best_tune_mae"], best_epoch=s["best_epoch"], epochs_run=s["epochs_run"],
                     minutes=round(s["minutes"], 1))
    elif (d / "history.json").is_file():
        entry["epochs_run"] = len(json.loads((d / "history.json").read_text()))
    ledger[f"D2_{head}_s{seed}"] = entry
(OUT / "RUNS.json").write_text(json.dumps({"heads": HEADS, "seeds": SEEDS, "epochs": EPOCHS,
                                           "patience": PATIENCE, "batch": BATCH, "runs": ledger}, indent=2))
complete = all(v["status"] == "done" for v in ledger.values())
note = "D2 CORE COMPLETE -- download, then run experiments/brain_mri/03_d2_analysis.py" if complete \
    else "python experiments/brain_mri/push_openbhb.py --core --continue  (same --runs as the first push)"
(Path("/kaggle/working") / "D2_CORE_CONTINUE.txt").write_text(
    f"Next action: {note}\n" + "\n".join(f"{k}: {v['status']}" for k, v in ledger.items()) + "\n",
    encoding="utf-8")
print(json.dumps(ledger, indent=2))
print("Next action:", note, f"| session {(time.time() - SESSION_START) / 60:.0f} min")
