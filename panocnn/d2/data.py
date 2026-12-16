"""Memory-mapped OpenBHB grey-matter volumes produced by ``experiments/brain_mri/00_openbhb_pack.py``."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PackedGM(Dataset):
    """One role of the split manifest (fit / tune / cal / internal_test / external_test).

    Items are ``(volume[1, D, H, W] float32, age float32, participant_id str)``. Training
    augmentation is a random left-right flip and an integer shift of up to ``shift`` voxels
    per axis (zero padded), the SFCN recipe.
    """

    def __init__(self, pack_dir: str | Path, split_csv: str | Path, role: str, *,
                 train: bool = False, shift: int = 4, limit: int | None = None) -> None:
        self.pack = Path(pack_dir)
        manifest = json.loads((self.pack / "manifest.json").read_text())
        self.scale = float(manifest["scale"])
        with open(split_csv, newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if r["role"] == role]
        if not self.rows:
            raise ValueError(f"no rows with role {role!r} in {split_csv}")
        if limit:
            self.rows = self.rows[:limit]
        self.train, self.shift = train, shift
        self._arrays: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _array(self, split: str) -> np.ndarray:
        if split not in self._arrays:  # opened lazily so each DataLoader worker maps its own view
            self._arrays[split] = np.load(self.pack / f"{split}_gm_u8.npy", mmap_mode="r")
        return self._arrays[split]

    def __getitem__(self, i: int):
        r = self.rows[i]
        vol = np.asarray(self._array(r["split"])[int(r["row"])], dtype=np.float32) * self.scale
        if self.train:
            if np.random.rand() < 0.5:
                vol = vol[::-1]  # axis 0 is left-right in MNI space
            if self.shift:
                s = np.random.randint(-self.shift, self.shift + 1, size=3)
                vol = np.roll(vol, tuple(s), axis=(0, 1, 2))
                for ax, k in enumerate(s):  # zero the wrapped-around slab
                    if k:
                        idx = [slice(None)] * 3
                        idx[ax] = slice(0, k) if k > 0 else slice(k, None)
                        vol[tuple(idx)] = 0.0
        vol = np.ascontiguousarray(vol)[None]
        return torch.from_numpy(vol), torch.tensor(float(r["age"]), dtype=torch.float32), r["participant_id"]
