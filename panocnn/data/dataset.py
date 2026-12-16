"""Dataset and online transforms.

The offline cache has already done grayscale conversion, CLAHE, and resizing, so
the online stage is deliberately thin (ch03:330, ch03:483-514):

* train -- horizontal flip p=0.5, coarse dropout p=0.5 with 1-3 black holes
* val / test -- resize if needed, normalise, to tensor; nothing stochastic

Photometric jitter is absent by design, not by omission: CLAHE already
normalised contrast offline, so jittering it here would undo the preprocessing.
The config pins those limits at zero and refuses to load otherwise.

``resize_if_needed`` skips resampling when the cached image is already at the
target size. That is what lets ablation A4 read three pre-built resolutions
through one code path without a second resampling pass silently degrading the
smaller arms.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..config import AugmentConfig, DataConfig

__all__ = [
    "DatasetError",
    "Sample",
    "AgeDataset",
    "PatchAgeDataset",
    "build_dataset",
    "build_transform",
    "resize_if_needed",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DatasetError(RuntimeError):
    """Raised when an image or label cannot be loaded as specified."""


@dataclass(frozen=True, slots=True)
class Sample:
    """One training example. ``age`` is in years; nothing is normalised here."""

    image: Any  # torch.Tensor (3, H, W)
    age: float
    sex: int
    id: str


def resize_if_needed(image, height: int, width: int):
    """Resize with INTER_AREA only when the image is not already at target size.

    Returns the input array unchanged on a match, so a matching cache costs no
    resampling and introduces no interpolation error.
    """
    import cv2

    if image.shape[0] == height and image.shape[1] == width:
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def build_transform(data: DataConfig, augment: AugmentConfig, *, train: bool):
    """Albumentations pipeline for one subset.

    ``train=False`` always yields a deterministic pipeline. ``train=True`` with
    ``augment.enabled=False`` yields the same deterministic pipeline, which is
    what ablation A5's "off" arm needs.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    steps: list[Any] = []

    if train and augment.enabled:
        steps.append(A.HorizontalFlip(p=augment.hflip_p))
        steps.append(_coarse_dropout(A, data, augment))

    steps.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0))
    steps.append(ToTensorV2())
    return A.Compose(steps)


def _coarse_dropout(A, data: DataConfig, augment: AugmentConfig):
    """CoarseDropout across albumentations 1.x and 2.x argument spellings."""
    max_h = max(1, int(round(augment.hole_height_frac * data.image_height)))
    max_w = max(1, int(round(augment.hole_width_frac * data.image_width)))

    try:  # albumentations >= 2.0
        return A.CoarseDropout(
            num_holes_range=(augment.min_holes, augment.max_holes),
            hole_height_range=(max(1, max_h // 2), max_h),
            hole_width_range=(max(1, max_w // 2), max_w),
            fill=augment.fill_value,
            p=augment.coarse_dropout_p,
        )
    except TypeError:  # albumentations 1.x
        return A.CoarseDropout(
            min_holes=augment.min_holes,
            max_holes=augment.max_holes,
            min_height=max(1, max_h // 2),
            max_height=max_h,
            min_width=max(1, max_w // 2),
            max_width=max_w,
            fill_value=augment.fill_value,
            p=augment.coarse_dropout_p,
        )


class AgeDataset:
    """Cached radiographs for one subset.

    Torch is imported lazily so that ``panocnn doctor`` and the config tests do
    not require it.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        rows: Sequence[Any],
        data: DataConfig,
        augment: AugmentConfig,
        *,
        train: bool,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.rows = list(rows)
        self.data = data
        self.train = train
        self.transform = build_transform(data, augment, train=train)

        if not self.cache_dir.is_dir():
            raise DatasetError(f"image cache directory not found: {self.cache_dir}")
        if not self.rows:
            raise DatasetError("dataset was constructed with no rows")

    def __len__(self) -> int:
        return len(self.rows)

    def _path(self, row) -> Path:
        return self.cache_dir / f"{row.id}_{row.sex}_{row.age:.2f}.jpg"

    def _read(self, row):
        """The cached radiograph as RGB at the configured size."""
        import cv2

        path = self._path(row)

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            # Same rule as the offline builder: a missing or unreadable image is
            # an error. Substituting a blank tensor would corrupt the metrics
            # while leaving n unchanged, which is worse than stopping.
            raise DatasetError(f"could not read cached image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return resize_if_needed(image, self.data.image_height, self.data.image_width)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        tensor = self.transform(image=self._read(row))["image"]

        return {
            "image": tensor,
            "age": float(row.age),
            "sex": int(row.sex == "M"),
            "id": row.id,
        }


class PatchAgeDataset(AgeDataset):
    """The radiograph plus its sixteen tooth tiles (N1, F0040).

    A horizontal flip turns the patient's right side into the left, so the image, each
    tile and the position order have to flip together. The flip is drawn here and not
    in the albumentations pipeline, because one decision must drive all three.
    """

    def __init__(self, cache_dir, patch_root, rows, data, augment, *, train, detail, tile) -> None:
        super().__init__(cache_dir, rows, data, replace(augment, hflip_p=0.0), train=train)
        from .patches import read_patch_index

        self.hflip_p = augment.hflip_p if train and augment.enabled else 0.0
        self.tiles_path = Path(patch_root) / f"{detail}.npy"
        self.tile = tile
        self.index = read_patch_index(Path(patch_root) / "index.csv")
        missing = [row.id for row in self.rows if row.id not in self.index]
        if missing:
            raise DatasetError(f"{len(missing)} images have no tile row, e.g. {missing[:3]}")
        if not self.tiles_path.is_file():
            raise DatasetError(f"tile array not found: {self.tiles_path}")
        self._tiles = None  # opened in the worker that reads it

    def __getitem__(self, index: int) -> dict[str, Any]:
        import numpy as np
        import torch

        from .patches import MIRROR, NUM_POSITIONS

        if self._tiles is None:
            self._tiles = np.load(self.tiles_path, mmap_mode="r")
            if self._tiles.shape[1:] != (NUM_POSITIONS, self.tile, self.tile):
                raise DatasetError(f"{self.tiles_path}: unexpected shape {self._tiles.shape}")

        row = self.rows[index]
        position, available = self.index[row.id]
        image = self._read(row)
        tiles = np.array(self._tiles[position])
        mask = np.array(available, dtype=bool)
        if self.hflip_p and random.random() < self.hflip_p:
            image = image[:, ::-1].copy()
            tiles = tiles[list(MIRROR)][:, :, ::-1].copy()
            mask = mask[list(MIRROR)]

        return {
            "image": self.transform(image=image)["image"],
            "patches": torch.from_numpy(tiles),
            "patch_mask": torch.from_numpy(mask),
            "age": float(row.age),
            "sex": int(row.sex == "M"),
            "id": row.id,
        }


def build_dataset(cfg, rows: Sequence[Any], *, train: bool) -> AgeDataset:
    """The dataset one experiment cell reads."""
    patches = cfg.model.patches
    if patches.kind == "none":
        return AgeDataset(cfg.paths.cache_dir, rows, cfg.data, cfg.augment, train=train)
    return PatchAgeDataset(
        cfg.paths.cache_dir, cfg.paths.patch_root, rows, cfg.data, cfg.augment,
        train=train, detail=patches.detail, tile=patches.tile,
    )


def build_dataloader(
    dataset: AgeDataset, data: DataConfig, batch_size: int, *, shuffle: bool, batch_sampler=None
):
    """Torch DataLoader with the project's collation defaults.

    ``batch_sampler`` replaces ``batch_size`` and ``shuffle`` when given (O1's
    neighbour sampler); torch refuses the two together, so they are dropped here.
    """
    import torch
    from torch.utils.data import DataLoader

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        collated = {
            "image": torch.stack([b["image"] for b in batch]),
            "age": torch.tensor([b["age"] for b in batch], dtype=torch.float32),
            "sex": torch.tensor([b["sex"] for b in batch], dtype=torch.long),
            "id": [b["id"] for b in batch],
        }
        if "patches" in batch[0]:
            collated["patches"] = torch.stack([b["patches"] for b in batch])
            collated["patch_mask"] = torch.stack([b["patch_mask"] for b in batch])
        return collated

    batching = (
        {"batch_sampler": batch_sampler} if batch_sampler is not None
        else {"batch_size": batch_size, "shuffle": shuffle, "drop_last": False}
    )
    return DataLoader(
        dataset,
        **batching,
        num_workers=data.num_workers,
        pin_memory=data.pin_memory,
        # Workers decode and augment JPEGs; respawning them 80 times per run,
        # twice per epoch, is startup cost paid for nothing. Kept alive between
        # epochs instead, which only makes sense when there are any.
        persistent_workers=data.num_workers > 0,
        collate_fn=collate,
    )
