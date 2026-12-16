"""Tooth tiles for N1 (F0040): where they are cut, and what each arm's pixels are.

Windows come from tooth boxes found by a detector trained on public data, so no age enters
their placement. A window is the square around a box, sized from the box's long side, which
keeps a tooth at one scale in images whose source size runs from 1.2 to 8.5 megapixels.

The two arms share windows and availability, and differ only in their pixels:

* ``native``: the source image after the cache builder's CLAHE, cut at the window.
* ``reduced``: the cached 384 x 768 image, sampled over the same window and enlarged to the
  same tile size, so it holds the detail the whole-image input already has and no more.

The arrays are memory-mapped ``.npy`` files, because one file for each of 5202 images and
two arms is 10,404 outputs, and Kaggle sessions handle one large file more reliably.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..utils import sha256_file, sha256_obj, write_json

__all__ = [
    "MIRROR",
    "NUM_POSITIONS",
    "POSITIONS",
    "WINDOW_MARGIN",
    "PatchError",
    "bake_patches",
    "native_tile",
    "read_patch_index",
    "read_tooth_boxes",
    "reduced_tile",
    "tooth_window",
    "window_coverage",
]

# Kvaal's six tooth types, the standard adult set for pulp size on panoramic radiographs, and
# the third molars. Chosen from the literature, before any tile was read.
POSITIONS: tuple[int, ...] = (11, 12, 15, 18, 21, 22, 25, 28, 32, 33, 34, 38, 42, 43, 44, 48)
NUM_POSITIONS = len(POSITIONS)

_OTHER_SIDE = {1: 2, 2: 1, 3: 4, 4: 3}
# Where each position's tile comes from after a horizontal flip.
MIRROR: tuple[int, ...] = tuple(
    POSITIONS.index(10 * _OTHER_SIDE[p // 10] + p % 10) for p in POSITIONS
)

# Added to each side of a box's long edge, so the apex and the crown stay inside the window.
WINDOW_MARGIN = 0.10
# A window with less of itself inside the image than this is treated as unavailable.
MIN_COVERAGE = 0.5


class PatchError(RuntimeError):
    """Raised when tiles cannot be built exactly as specified."""


def tooth_window(box: Sequence[float]) -> tuple[int, int, int]:
    """``(x0, y0, side)`` in source pixels: the integer square centred on ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise PatchError(f"empty tooth box {box}")
    side = max(1, round(max(x2 - x1, y2 - y1) * (1.0 + 2.0 * WINDOW_MARGIN)))
    return round((x1 + x2 - side) / 2.0), round((y1 + y2 - side) / 2.0), side


def window_coverage(window: tuple[int, int, int], shape: tuple[int, int]) -> float:
    """Share of the window that lies inside an image of ``shape = (height, width)``."""
    x0, y0, side = window
    height, width = shape
    across = max(0, min(x0 + side, width) - max(x0, 0))
    down = max(0, min(y0 + side, height) - max(y0, 0))
    return across * down / float(side * side)


def native_tile(enhanced: Any, window: tuple[int, int, int], tile: int) -> Any:
    """Cut the window from the CLAHE source image, padding outside it with black."""
    import cv2
    import numpy as np

    x0, y0, side = window
    height, width = enhanced.shape
    canvas = np.zeros((side, side), dtype=np.uint8)
    left, top, right, bottom = max(x0, 0), max(y0, 0), min(x0 + side, width), min(y0 + side, height)
    if right > left and bottom > top:
        canvas[top - y0 : bottom - y0, left - x0 : right - x0] = enhanced[top:bottom, left:right]
    if side == tile:
        return canvas
    return cv2.resize(canvas, (tile, tile),
                      interpolation=cv2.INTER_AREA if side > tile else cv2.INTER_CUBIC)


def reduced_tile(
    whole: Any, window: tuple[int, int, int], source_shape: tuple[int, int], tile: int
) -> Any:
    """Sample the same window from the cached image, to the same tile size.

    The map goes from tile pixel centres to cached-image pixel centres through continuous
    source coordinates, so the two arms stay aligned below one pixel even where the cached
    image changed the aspect ratio.
    """
    import cv2
    import numpy as np

    x0, y0, side = window
    source_height, source_width = source_shape
    scale_x, scale_y = whole.shape[1] / source_width, whole.shape[0] / source_height
    step = side / tile
    matrix = np.array(
        [[step * scale_x, 0.0, (x0 + 0.5 * step) * scale_x - 0.5],
         [0.0, step * scale_y, (y0 + 0.5 * step) * scale_y - 0.5]], dtype=np.float64,
    )
    return cv2.warpAffine(whole, matrix, (tile, tile),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def read_tooth_boxes(path: str | Path) -> dict[str, dict[int, tuple[float, float, float, float]]]:
    """``{id: {fdi: box}}`` from the frozen box table, plain or gzipped."""
    import gzip

    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    boxes: dict[str, dict[int, tuple[float, float, float, float]]] = {}
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            fdi = int(row["fdi"])
            if fdi not in POSITIONS:
                raise PatchError(f"{row['id']}: {fdi} is not a registered position")
            teeth = boxes.setdefault(row["id"], {})
            if fdi in teeth:
                raise PatchError(f"{row['id']}: position {fdi} appears twice")
            teeth[fdi] = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
    return boxes


def read_patch_index(path: str | Path) -> dict[str, tuple[int, tuple[bool, ...]]]:
    """``{id: (row in the arrays, availability per position)}``."""
    with open(path, encoding="utf-8", newline="") as handle:
        return {
            row["id"]: (int(row["row"]), tuple(c == "1" for c in row["mask"]))
            for row in csv.DictReader(handle)
        }


def bake_patches(
    records: Sequence[Any],
    boxes: Mapping[str, Mapping[int, Sequence[float]]],
    *,
    cache_dir: str | Path,
    output: str | Path,
    clip_limit: float,
    tile_grid: tuple[int, int],
    tile: int = 256,
    provenance: Mapping[str, Any] | None = None,
    on_image: Callable[..., None] | None = None,
    progress_every: int = 500,
) -> dict[str, Any]:
    """Write ``native.npy``, ``reduced.npy``, ``index.csv`` and ``patch_manifest.json``.

    An unreadable source or cached image is an error, as it is for the cache builder.
    ``on_image(record, native, reduced, mask, source_shape, windows)`` lets an audit look at
    every image without a second pass.
    """
    import cv2
    import numpy as np
    from numpy.lib.format import open_memmap

    cache_dir, output = Path(cache_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    shape = (len(records), NUM_POSITIONS, tile, tile)
    native = open_memmap(output / "native.npy", mode="w+", dtype=np.uint8, shape=shape)
    reduced = open_memmap(output / "reduced.npy", mode="w+", dtype=np.uint8, shape=shape)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid))

    with open(output / "index.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("id", "row", "mask"))
        rejected = 0
        for row, record in enumerate(records):
            source = cv2.imread(str(record.source_path), cv2.IMREAD_GRAYSCALE)
            if source is None:
                raise PatchError(f"could not read source image: {record.source_path}")
            whole = cv2.imread(str(cache_dir / record.filename), cv2.IMREAD_GRAYSCALE)
            if whole is None:
                raise PatchError(f"could not read cached image: {record.filename}")
            enhanced = clahe.apply(source)

            mask, windows = [False] * NUM_POSITIONS, [None] * NUM_POSITIONS
            for slot, position in enumerate(POSITIONS):
                box = boxes.get(record.new_id, {}).get(position)
                if box is None:
                    continue
                window = tooth_window(box)
                if window_coverage(window, source.shape) < MIN_COVERAGE:
                    rejected += 1
                    continue
                native[row, slot] = native_tile(enhanced, window, tile)
                reduced[row, slot] = reduced_tile(whole, window, source.shape, tile)
                mask[slot], windows[slot] = True, window

            writer.writerow((record.new_id, row, "".join("1" if m else "0" for m in mask)))
            if on_image is not None:
                on_image(record, native[row], reduced[row], mask, source.shape, windows)
            if progress_every and (row + 1) % progress_every == 0:
                print(f"  {row + 1}/{len(records)} images", flush=True)

    native.flush()
    reduced.flush()
    manifest = {
        "n_images": len(records),
        "positions": list(POSITIONS),
        "tile": tile,
        "window_margin": WINDOW_MARGIN,
        "min_coverage": MIN_COVERAGE,
        "windows_rejected": rejected,
        "clahe": {"clip_limit": clip_limit, "tile_grid": list(tile_grid)},
        "listing_sha256": sha256_obj([record.filename for record in records]),
        "sha256": {name: sha256_file(output / name)
                   for name in ("index.csv", "native.npy", "reduced.npy")},
        **dict(provenance or {}),
    }
    write_json(output / "patch_manifest.json", manifest)
    return manifest
