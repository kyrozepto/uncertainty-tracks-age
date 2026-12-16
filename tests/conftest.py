"""Shared fixtures: a tiny synthetic radiograph set that mimics the real one.

Small enough to build in a fraction of a second, structured exactly like the
Kaggle source tree (year directories, ``{year}_{patient}_{sex}_{age}.jpg``), so
the cache builder and the split logic can be exercised end to end without the
real dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# Deliberately uneven, like the real population: right-skewed ages and roughly
# twice as many F as M, so stratified splitting has something to preserve.
SYNTHETIC_AGES = [
    6.5, 8.2, 9.8, 11.4, 12.7, 14.1, 15.6, 16.9, 18.3, 19.7,
    20.4, 21.8, 22.5, 23.9, 24.6, 25.2, 26.8, 27.3, 28.7, 29.1,
    30.5, 31.9, 33.2, 34.8, 36.1, 38.4, 39.7, 41.3, 43.6, 45.2,
    47.8, 49.1, 51.5, 53.9, 56.2, 58.7, 61.4, 65.8, 71.2, 78.6,
]


def _synthetic_image(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """A low-contrast image with local structure, so CLAHE has work to do."""
    base = rng.integers(90, 150, size=(height, width), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width]
    ridge = (18 * np.sin(xx / 9.0) * np.cos(yy / 7.0)).astype(np.int16)
    image = np.clip(base.astype(np.int16) + ridge, 0, 255).astype(np.uint8)
    return np.repeat(image[:, :, None], 3, axis=2)


@pytest.fixture(scope="session")
def synthetic_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 40-image source tree across three year directories."""
    import cv2

    root = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(20260808)

    years = ["2023", "2024", "2025"]
    for index, age in enumerate(SYNTHETIC_AGES):
        year = years[index % len(years)]
        directory = root / year
        directory.mkdir(parents=True, exist_ok=True)

        sex_code = "P" if index % 3 else "L"  # ~2:1 F:M, as in the real set
        # Patient ids are arbitrary in the real data, and must not coincide with
        # the sequential ids the builder assigns -- otherwise anonymisation looks
        # like it worked when it did not.
        patient = 1400 + index * 37
        name = f"{year}_{patient:05d}_{sex_code}_{age:.2f}.jpg"
        # Varying source sizes, so "CLAHE before resize" is observable.
        height, width = (220, 440) if index % 2 else (260, 520)
        cv2.imwrite(str(directory / name), _synthetic_image(rng, height, width))

    return root


@pytest.fixture(scope="session")
def synthetic_source_dirs(synthetic_source: Path) -> list[Path]:
    return sorted(p for p in synthetic_source.iterdir() if p.is_dir())
