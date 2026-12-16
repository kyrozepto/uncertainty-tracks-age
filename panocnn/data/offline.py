"""Offline preprocessing: build the image cache once, read it many times.

Per image (ch03:326-328, ch03:356-362, ch03:451-456):

    decode (3 channel) -> grayscale -> CLAHE at the ORIGINAL resolution
    -> replicate to 3 channels -> resize with INTER_AREA -> JPEG quality 95

CLAHE runs before the resize deliberately: it equalises contrast over the
detail actually present in the source, and doing it after downsampling would
amplify resampling artefacts instead.

**All target resolutions are produced in a single pass.** Ablation A4 compares
resolutions, and that comparison is only a resolution comparison if every arm
comes from the same source files, the same id assignment,
and the same split. One pass over one sorted listing, emitting one shared
``metadata.csv``, is what makes that true; ``panocnn.exp.isolation`` then verifies
it from the recorded hashes. Regenerating one resolution on its own later would
break the guarantee, and would be correctly flagged as confounded.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..utils import sha256_file, sha256_obj, write_json
from .metadata import SourceRecord, build_records, collect_sources

__all__ = [
    "CacheError",
    "ClaheParams",
    "TargetSize",
    "CacheSpec",
    "build_cache",
    "load_cache_spec",
    "METADATA_COLUMNS",
]

METADATA_COLUMNS = ("id", "sex", "sex_int", "age")


class CacheError(RuntimeError):
    """Raised when the cache cannot be built exactly as specified."""


@dataclass(frozen=True, slots=True)
class ClaheParams:
    clip_limit: float = 1.5
    tile_grid: tuple[int, int] = (3, 3)


@dataclass(frozen=True, slots=True)
class TargetSize:
    width: int
    height: int

    @property
    def dirname(self) -> str:
        return f"img_{self.height}x{self.width}"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.height}x{self.width}"


@dataclass(frozen=True, slots=True)
class CacheSpec:
    """Everything needed to rebuild a cache byte-for-byte."""

    source_dirs: tuple[Path, ...]
    output_dir: Path
    clahe: ClaheParams = ClaheParams()
    targets: tuple[TargetSize, ...] = (
        TargetSize(768, 384),
        TargetSize(640, 320),
        TargetSize(512, 256),
    )
    jpeg_quality: int = 95
    source_pattern: str = "*.jpg"

    def protocol_fingerprint(self) -> dict[str, object]:
        """Preprocessing identity **excluding** the target sizes.

        Two caches sharing this fingerprint were produced by the same protocol,
        which is precisely the condition ablation A4 needs: the arms may differ
        in output size and in nothing else.
        """
        return {
            "clahe_clip_limit": self.clahe.clip_limit,
            "clahe_tile_grid": list(self.clahe.tile_grid),
            "colorspace": "grayscale->3ch",
            "clahe_before_resize": True,
            "interpolation": "INTER_AREA",
            "jpeg_quality": self.jpeg_quality,
            "source_pattern": self.source_pattern,
            "source_dirs": [d.name for d in self.source_dirs],
        }


def load_cache_spec(path: str | Path) -> CacheSpec:
    """Read a cache build spec from YAML."""
    from ..utils import read_yaml

    data = read_yaml(path)
    root = Path(path).resolve().parent

    def _resolve(value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (root / candidate)

    try:
        source_dirs = tuple(_resolve(str(d)) for d in data["source_dirs"])
        output_dir = _resolve(str(data["output_dir"]))
    except KeyError as exc:
        raise CacheError(f"{path}: missing required key {exc.args[0]!r}") from None

    clahe_raw = data.get("clahe", {})
    clahe = ClaheParams(
        clip_limit=float(clahe_raw.get("clip_limit", 1.5)),
        tile_grid=tuple(int(v) for v in clahe_raw.get("tile_grid", (3, 3))),  # type: ignore[arg-type]
    )

    kwargs: dict[str, object] = {
        "source_dirs": source_dirs,
        "output_dir": output_dir,
        "clahe": clahe,
        "jpeg_quality": int(data.get("jpeg_quality", 95)),
        "source_pattern": str(data.get("source_pattern", "*.jpg")),
    }
    if targets_raw := data.get("targets"):
        kwargs["targets"] = tuple(
            TargetSize(int(t["width"]), int(t["height"])) for t in targets_raw
        )
    return CacheSpec(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------


def build_cache(spec: CacheSpec, *, progress_every: int = 500) -> dict[str, object]:
    """Build every target resolution and return the cache manifest."""
    import cv2

    files = collect_sources(spec.source_dirs, pattern=spec.source_pattern)
    records = build_records(files)

    out_dirs = {t.dirname: spec.output_dir / t.dirname for t in spec.targets}
    for directory in out_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    clahe = cv2.createCLAHE(
        clipLimit=spec.clahe.clip_limit,
        tileGridSize=tuple(spec.clahe.tile_grid),
    )
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), spec.jpeg_quality]

    for index, record in enumerate(records, start=1):
        image = cv2.imread(str(record.source_path), cv2.IMREAD_COLOR)
        if image is None:
            # ch03:348 -- an unreadable image is a hard error. Skipping would
            # change n silently, and n underlies every split and every interval.
            raise CacheError(f"could not read source image: {record.source_path}")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        enhanced = clahe.apply(gray)
        three_channel = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        for target in spec.targets:
            resized = cv2.resize(
                three_channel,
                (target.width, target.height),
                interpolation=cv2.INTER_AREA,
            )
            destination = out_dirs[target.dirname] / record.filename
            if not cv2.imwrite(str(destination), resized, encode_params):
                raise CacheError(f"failed to write {destination}")

        if progress_every and index % progress_every == 0:
            print(f"  {index}/{len(records)} images", flush=True)

    metadata_path = spec.output_dir / "metadata.csv"
    _write_metadata(metadata_path, records)

    manifest = _build_manifest(spec, records, metadata_path)
    write_json(spec.output_dir / "cache_manifest.json", manifest)
    return manifest


def _write_metadata(path: Path, records: Sequence[SourceRecord]) -> None:
    """One metadata file, shared by every resolution.

    Written with explicit newline handling so the file -- and therefore its
    SHA-256 -- is identical whether the cache was built on Windows or Linux.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(METADATA_COLUMNS)
        for record in records:
            writer.writerow([record.new_id, record.sex, record.sex_int, f"{record.age:.2f}"])


def _build_manifest(
    spec: CacheSpec,
    records: Sequence[SourceRecord],
    metadata_path: Path,
) -> dict[str, object]:
    listing = [{"source": r.source_name, "id": r.new_id} for r in records]
    ages = [r.age for r in records]

    return {
        "n_images": len(records),
        "resolutions": [t.dirname for t in spec.targets],
        "metadata_file": metadata_path.name,
        # Identical across every resolution built in this pass -- the anchor for
        # A4's factor-isolation check.
        "source_listing_sha256": sha256_obj(listing),
        "protocol_sha256": sha256_obj(spec.protocol_fingerprint()),
        "metadata_sha256": sha256_file(metadata_path),
        "protocol": spec.protocol_fingerprint(),
        "sex_counts": {
            "F": sum(1 for r in records if r.sex == "F"),
            "M": sum(1 for r in records if r.sex == "M"),
        },
        "age_min": min(ages),
        "age_max": max(ages),
    }
