"""Source filenames -> harmonised, anonymised labels.

Pipeline for one source file (ch03:335-343):

1. Parse ``{year}_{patient_id}_{sex}_{age}.jpg``.
2. Harmonise the sex code: P -> F, L -> M, then F = 0, M = 1.
3. Assign a sequential 5-digit id and rename to ``{id}_{sex}_{age}.jpg``,
   which severs the link back to the patient identifier.

The label audit of ch03:178 is not applied here: the source dataset ships the
corrected filenames, so this module reads what it is given.

A file that cannot be parsed is an error, never a silent skip: dropping a record
would change n without leaving a trace, and n is what every split and every
bootstrap interval is computed against.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "LabelError",
    "SourceRecord",
    "SEX_TO_INT",
    "parse_filename",
    "collect_sources",
    "build_records",
]

# Indonesian sex codes in the source filenames.
SEX_CODE_MAP = {"P": "F", "L": "M"}
SEX_TO_INT = {"F": 0, "M": 1}

# {year}_{patient id}_{sex}_{age}, where age carries a decimal point.
_FILENAME_RE = re.compile(
    r"^(?P<year>\d{4})_(?P<patient>\w+)_(?P<sex>[A-Za-z])_(?P<age>\d+(?:\.\d+)?)$"
)


class LabelError(ValueError):
    """Raised for a filename that cannot be parsed or harmonised."""


@dataclass(frozen=True, slots=True)
class SourceRecord:
    """One image, after anonymisation."""

    new_id: str
    sex: str
    sex_int: int
    age: float
    source_path: Path
    source_name: str

    @property
    def filename(self) -> str:
        """Anonymised output name, ``{id}_{sex}_{age}.jpg``."""
        return f"{self.new_id}_{self.sex}_{self.age:.2f}.jpg"


def parse_filename(name: str) -> tuple[str, float]:
    """Return ``(sex, age)`` for a source filename.

    ``name`` may include the extension. Raises :class:`LabelError` on anything
    that does not match the documented pattern.
    """
    stem = Path(name).stem
    match = _FILENAME_RE.match(stem)
    if match is None:
        raise LabelError(
            f"cannot parse label from {name!r}; expected {{year}}_{{patient}}_{{sex}}_{{age}}"
        )

    raw_sex = match.group("sex").upper()
    try:
        sex = SEX_CODE_MAP[raw_sex]
    except KeyError:
        known = "/".join(sorted(SEX_CODE_MAP))
        raise LabelError(f"{name!r}: unknown sex code {raw_sex!r}, expected one of {known}") from None

    age = float(match.group("age"))
    if not 0.0 < age < 120.0:
        raise LabelError(f"{name!r}: age {age} is outside the plausible range (0, 120)")

    return sex, age


def collect_sources(source_dirs: Sequence[str | Path], *, pattern: str = "*.jpg") -> list[Path]:
    """List source images in a deterministic, platform-independent order.

    Directories are visited in the order given, and files are sorted by their
    **original** name within each directory. That ordering is what makes the
    assigned sequential ids reproducible, so it must not depend on filesystem
    iteration order.
    """
    files: list[Path] = []
    for directory in source_dirs:
        directory = Path(directory)
        if not directory.is_dir():
            raise LabelError(f"source directory not found: {directory}")
        files.extend(sorted(directory.glob(pattern), key=lambda p: p.name))
    if not files:
        raise LabelError(f"no files matching {pattern!r} in {[str(d) for d in source_dirs]}")
    return files


def build_records(files: Iterable[Path], *, start_id: int = 1) -> list[SourceRecord]:
    """Parse and anonymise a source listing.

    Ids are assigned in listing order, so the caller controls reproducibility by
    controlling the order (see :func:`collect_sources`).
    """
    records: list[SourceRecord] = []
    seen: dict[str, Path] = {}

    for offset, path in enumerate(files):
        source_name = path.name
        sex, age = parse_filename(source_name)

        if source_name in seen:
            raise LabelError(
                f"duplicate source filename {source_name!r} from {path} and {seen[source_name]}"
            )
        seen[source_name] = path

        records.append(
            SourceRecord(
                new_id=f"{start_id + offset:05d}",
                sex=sex,
                sex_int=SEX_TO_INT[sex],
                age=age,
                source_path=path,
                source_name=source_name,
            )
        )

    return records
