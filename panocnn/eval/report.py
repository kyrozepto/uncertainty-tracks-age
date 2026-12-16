"""Reporting, with the chapter's reporting rules enforced by the types.

ch03:1553-1569 restricts significance verdicts to **exactly two** comparisons --
distributional against scalar, and adaptive against fixed width. Every other
cell is descriptive: point estimates and bootstrap intervals, no verdict, and
no use of the word "better". The multiplicity across a dozen non-independent
ablation cells cannot be corrected cleanly, so the chapter does not try.

Here that rule is structural rather than remembered:

* :func:`compare` is the only constructor of a :class:`Comparison`, and it sets
  the mode from a module-level whitelist. Reading ``.verdict`` on a descriptive
  comparison raises instead of returning something quotable.
* No template in this module contains a comparative adjective. All comparative
  prose is generated from :class:`Verdict`, and :func:`check_vocabulary` scans
  every artifact before it is written.

The vocabulary rule binds the abstract and the conclusion chapter too, so the
linter is exposed on the command line as ``panocnn report --lint <file>``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from ..config import EvalConfig
from .stats import ConfidenceInterval, paired_bootstrap, wilcoxon_signed_rank

__all__ = [
    "SIGNIFICANCE_WHITELIST",
    "BANNED_TERMS",
    "Verdict",
    "MDEReading",
    "Comparison",
    "DescriptiveOnlyError",
    "VocabularyViolation",
    "compare",
    "check_vocabulary",
    "render_comparison",
]

# The two pre-registered comparisons, and nothing else (ch03:1553-1559).
# Pinned by a test that asserts the size, so widening it is a deliberate act.
SIGNIFICANCE_WHITELIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("M2_dldl_fixed", "M1_scalar"),        # does an ordered distributional target help?
        ("M3_dldl_adaptive", "M2_dldl_fixed"),  # does releasing the fixed width add anything?
    }
)

# Comparative vocabulary reserved for the whitelisted comparisons that pass both
# conditions. Indonesian terms included because the thesis is written in it.
BANNED_TERMS: tuple[str, ...] = (
    "better",
    "superior",
    "outperform",
    "outperforms",
    "outperformed",
    "beats",
    "wins",
    "lebih baik",
    "unggul",
    "mengungguli",
    "keunggulan",
)

_BANNED_PATTERN = re.compile(
    r"\b(" + "|".join(term.replace(" ", r"\s+") for term in BANNED_TERMS) + r")\b",
    re.IGNORECASE,
)


class DescriptiveOnlyError(RuntimeError):
    """Raised when a significance verdict is requested for a descriptive cell."""


class VocabularyViolation(RuntimeError):
    """Raised when an artifact uses comparative language it has not earned."""


class Verdict(StrEnum):
    """The only two conclusions a whitelisted comparison may carry."""

    MEANINGFUL_IMPROVEMENT = "meaningful improvement"
    NOT_MEANINGFULLY_DIFFERENT = "not meaningfully different"


class MDEReading(StrEnum):
    """How a descriptive cell reads against the minimum detectable effect."""

    BELOW_THRESHOLD = "does not shift performance"
    LOWER = "shifts downward"
    HIGHER = "shifts upward"


@dataclass(frozen=True, slots=True)
class Comparison:
    """One model measured against another on the same samples."""

    test_id: str
    baseline_id: str
    mode: Literal["inferential", "descriptive"]
    n: int
    delta_mae: float
    ci: ConfidenceInterval | None = None
    wilcoxon_p: float | None = None
    mde_years: float = 0.14
    _verdict: Verdict | None = None

    @property
    def verdict(self) -> Verdict:
        """The significance conclusion. Raises for a descriptive comparison."""
        if self.mode == "descriptive":
            raise DescriptiveOnlyError(
                f"{self.test_id} vs {self.baseline_id} is not one of the two pre-registered "
                "comparisons (ch03:1553-1569). Report the point estimate and its bootstrap "
                "interval; there is no significance verdict for this cell."
            )
        assert self._verdict is not None
        return self._verdict

    @property
    def reading(self) -> MDEReading:
        """Directional reading against the pre-registered detectability threshold."""
        if abs(self.delta_mae) < self.mde_years:
            return MDEReading.BELOW_THRESHOLD
        return MDEReading.LOWER if self.delta_mae < 0 else MDEReading.HIGHER

    @property
    def tests_agree(self) -> bool | None:
        """ch03:1546 -- a conclusion is strong only when both tests agree."""
        if self.mode == "descriptive" or self.ci is None or self.wilcoxon_p is None:
            return None
        return self.ci.excludes_zero == (self.wilcoxon_p < 0.05)

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "test": self.test_id,
            "baseline": self.baseline_id,
            "mode": self.mode,
            "n": self.n,
            "delta_mae": self.delta_mae,
            "reading": str(self.reading),
        }
        if self.ci is not None:
            row["ci_low"] = self.ci.low
            row["ci_high"] = self.ci.high
        if self.mode == "inferential":
            row["verdict"] = str(self.verdict)
            row["wilcoxon_p"] = self.wilcoxon_p
            row["tests_agree"] = self.tests_agree
        return row


def compare(
    test_id: str,
    baseline_id: str,
    test_errors: list[float],
    baseline_errors: list[float],
    cfg: EvalConfig | None = None,
) -> Comparison:
    """The only way to construct a :class:`Comparison`.

    Whether the result may carry a verdict is decided here, from the whitelist,
    rather than by whoever writes the report.
    """
    cfg = cfg or EvalConfig()
    inferential = (test_id, baseline_id) in SIGNIFICANCE_WHITELIST

    delta = _mean(test_errors) - _mean(baseline_errors)

    if not inferential:
        # No interval on the difference: reporting one invites reading a verdict
        # off a cell that is not entitled to one.
        return Comparison(
            test_id=test_id,
            baseline_id=baseline_id,
            mode="descriptive",
            n=len(test_errors),
            delta_mae=delta,
            mde_years=cfg.mde_years,
        )

    ci = paired_bootstrap(
        test_errors,
        baseline_errors,
        n_resamples=cfg.bootstrap_n,
        level=cfg.ci_level,
        seed=cfg.bootstrap_seed,
    )
    _, p_value = wilcoxon_signed_rank(test_errors, baseline_errors)

    # ch03:1550-1569 -- both conditions, simultaneously.
    meaningful = delta < 0 and ci.excludes_zero
    verdict = Verdict.MEANINGFUL_IMPROVEMENT if meaningful else Verdict.NOT_MEANINGFULLY_DIFFERENT

    return Comparison(
        test_id=test_id,
        baseline_id=baseline_id,
        mode="inferential",
        n=len(test_errors),
        delta_mae=delta,
        ci=ci,
        wilcoxon_p=p_value,
        mde_years=cfg.mde_years,
        _verdict=verdict,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


# --------------------------------------------------------------------------
# Rendering -- generated from enums, never from free text
# --------------------------------------------------------------------------


def render_comparison(comparison: Comparison) -> str:
    """One sentence describing a comparison, in language it has earned."""
    delta = f"{comparison.delta_mae:+.4f} y"

    if comparison.mode == "descriptive":
        return (
            f"{comparison.test_id} vs {comparison.baseline_id}: "
            f"dMAE {delta}; {comparison.reading} "
            f"(threshold {comparison.mde_years:g} y, descriptive only)."
        )

    assert comparison.ci is not None
    agreement = "bootstrap and Wilcoxon agree" if comparison.tests_agree else (
        "bootstrap and Wilcoxon disagree"
    )
    return (
        f"{comparison.test_id} vs {comparison.baseline_id}: "
        f"dMAE {delta}, 95% CI [{comparison.ci.low:+.4f}, {comparison.ci.high:+.4f}], "
        f"Wilcoxon p={comparison.wilcoxon_p:.4g}; {comparison.verdict} ({agreement})."
    )


def saturation_note(fraction: float, tolerance: float = 0.1) -> str:
    """A caveat generated from the number, printed above the correlations.

    ch03:1138-1174 predicts sigma will pile against its upper bound. When it
    does, sigma is nearly constant and every correlation over it loses meaning,
    so the caveat has to arrive before the reader reaches those rows.
    """
    if math.isnan(fraction):
        return "Predicted width unavailable for this model; width diagnostics do not apply."
    if fraction >= 0.5:
        return (
            f"{fraction:.1%} of predicted widths sit within {tolerance:g} of the upper bound. "
            "Width is close to constant, so the correlations below cannot be read as evidence "
            "that the model distinguishes ambiguous cases."
        )
    if fraction >= 0.1:
        return (
            f"{fraction:.1%} of predicted widths sit at the upper bound; the correlations below "
            "are attenuated by that ceiling."
        )
    return f"{fraction:.1%} of predicted widths sit at the upper bound; width varies freely."


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------


def check_vocabulary(text: str, *, source: str = "<text>") -> None:
    """Raise if comparative language appears. Runs before an artifact is written."""
    violations = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _BANNED_PATTERN.search(line)
        if match:
            violations.append(f"{source}:{number}: {match.group(0)!r} in {line.strip()!r}")

    if violations:
        raise VocabularyViolation(
            "comparative language is reserved for the two pre-registered comparisons that "
            "meet both conditions (ch03:1569):\n  " + "\n  ".join(violations)
        )


def lint_file(path: str | Path) -> list[str]:
    """Report banned terms in a file without raising. Used by ``report --lint``."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    findings = []
    for number, line in enumerate(text.splitlines(), start=1):
        for match in _BANNED_PATTERN.finditer(line):
            findings.append(f"{path}:{number}: {match.group(0)!r} -- {line.strip()[:100]}")
    return findings


def write_checked(path: str | Path, text: str) -> Path:
    """Write an artifact only if its vocabulary passes."""
    path = Path(path)
    check_vocabulary(text, source=str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
