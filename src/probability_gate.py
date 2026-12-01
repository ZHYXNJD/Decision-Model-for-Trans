"""Shared probability validation and uncertainty gating utilities.

Used by both the Predict (Swissmetro / LPMC) and Control (SUMO) branches of the
probability-reliability extension.  Kept dependency-light (numpy only) and
deterministic so that every experiment can reproduce its gate decisions from
saved inputs.

Conventions (see ``probability_reliability_fallback_experiment_spec.md`` §2):

* a probability vector is a mapping ``option_id -> p`` whose values are finite,
  non-negative and sum to one within ``tolerance``;
* the canonical primary uncertainty score is the entropy normalized by
  ``log K`` (so three- and four-option decisions are comparable);
* the single sensitivity score is ``1 - max(p)``;
* the gate keeps the typed action when ``u <= threshold`` and falls back
  otherwise, so ties always retain the typed model.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_TOLERANCE = 1e-3


class ProbabilityError(ValueError):
    """Probability vector is missing, malformed, or not normalized."""


# ---------------------------------------------------------------------------
# Parsing / validation
# ---------------------------------------------------------------------------


def validate_probabilities(
    probabilities: Mapping[str, float] | Sequence[float],
    expected_options: Sequence[str] | None = None,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    name: str = "probabilities",
) -> dict[str, float]:
    """Validate one decision's probability vector and return it in canonical order.

    Parameters
    ----------
    probabilities:
        Mapping of option id to probability, or a sequence of probabilities.
        Sequences require ``expected_options`` to define the correspondence.
    expected_options:
        Canonical option order.  When given, the returned dict follows it and a
        mismatch (missing or extra option id) raises ``ProbabilityError``.  This
        is what protects against the API returning options in a different order.
    tolerance:
        Allowed absolute error on ``sum(p)``.
    """
    if expected_options is not None:
        expected = list(expected_options)
        if len(set(expected)) != len(expected):
            raise ProbabilityError(f"{name}: duplicate option ids in expected_options")
        if len(expected) < 1:
            raise ProbabilityError(f"{name}: expected_options is empty")
    else:
        expected = []

    if isinstance(probabilities, Mapping):
        values = dict(probabilities)
        if expected:
            missing = [o for o in expected if o not in values]
            extra = [o for o in values if o not in expected]
            if missing or extra:
                raise ProbabilityError(
                    f"{name}: option mismatch missing={missing} extra={extra}"
                )
            ordered = {o: values[o] for o in expected}
        else:
            ordered = values
    elif isinstance(probabilities, Sequence) and not isinstance(probabilities, (str, bytes)):
        if not expected:
            # Unnamed vector: entropy / pmax are permutation-invariant, so a
            # synthetic id per position is sufficient.  Anything that needs the
            # option correspondence (gate logs, fallback selection) must pass
            # ``expected_options`` explicitly.
            expected = [f"option_{i}" for i in range(len(probabilities))]
        if len(probabilities) != len(expected):
            raise ProbabilityError(
                f"{name}: got {len(probabilities)} probabilities for "
                f"{len(expected)} expected options"
            )
        ordered = dict(zip(expected, probabilities))
    else:
        raise ProbabilityError(f"{name}: unsupported probability container type")

    if len(ordered) < 1:
        raise ProbabilityError(f"{name}: empty probability vector")

    clean: dict[str, float] = {}
    for option, value in ordered.items():
        try:
            p = float(value)
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            raise ProbabilityError(f"{name}[{option!r}]: not a number ({value!r})") from exc
        if not math.isfinite(p):
            raise ProbabilityError(f"{name}[{option!r}]: non-finite value {p}")
        if p < 0.0:
            raise ProbabilityError(f"{name}[{option!r}]: negative probability {p}")
        if p > 1.0 + tolerance:
            raise ProbabilityError(f"{name}[{option!r}]: probability exceeds 1 ({p})")
        clean[option] = p

    total = math.fsum(clean.values())
    if abs(total - 1.0) > tolerance:
        raise ProbabilityError(
            f"{name}: probabilities sum to {total:.6f} (tolerance {tolerance})"
        )
    return clean


def canonical_options(probabilities: Mapping[str, Any]) -> list[str]:
    """Option ids in a stable order (alphabetical) for logging-only uses."""
    return sorted(probabilities)


# ---------------------------------------------------------------------------
# Uncertainty scores
# ---------------------------------------------------------------------------


def normalized_entropy(
    probabilities: Mapping[str, float] | Sequence[float],
    expected_options: Sequence[str] | None = None,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> float:
    """Entropy divided by ``log K``; 0 for a degenerate choice, 1 for uniform.

    ``K < 2`` decisions have zero entropy by definition (normalized entropy is
    only defined for a real choice).  ``0 * log 0`` is taken as 0.

    Caveat (verified by ``test_normalization_does_not_remove_support_dependence``):
    the ``log K`` normalization makes *uniform* distributions comparable across
    K, but it does not make the same effective distribution comparable when the
    number of listed options differs.  ``(0.5, 0.5)`` scores ``ln2/ln3`` with
    K=3 and ``ln2/ln4`` with K=4.  Consequently thresholds must be calibrated
    within a fixed K (or per junction), and Predict results must report K
    rather than pooling decisions with different K under one threshold.
    """
    values = validate_probabilities(
        probabilities, expected_options, tolerance=tolerance, name="entropy input"
    )
    p = np.fromiter(values.values(), dtype=float, count=len(values))
    k = len(p)
    if k < 2:
        return 0.0
    nz = p[p > 0.0]
    entropy = float(-(nz * np.log(nz)).sum())
    normalized = entropy / math.log(k)
    # Guard against tiny numerical overshoot beyond the theoretical bounds.
    return float(min(1.0, max(0.0, normalized)))


def one_minus_pmax(
    probabilities: Mapping[str, float] | Sequence[float],
    expected_options: Sequence[str] | None = None,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> float:
    """Sensitivity score: 1 - max(p)."""
    values = validate_probabilities(
        probabilities, expected_options, tolerance=tolerance, name="pmax input"
    )
    return float(1.0 - max(values.values()))


# ---------------------------------------------------------------------------
# Thresholds and gating
# ---------------------------------------------------------------------------


def threshold_for_coverage(uncertainties: Iterable[float], coverage: float) -> float:
    """Pre-registered quantile threshold for a target typed-retention rate.

    ``coverage`` is the fraction of decisions that should keep the typed model.
    ``coverage <= 0`` returns ``-inf`` (retain nothing => pure baseline) and
    ``coverage >= 1`` returns ``+inf`` (retain everything => pure typed), which
    keeps the two endpoints exact rather than approximately quantile-based.

    Ties: ``np.quantile(..., method="lower")`` is used so the threshold is one of
    the observed values and never depends on interpolation; realized coverage
    can therefore exceed the target when many decisions share that value.  This
    is intentional: thresholds must be reproducible from the validation log.
    """
    u = np.asarray(list(uncertainties), dtype=float)
    if u.size == 0:
        raise ValueError("threshold_for_coverage: empty uncertainty sample")
    if not np.all(np.isfinite(u)):
        raise ValueError("threshold_for_coverage: non-finite uncertainty value")
    c = float(coverage)
    if c <= 0.0:
        return float("-inf")
    if c >= 1.0:
        return float("inf")
    return float(np.quantile(u, c, method="lower"))


def keeps_typed(uncertainty: float, threshold: float) -> bool:
    """Deterministic gate: ties keep the typed model (``<=``)."""
    return float(uncertainty) <= float(threshold)


def coverage_at(uncertainties: Iterable[float], threshold: float) -> float:
    """Realized typed-retention rate for a frozen threshold."""
    u = np.asarray(list(uncertainties), dtype=float)
    if u.size == 0:
        raise ValueError("coverage_at: empty uncertainty sample")
    return float(np.mean(u <= float(threshold)))


def apply_gate(
    uncertainties: Iterable[float], threshold: float
) -> np.ndarray:
    """Boolean mask, True where the typed model is retained."""
    u = np.asarray(list(uncertainties), dtype=float)
    return u <= float(threshold)


def gate_select(
    typed_action: Any,
    fallback_action: Any,
    uncertainty: float,
    threshold: float,
) -> tuple[Any, str]:
    """Return ``(selected_action, source)`` with ``source`` in {typed, fallback}."""
    if keeps_typed(uncertainty, threshold):
        return typed_action, "typed"
    return fallback_action, "fallback"


def random_fallback_mask(
    n: int, fallback_rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Matched random-fallback control: True = retain typed.

    Independent randomization with a caller-supplied generator so that every
    repetition is reproducible; the caller reports the mean and band over many
    repetitions rather than a single draw.
    """
    if n < 0:
        raise ValueError("random_fallback_mask: n must be non-negative")
    rate = float(fallback_rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"random_fallback_mask: fallback_rate {rate} outside [0, 1]")
    return rng.random(n) >= rate


# ---------------------------------------------------------------------------
# Control-side helpers
# ---------------------------------------------------------------------------


def argmax_within(
    scores: Mapping[str, float], allowed: Iterable[str], *, name: str = "argmax_within"
) -> str:
    """Argmax over a restricted candidate set, in deterministic tie order.

    Required for the control fallback: MaxPressure must be evaluated only over
    the phases the typed API was actually offered (``probabilities.keys()``),
    otherwise a fallback can return the phase that was just excluded by the
    max-green rule.
    """
    candidate = [o for o in allowed]
    if not candidate:
        raise ValueError(f"{name}: empty candidate set")
    missing = [o for o in candidate if o not in scores]
    if missing:
        raise ValueError(f"{name}: no score for candidates {missing}")
    # Sort for a stable tie-break that does not depend on dict insertion order.
    best = None
    best_score = -math.inf
    for option in sorted(candidate):
        score = float(scores[option])
        if not math.isfinite(score):
            raise ValueError(f"{name}: non-finite score for {option!r}")
        if score > best_score:
            best, best_score = option, score
    return best  # type: ignore[return-value]
