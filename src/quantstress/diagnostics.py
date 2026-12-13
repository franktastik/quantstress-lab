"""First-order VaR exception diagnostics for consecutive forecast periods."""

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class ExceptionIndependence:
    n00: int
    n01: int
    n10: int
    n11: int
    likelihood_ratio: float | None
    asymptotic_p_value: float | None
    asymptotic_status: str
    exact_clustering_p_value: float | None


def _binomial_log_likelihood(no: int, yes: int) -> float:
    count = no + yes
    return sum(value * math.log(value / count) for value in (no, yes) if value)


def exception_independence(exceptions: Iterable[bool]) -> ExceptionIndependence:
    """Conditional Markov LR and exact one-sided adjacent-hit clustering test.

    The LR conditions on the first observation. Its chi-square reference is
    withheld when a row/column margin vanishes or any fitted null cell is
    below five. The exact test conditions on the total number of hits in the
    entire sequence and assumes exchangeable placements under the null.
    """
    flags = tuple(exceptions)
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("exception sequence must contain booleans")
    counts = [0, 0, 0, 0]
    for previous, current in zip(flags, flags[1:]):
        counts[2 * previous + current] += 1
    n00, n01, n10, n11 = counts
    rows = (n00 + n01, n10 + n11)
    columns = (n00 + n10, n01 + n11)
    transitions = sum(rows)
    lr = asymptotic = exact = None
    status = "degenerate"
    if all((*rows, *columns)):
        pooled = _binomial_log_likelihood(*columns)
        markov = _binomial_log_likelihood(n00, n01) + _binomial_log_likelihood(n10, n11)
        lr = max(0.0, 2 * (markov - pooled))
        status = "sparse"
        if all(row * column >= 5 * transitions for row in rows for column in columns):
            status = "available"
            asymptotic = math.erfc(math.sqrt(lr / 2))
    hits = sum(flags)
    if 2 <= hits < len(flags):
        # With r runs of hits there are hits - r adjacent 1→1 pairs.
        # Split hits into r nonempty runs and choose r of the non-hit gaps.
        gaps = len(flags) - hits + 1
        at_least_observed = sum(
            math.comb(hits - 1, runs - 1) * math.comb(gaps, runs)
            for runs in range(1, min(hits - n11, gaps) + 1)
        )
        exact = at_least_observed / math.comb(len(flags), hits)
    return ExceptionIndependence(*counts, lr, asymptotic, status, exact)
