"""Correlated Student-t shocks capped into bounded simple scenario returns.

Each row is a scenario observation. It is not a dated market observation or
an increment of a backtested trading strategy. Dollar exposures stay constant.
"""

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray


ASSETS = ("SYNTH_BTC", "SYNTH_ETH", "SYNTH_SOL")
EXPOSURES_USD = (10_000.0, 5_000.0, -3_000.0)
CORRELATION = ((1.0, 0.7, 0.5), (0.7, 1.0, 0.6), (0.5, 0.6, 1.0))
SHOCK_SCALES = (0.018, 0.026, 0.035)
RETURN_BOUND = 0.95


@dataclass(frozen=True)
class Scenarios:
    returns: NDArray[np.float64]
    seed: int
    degrees_of_freedom: float
    stress_start: int
    stress_end_exclusive: int
    capped_components: int

    def losses(self) -> NDArray[np.float64]:
        """Positive loss = minus the constant-exposure linear scenario P&L."""
        losses = -(self.returns @ np.asarray(EXPOSURES_USD))
        if not np.all(np.isfinite(losses)):
            raise ValueError("Scenario losses must remain finite")
        return losses


def generate_scenarios(
    periods: int = 1500, seed: int = 42, degrees_of_freedom: float = 5.0
) -> Scenarios:
    """Generate synthetic simple shocks with unit-variance t innovations.

    A shared chi-square scale per row gives a multivariate Student-t innovation.
    Its covariance is CORRELATION before marginal scales and the deterministic
    2.5x volatility stress segment. Final shocks are capped at +/-95% so every
    simple return remains above -100% and all moments exist. This is a
    winsorized synthetic fixture, not an exact Student-t return distribution.
    Capped component counts are recorded, not silently discarded.
    """
    if isinstance(periods, bool) or not isinstance(periods, int) or periods < 2:
        raise ValueError("periods must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not math.isfinite(degrees_of_freedom) or degrees_of_freedom <= 2:
        raise ValueError("degrees_of_freedom must be finite and > 2")
    rng = np.random.default_rng(seed)
    correlated = rng.standard_normal((periods, len(ASSETS))) @ np.linalg.cholesky(
        np.asarray(CORRELATION)
    ).T
    scaling = np.sqrt((degrees_of_freedom - 2) / rng.chisquare(degrees_of_freedom, periods))
    stress_start = periods // 2
    stress_end = stress_start + max(1, periods // 8)
    regime_scale = np.ones(periods)
    regime_scale[stress_start:stress_end] = 2.5
    raw_returns = correlated * scaling[:, None] * np.asarray(SHOCK_SCALES)
    raw_returns *= regime_scale[:, None]
    if not np.all(np.isfinite(raw_returns)):
        raise ValueError("Synthetic scenario overflow; change seed or generator assumptions")
    capped_components = int(np.count_nonzero(np.abs(raw_returns) > RETURN_BOUND))
    returns = np.clip(raw_returns, -RETURN_BOUND, RETURN_BOUND)
    return Scenarios(returns, seed, degrees_of_freedom, stress_start, stress_end, capped_components)
