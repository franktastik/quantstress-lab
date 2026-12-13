"""Pathwise isolated margin research using QuantRisk's constant-rate model."""

from dataclasses import dataclass, replace
import math
from numbers import Real
from typing import Iterable

from quantrisk.margin import IsolatedPosition, PositionRisk, evaluate_position


@dataclass(frozen=True)
class MarketStep:
    mark_price: float
    funding_reference_price: float
    funding_rate: float

    def __post_init__(self) -> None:
        for field in ("mark_price", "funding_reference_price", "funding_rate"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{field} must be finite")
        if self.mark_price <= 0 or self.funding_reference_price <= 0:
            raise ValueError("mark and funding reference prices must be positive")


@dataclass(frozen=True)
class PathValuation:
    step: int
    funding_reference_price: float | None
    funding_rate: float | None
    funding_cash_paid: float
    cumulative_funding_paid: float
    risk: PositionRisk


@dataclass(frozen=True)
class PositionPath:
    valuations: tuple[PathValuation, ...]

    @property
    def liquidation_step(self) -> int | None:
        """First maintenance breach, including equality, in the toy model."""
        final = self.valuations[-1]
        return final.step if final.risk.margin_breached else None


def trace_position(position: IsolatedPosition, steps: Iterable[MarketStep]) -> PositionPath:
    """Value at entry, then book funding and value at each mark until the first breach.

    A positive funding rate charges a long and credits a short. The entry
    valuation includes any fees and funding already booked on the position.
    No forced fill is simulated and later observations cannot reopen a path.
    """
    initial = evaluate_position(position, position.entry_price)
    valuations = [PathValuation(0, None, None, 0.0, position.funding_paid, initial)]
    if initial.margin_breached:
        return PositionPath(tuple(valuations))

    cumulative_funding = position.funding_paid
    for index, event in enumerate(steps, start=1):
        funding_paid = position.quantity * event.funding_reference_price * event.funding_rate
        cumulative_funding += funding_paid
        risk = evaluate_position(replace(position, funding_paid=cumulative_funding), event.mark_price)
        valuations.append(PathValuation(
            index, event.funding_reference_price, event.funding_rate, funding_paid, cumulative_funding, risk,
        ))
        if risk.margin_breached:
            break
    return PositionPath(tuple(valuations))


def funding_breach_example() -> tuple[IsolatedPosition, tuple[MarketStep, ...]]:
    """An illustrative 5x long whose second funding payment triggers a breach."""
    position = IsolatedPosition("DEMO", quantity=1, entry_price=1000, collateral=200, maintenance_rate=.05)
    return position, (MarketStep(950, 1000, .01), MarketStep(860, 1000, .01), MarketStep(1000, 1000, .01))
