"""What the agent may not do, whatever it decides.

Pure arithmetic over the book's state: desk.py reads the state, asks here, and
places only what comes back. The model proposes a weight and a stop; the size
is the smallest of every limit below. A refusal says which limit, so the model
can plan around it instead of guessing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from halal_trader.config import AgentSettings

MIN_NOTIONAL = 1.0  # Alpaca's smallest fractional order
MIN_FRACTION = 0.005  # of equity: below this a position cannot matter


class Refused(Exception):
    """The order is not allowed; the message is for the model and the record."""


@dataclass(frozen=True, slots=True)
class Held:
    symbol: str
    sector: str | None
    quantity: float
    price: float
    stop: float

    @property
    def value(self) -> float:
        return self.quantity * self.price

    @property
    def at_risk(self) -> float:
        """Lost from here if the stop is hit; nothing once the stop is above the price."""
        return self.quantity * max(0.0, self.price - self.stop)


@dataclass(frozen=True, slots=True)
class BookState:
    equity: float
    cash: float  # the account's own money only, never borrowing power
    held: Sequence[Held]
    buys_today: int
    day_start_equity: float

    @property
    def day_change(self) -> float:
        return self.equity / self.day_start_equity - 1 if self.day_start_equity > 0 else 0.0

    @property
    def heat(self) -> float:
        return sum(h.at_risk for h in self.held)

    def in_sector(self, sector: str | None) -> float:
        return sum(h.value for h in self.held if h.sector == sector)


@dataclass(frozen=True, slots=True)
class Sized:
    quantity: float
    notional: float
    at_risk: float
    bound_by: str  # the limit that set the size


def check_stop(price: float, stop: float, limits: AgentSettings) -> None:
    distance = 1 - stop / price
    if not limits.min_stop_distance <= distance <= limits.max_stop_distance:
        raise Refused(
            f"a stop at ${stop:.2f} is {distance:.1%} below the price ${price:.2f}; it must be "
            f"{limits.min_stop_distance:.0%} to {limits.max_stop_distance:.0%} below"
        )


def check_room(state: BookState, symbol: str, limits: AgentSettings) -> None:
    """The limits that do not depend on size."""
    if state.equity <= 0:
        raise Refused("the account has no equity")
    if any(h.symbol == symbol for h in state.held):
        raise Refused(f"{symbol} is already held; positions are not added to")
    if state.day_change <= -limits.daily_loss_limit:
        raise Refused(
            f"the book is {state.day_change:.1%} today; no buys past "
            f"-{limits.daily_loss_limit:.0%} in a day"
        )
    if len(state.held) >= limits.max_positions:
        raise Refused(f"{limits.max_positions} positions are open, the most allowed")
    if state.buys_today >= limits.max_buys_per_day:
        raise Refused(f"{limits.max_buys_per_day} buys were made today, the most allowed")


def size(
    state: BookState,
    *,
    sector: str | None,
    price: float,
    stop: float,
    weight_pct: float,
    limits: AgentSettings,
) -> Sized:
    """How many shares: the smallest of what was asked and every limit."""
    if not weight_pct > 0:
        raise Refused("weight_pct must be above 0")
    equity = state.equity
    per_dollar = 1 - stop / price  # lost per dollar bought, if stopped
    rooms = {
        "the weight asked for": weight_pct / 100 * equity,
        f"the {limits.max_position_pct:.0%} position limit": limits.max_position_pct * equity,
        f"the {limits.risk_per_trade_pct:.0%} risk-per-trade limit": (
            limits.risk_per_trade_pct * equity / per_dollar
        ),
        f"the {limits.max_heat_pct:.0%} limit on total risk": (
            (limits.max_heat_pct * equity - state.heat) / per_dollar
        ),
        f"the {limits.max_sector_pct:.0%} limit on one sector": (
            limits.max_sector_pct * equity - state.in_sector(sector)
        ),
        "the cash available": state.cash - limits.cash_buffer * equity,
    }
    bound_by = min(rooms, key=lambda k: rooms[k])
    notional = rooms[bound_by]
    floor = max(MIN_NOTIONAL, MIN_FRACTION * equity)
    if notional < floor:
        raise Refused(
            f"{bound_by} leaves room for ${max(notional, 0):,.2f}, under the ${floor:,.2f} minimum"
        )
    quantity = math.floor(notional / price * 1e6) / 1e6
    return Sized(quantity, quantity * price, quantity * price * per_dollar, bound_by)


def room(state: BookState, limits: AgentSettings) -> dict[str, Any]:
    """What is left under each limit, for the briefing."""
    return {
        "positions_left": max(0, limits.max_positions - len(state.held)),
        "buys_left_today": max(0, limits.max_buys_per_day - state.buys_today),
        "cash_to_spend": round(max(0.0, state.cash - limits.cash_buffer * state.equity), 2),
        "risk_left_pct": round(100 * max(0.0, limits.max_heat_pct - state.heat / state.equity), 2)
        if state.equity > 0
        else 0.0,
    }
