"""Testing a trading idea on the panel before money goes on it.

An idea is a list of conditions on a day's close ("rsi_14 below 30 and
vs_sma_200 above 0"), how long to hold, and optionally a stop. The test buys
every name that met them, at the next open, and compares each trade with **the
average of all the halal names that could have been bought that same morning**,
so a rising market cannot pass for skill.

What makes the answer hard to fool:

* trades opened in the same stretch of time share their luck, so the t-value is
  over periods (months, or longer for longer holds), not over trades;
* the idea must work in both halves of the decade;
* every test is recorded in ``quant_trials``, and the bar rises with the number
  tried: the best of fifty worthless ideas looks good.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from statistics import NormalDist
from typing import Any, Final

import numpy as np

from halal_trader.agent.panel import FEATURES, MARKET, Bools, Floats, Panel

COST: Final = 0.001  # each side, as the forward books charge
MIN_PRICE: Final = 5.0
MIN_DOLLAR_VOLUME_M: Final = 10.0
MAX_HOLD: Final = 60
MAX_CONDITIONS: Final = 6
SPLIT: Final = date(2022, 1, 1)
MIN_TRADES: Final = 100
MIN_PERIODS: Final = 24
TRIAL_KIND: Final = "agent_idea"


class BadIdea(ValueError):
    """The test cannot be run as asked; the message tells the model why."""


@dataclass(frozen=True, slots=True)
class Condition:
    feature: str
    op: str  # above | below
    value: float

    def __str__(self) -> str:
        return f"{self.feature} {self.op} {self.value:g}"


def conditions(raw: Sequence[dict[str, Any]]) -> list[Condition]:
    if not 1 <= len(raw) <= MAX_CONDITIONS:
        raise BadIdea(f"give 1 to {MAX_CONDITIONS} conditions")
    out = []
    for c in raw:
        if c.get("feature") not in FEATURES:
            raise BadIdea(f"unknown feature {c.get('feature')!r}; use one of {', '.join(FEATURES)}")
        if c.get("op") not in ("above", "below"):
            raise BadIdea("op is 'above' or 'below'")
        out.append(Condition(str(c["feature"]), str(c["op"]), float(c["value"])))
    return out


def matching(panel: Panel, wanted: Sequence[Condition]) -> Bools:
    """Where every condition holds (a missing value never does)."""
    mask = np.ones(panel.close.shape, dtype=np.bool_)
    with np.errstate(invalid="ignore"):
        for c in wanted:
            x = panel.feature(c.feature)
            mask &= (x > c.value) if c.op == "above" else (x < c.value)
    return mask


def buyable(panel: Panel) -> Bools:
    """Halal that day, not a penny stock at the price it then had, and traded enough."""
    price = panel.close if panel.raw_close is None else panel.raw_close
    with np.errstate(invalid="ignore"):
        return (
            panel.halal
            & (price >= MIN_PRICE)
            & (panel.feature("dollar_volume") >= MIN_DOLLAR_VOLUME_M)
        )


def one_a_company(panel: Panel) -> Bools:
    """What can be bought, with one row for a company that has two share classes."""
    return buyable(panel) & ~panel.lesser_class()


def _held(close: Floats, hold: int) -> Floats:
    """The close ``hold`` sessions after each day, else the last one before bars end."""
    filled = close.copy()
    for t in range(1, filled.shape[1]):
        gone = np.isnan(filled[:, t])
        filled[gone, t] = filled[gone, t - 1]
    out = np.full_like(close, np.nan)
    out[:, :-hold] = filled[:, hold:]
    return out


def _first_of_each(mask: Bools, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Signal days, skipping those while the name's previous trade is still open."""
    rows, cols = [], []
    for i in range(mask.shape[0]):
        free = 0
        for t in np.flatnonzero(mask[i]):
            if t >= free:
                rows.append(i)
                cols.append(int(t))
                free = int(t) + gap
    return np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)


def _t(values: np.ndarray) -> float:
    if len(values) < 3:
        return 0.0
    sd = float(values.std(ddof=1))
    return float(values.mean()) / (sd / math.sqrt(len(values))) if sd > 0 else 0.0


@dataclass(frozen=True, slots=True)
class IdeaResult:
    trades: int
    periods: int
    win_rate_pct: float  # ended above its cost
    mean_trade_pct: float  # after costs
    mean_vs_halal_pct: float  # after costs, against the same morning's average halal name
    mean_vs_spy_pct: float
    worst_trade_pct: float
    stopped_pct: float
    first_half_vs_halal_pct: float
    second_half_vs_halal_pct: float
    t_value: float
    t_needed: float
    tests_so_far: int
    matches_now: int
    verdict: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def run(
    panel: Panel,
    wanted: Sequence[Condition],
    *,
    hold: int,
    stop_pct: float | None,
    tests_before: int = 0,
) -> IdeaResult:
    """The whole test, in memory. ``stop_pct``: 8 means 8% below the entry."""
    if not 1 <= hold <= MAX_HOLD:
        raise BadIdea(f"hold 1 to {MAX_HOLD} sessions")
    if stop_pct is not None and not 1 <= stop_pct <= 50:
        raise BadIdea("a stop is 1 to 50 (% below the entry), or null")
    can_buy = buyable(panel)
    signals = matching(panel, wanted) & can_buy
    now = int(signals[:, -1].sum())

    last = len(panel.days) - hold  # the exit must be inside the data
    entry = np.full_like(panel.open, np.nan)
    entry[:, :-1] = panel.open[:, 1:]
    exit_ = _held(panel.close, hold)
    with np.errstate(all="ignore"):
        plain = exit_ / entry - 1
    plain[:, last:] = np.nan
    peers = np.where(can_buy, plain, np.nan)
    with np.errstate(all="ignore"):
        counted = np.sum(~np.isnan(peers), axis=0)
        average = np.nansum(peers, axis=0) / np.maximum(counted, 1)

    i, t = _first_of_each(signals & ~np.isnan(plain), hold)
    needed = NormalDist().inv_cdf(1 - 0.05 / (2 * (tests_before + 1)))
    if len(i) == 0:
        return IdeaResult(
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            round(needed, 2),
            tests_before + 1,
            now,
            "never happened",
        )
    paid = entry[i, t]
    got = plain[i, t].astype(np.float64)
    stopped = np.zeros(len(i), dtype=np.bool_)
    if stop_pct is not None:
        level = paid * (1 - stop_pct / 100)
        for k in range(1, hold + 1):
            low, opened = panel.low[i, t + k], panel.open[i, t + k]
            hit = ~stopped & (low <= level)
            # A gap through the stop sells at the open, not at the stop.
            got[hit] = (np.minimum(opened, level) / paid - 1)[hit]
            stopped |= hit
    got -= 2 * COST
    vs_halal = got - average[t]
    vs_spy = got - plain[panel.row[MARKET], t]

    months = max(1, math.ceil(hold / 21))
    period = np.array([(panel.days[x].year * 12 + panel.days[x].month) // months for x in t])
    by_period = np.array([vs_halal[period == p].mean() for p in np.unique(period)])
    early = np.array([panel.days[x] < SPLIT for x in t])
    halves = [float(vs_halal[h].mean()) if h.any() else 0.0 for h in (early, ~early)]
    value = _t(by_period)

    if len(i) < MIN_TRADES or len(by_period) < MIN_PERIODS:
        verdict = f"too few to say ({len(i)} trades in {len(by_period)} periods)"
    elif value >= needed and min(halves) > 0:
        verdict = "holds up: both halves positive, and beyond luck for the number of ideas tried"
    elif value <= -needed:
        verdict = "harmful: reliably worse than buying the average halal name"
    elif min(halves) > 0:
        verdict = "not proven: positive in both halves, but luck could do this"
    else:
        verdict = "no edge: it does not beat the average halal name in both halves"
    return IdeaResult(
        trades=len(i),
        periods=len(by_period),
        win_rate_pct=round(100 * float((got > 0).mean()), 1),
        mean_trade_pct=round(100 * float(got.mean()), 2),
        mean_vs_halal_pct=round(100 * float(vs_halal.mean()), 2),
        mean_vs_spy_pct=round(100 * float(np.nanmean(vs_spy)), 2),
        worst_trade_pct=round(100 * float(got.min()), 1),
        stopped_pct=round(100 * float(stopped.mean()), 1),
        first_half_vs_halal_pct=round(100 * halves[0], 2),
        second_half_vs_halal_pct=round(100 * halves[1], 2),
        t_value=round(value, 2),
        t_needed=round(needed, 2),
        tests_so_far=tests_before + 1,
        matches_now=now,
        verdict=verdict,
    )
