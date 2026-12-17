"""The exam: does a ranking of stocks foretell which do better?

A forecaster hands over one number per stock and day (higher: more likely to beat
the others). On every exam day the halal names that could be bought are ranked by
it, bought at the next open and judged ``hold`` sessions later, against **the
average of all the halal names that morning**, so a rising market is no skill.

* **Rank correlation** asks whether the whole order was right. Pure luck gives 0;
  good professional forecasts give 0.02 to 0.05.
* **The top ten** asks whether money could be made of it: the ten strongest, equal
  weights, paying ``COST`` on what changes hands.

Exam days are ``hold`` sessions apart, so no two share an outcome and the t-value
means what it says. The bar rises with the number of forecasters that have sat the
exam (``needed``): the best of fifty worthless ones looks good.

Three periods, and the last is **sealed**: it is opened once, for a forecaster that
has already passed the middle one.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date
from statistics import NormalDist
from typing import Any, Final

import numpy as np

from halal_trader.agent.ideas import COST, buyable
from halal_trader.agent.panel import Floats, Panel

HOLDS: Final = (5, 20)
TOP: Final = 10
MIN_NAMES: Final = 30
MIN_EXAMS: Final = 20

LEARN: Final = (date(2016, 1, 1), date(2021, 12, 31))
TEST: Final = (date(2022, 1, 1), date(2024, 12, 31))
SEALED: Final = (date(2025, 1, 1), date(2100, 1, 1))


def outcomes(panel: Panel, hold: int) -> Floats:
    """Each buyable name's return from the next open to ``hold`` sessions on, less the average.

    A name whose bars end while held is judged at its last close: a company that
    was bought out or failed is part of what happened, not a gap in the data.
    """
    n = panel.close.shape[1]
    filled = panel.close.copy()
    for t in range(1, n):
        gone = np.isnan(filled[:, t])
        filled[gone, t] = filled[gone, t - 1]
    out = np.full_like(panel.close, np.nan)
    with np.errstate(all="ignore"):
        out[:, : n - hold] = filled[:, hold:] / panel.open[:, 1 : n - hold + 1] - 1
    out[~buyable(panel)] = np.nan
    counted = np.sum(~np.isnan(out), axis=0)
    average = np.nansum(out, axis=0) / np.maximum(counted, 1)
    result: Floats = (out - average).astype(np.float32)
    return result


def ranks(x: np.ndarray) -> np.ndarray:
    """0 to 1, ties sharing their average place."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    places: np.ndarray = (last - (counts + 1) / 2)[inverse] / max(len(x) - 1, 1)
    return places


def _t(x: np.ndarray) -> float:
    sd = float(x.std(ddof=1)) if len(x) > 2 else 0.0
    return float(x.mean()) / sd * math.sqrt(len(x)) if sd > 0 else 0.0


def needed(tried_before: int) -> float:
    """The t-value that luck reaches 5 times in 100 given this many tries."""
    return NormalDist().inv_cdf(1 - 0.05 / (2 * (tried_before + 1)))


@dataclass(frozen=True, slots=True)
class Grade:
    hold: int
    exams: int
    rank_corr: float
    rank_corr_t: float
    top_vs_halal_pct: float  # a holding period, after costs
    top_vs_halal_t: float
    top_beat_pct: float  # of the top ten, how many beat the average halal name
    base_beat_pct: float  # of all of them, how many did
    t_needed: float
    passed: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def examine(
    panel: Panel,
    scores: Floats,
    hold: int,
    period: tuple[date, date],
    *,
    tried_before: int = 0,
    results: Floats | None = None,
) -> Grade | None:
    """The grade over ``period``, or None with too few exam days to give one."""
    results = outcomes(panel, hold) if results is None else results
    corr, top, beat, base = [], [], [], []
    held: set[int] = set()
    inside = [t for t, d in enumerate(panel.days) if period[0] <= d <= period[1]]
    for t in inside[::hold]:
        # The outcome itself must fall inside the period, or the next one leaks in.
        if t + hold >= len(panel.days) or panel.days[t + hold] > period[1]:
            break
        names = np.flatnonzero(np.isfinite(scores[:, t]) & np.isfinite(results[:, t]))
        if len(names) < MIN_NAMES:
            continue
        mine, real = ranks(scores[names, t]), results[names, t]
        if mine.std() == 0:
            continue
        corr.append(float(np.corrcoef(mine, ranks(real))[0, 1]))
        # Ten, or the best quarter where a forecaster speaks about only a few names.
        best = names[np.argsort(-mine, kind="stable")[: min(TOP, len(names) // 4)]]
        changed = len(set(best.tolist()) - held) / len(best)
        held = set(best.tolist())
        top.append(float(results[best, t].mean()) - 2 * COST * changed)
        beat.append(float((results[best, t] > 0).mean()))
        base.append(float((real > 0).mean()))
    if len(corr) < MIN_EXAMS:
        return None
    c, g = np.array(corr), np.array(top)
    bar = needed(tried_before)
    return Grade(
        hold=hold,
        exams=len(c),
        rank_corr=round(float(c.mean()), 4),
        rank_corr_t=round(_t(c), 2),
        top_vs_halal_pct=round(100 * float(g.mean()), 3),
        top_vs_halal_t=round(_t(g), 2),
        top_beat_pct=round(100 * float(np.mean(beat)), 1),
        base_beat_pct=round(100 * float(np.mean(base)), 1),
        t_needed=round(bar, 2),
        passed=_t(c) >= bar and float(g.mean()) > 0,
    )
