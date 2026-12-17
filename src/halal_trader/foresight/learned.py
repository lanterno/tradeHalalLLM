"""The learned model: every number we hold about a stock, weighed together.

Past tests here asked one question at a time (an earnings surprise, an insider
buying). This asks them all at once and lets boosted trees find which matter, and
in which company. Each number enters as the stock's **rank among the halal names
that day**, so the model learns "cheaper than most", not a price level that will
never come back. What it predicts is the chance of beating the middle halal name.

Its settings were fixed before its first exam and are not tuned on one: a setting
chosen by the exam it sits has seen the answers.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Final

import numpy as np

from halal_trader.agent.ideas import buyable
from halal_trader.agent.panel import FEATURES, MARKET, Floats, Panel
from halal_trader.foresight.exam import MIN_NAMES, ranks

SETTINGS: Final[dict[str, Any]] = {
    "learning_rate": 0.03,
    "max_iter": 300,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 500,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}
EVERY: Final = 5  # sessions between the days it learns from
STATE: Final = ("vs_sma_200", "atr_pct", "ret_20")  # the market's own, the same for every name


def inputs(panel: Panel, extras: dict[str, Floats]) -> tuple[list[str], np.ndarray]:
    """(names, cube of stock x day x input); NaN where nothing was known."""
    names = [*FEATURES, *extras, *(f"market_{s}" for s in STATE)]
    cube = np.full((*panel.close.shape, len(names)), np.nan, dtype=np.float32)
    can_buy = buyable(panel)
    ranked = [panel.feature(f) for f in FEATURES] + list(extras.values())
    for t in range(panel.close.shape[1]):
        here = np.flatnonzero(can_buy[:, t])
        if len(here) < MIN_NAMES:
            continue
        for k, matrix in enumerate(ranked):
            known = here[np.isfinite(matrix[here, t])]
            if len(known) >= MIN_NAMES:
                cube[known, t, k] = ranks(matrix[known, t])
    for k, name in enumerate(STATE, start=len(ranked)):
        cube[:, :, k] = panel.feature(name)[panel.row[MARKET]]
    return names, cube


def learn(panel: Panel, cube: np.ndarray, results: Floats, hold: int, until: date) -> Any:
    """A model fitted on outcomes complete by ``until``."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    xs, ys = [], []
    for t in range(0, len(panel.days) - hold, EVERY):
        if panel.days[t + hold] > until:
            break
        here = np.flatnonzero(np.isfinite(results[:, t]))
        if len(here) < MIN_NAMES:
            continue
        xs.append(cube[here, t])
        ys.append(results[here, t] > np.median(results[here, t]))
    if not xs:
        raise ValueError(f"nothing to learn from by {until}")
    return HistGradientBoostingClassifier(**SETTINGS).fit(np.concatenate(xs), np.concatenate(ys))


def forecast(panel: Panel, cube: np.ndarray, model: Any, days: range | None = None) -> Floats:
    """The chance, per stock and day, of beating the middle halal name; NaN when not buyable."""
    can_buy = buyable(panel)
    out = np.full(panel.close.shape, np.nan, dtype=np.float32)
    for t in days if days is not None else range(len(panel.days)):
        here = np.flatnonzero(can_buy[:, t])
        if len(here) >= MIN_NAMES:
            out[here, t] = model.predict_proba(cube[here, t])[:, 1]
    return out
