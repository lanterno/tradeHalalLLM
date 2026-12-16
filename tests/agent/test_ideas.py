"""A test of an idea must see an edge that is there, and none where there is none."""

from __future__ import annotations

import numpy as np
import pytest

from halal_trader.agent import ideas
from halal_trader.agent.ideas import BadIdea, Condition
from halal_trader.agent.panel import FEATURES
from tests.agent._support import panel

DOWN = [Condition("ret_5", "below", -4.0)]


def test_random_walks_have_no_edge() -> None:
    got = ideas.run(panel(), DOWN, hold=5, stop_pct=None)
    assert got.trades > 500
    assert not got.verdict.startswith("holds up")


def test_a_planted_edge_is_found_and_costs_are_charged() -> None:
    p = panel()
    with np.errstate(invalid="ignore"):
        signal = p.feature("ret_5") < -4.0
    lift = np.zeros_like(p.close)
    for k in range(2, 7):  # rises 1% a day from the day after the entry
        lift[:, k:] += 0.01 * signal[:, :-k]
    factor = np.exp(np.cumsum(lift, axis=1)).astype(np.float32)
    for name in ("open", "high", "low", "close"):
        setattr(p, name, getattr(p, name) * factor)
    p._cache.clear()
    got = ideas.run(p, DOWN, hold=5, stop_pct=None)
    assert got.mean_vs_halal_pct > 1 and got.t_value > got.t_needed


def test_the_bar_rises_with_the_number_of_ideas_tried() -> None:
    p = panel()
    first = ideas.run(p, DOWN, hold=5, stop_pct=None)
    fiftieth = ideas.run(p, DOWN, hold=5, stop_pct=None, tests_before=49)
    assert first.t_needed == pytest.approx(1.96) and fiftieth.t_needed > 3.2


def test_a_stop_limits_the_loss_but_not_through_a_gap() -> None:
    p = panel()
    plain = ideas.run(p, DOWN, hold=20, stop_pct=None)
    stopped = ideas.run(p, DOWN, hold=20, stop_pct=5)
    assert stopped.stopped_pct > 10
    assert plain.worst_trade_pct < stopped.worst_trade_pct <= -5


def test_the_entry_is_the_next_open_not_the_signals_close() -> None:
    """A jump between the signal's close and the next open is not earned."""
    p = panel(days=300, names=3)
    for name in ("open", "high", "low", "close"):
        getattr(p, name)[:] = 100.0
        getattr(p, name)[0, 200:] = 150.0
    p.volume[0, 199] = 2e7
    p._cache.clear()
    got = ideas.run(p, [Condition("volume_ratio", "above", 5.0)], hold=5, stop_pct=None)
    assert got.trades == 1 and got.mean_trade_pct == pytest.approx(-0.2)


def test_every_feature_can_be_computed_and_uses_nothing_later() -> None:
    p = panel(days=400)
    cut = panel(days=400)
    for name in ("open", "high", "low", "close", "volume"):
        getattr(cut, name)[:, 350:] *= 3
    for name in FEATURES:
        np.testing.assert_array_equal(p.feature(name)[:, :350], cut.feature(name)[:, :350], name)


@pytest.mark.parametrize(
    "raw",
    [
        [],
        [{"feature": "moon_phase", "op": "above", "value": 1}],
        [{"feature": "ret_5", "op": "equals", "value": 1}],
    ],
)
def test_an_unusable_idea_is_refused(raw: list[dict[str, object]]) -> None:
    with pytest.raises(BadIdea):
        ideas.conditions(raw)
