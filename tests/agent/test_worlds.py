"""Each copied pair trades its own two-thirds of the stocks; the first pair trades all."""

from __future__ import annotations

import numpy as np
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent import briefing, ideas
from halal_trader.agent.act import Act
from halal_trader.agent.toolbox import ToolError
from halal_trader.agent.worlds import in_world, seen
from tests.agent._support import FakeAlpaca, desk, new_session, panel

TICKERS = [f"T{i:04d}" for i in range(3000)]


def test_each_copied_pair_has_its_own_two_thirds_and_the_first_pair_has_all() -> None:
    worlds = [{s for s in TICKERS if in_world(w, s)} for w in range(5)]
    assert worlds[0] == set(TICKERS)
    for w in worlds[1:]:
        assert 0.63 < len(w) / len(TICKERS) < 0.70
    assert all(len(a & b) / len(a) < 0.75 for a in worlds[1:] for b in worlds[1:] if a is not b)
    assert in_world(3, "aapl") == in_world(3, "AAPL")  # the same every day, by its ticker


def test_a_pair_sees_its_share_buyable_and_every_price_as_before() -> None:
    p = panel(names=60)
    view = seen(p, 2)
    inside = np.array([in_world(2, s) for s in p.symbols])
    assert not ideas.buyable(view)[~inside].any()
    assert (ideas.buyable(view)[inside] == ideas.buyable(p)[inside]).all()
    assert view.feature("ret_20") is p.feature("ret_20") and seen(p, 0) is p
    listed = [line.split("\t")[0] for line in briefing.page(view, set()).splitlines()[2:-1]]
    assert len(listed) == 40 and all(in_world(2, s) for s in listed)


async def test_a_buy_outside_the_pairs_share_is_refused(engine: AsyncEngine) -> None:
    outside = next(s for s in TICKERS if not in_world(4, s))
    act = Act(desk(engine, FakeAlpaca()), await new_session(engine), world=4)
    ask = {"symbol": outside, "weight_pct": 5, "stop_price": 1, "target_price": None}
    with pytest.raises(ToolError, match="not among the stocks this book trades"):
        await act.buy(ask | {"review_in_days": 5, "thesis": "t", "invalidation": "i"})
