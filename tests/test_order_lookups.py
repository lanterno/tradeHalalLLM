"""What the bot asks Alpaca after the fact: a lost order, a split, a missing stop."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from halal_trader.data.alpaca_market import AlpacaMarketData, Split
from halal_trader.mcp.client import AlpacaMCPClient, MCPToolError
from halal_trader.trading import scheduler
from halal_trader.trading.scheduler import TradingBot

_MISSING = (
    "Error calling tool 'get_order_by_client_id': HTTP error 404: Not Found - "
    "{'code': 40410000, 'message': 'order not found for buy-1-2'}"
)


def _client(answer: Any) -> AlpacaMCPClient:
    client = AlpacaMCPClient()
    client.call_tool = AsyncMock(  # type: ignore[method-assign]
        side_effect=answer if isinstance(answer, Exception) else None, return_value=answer
    )
    return client


async def test_only_alpacas_own_404_means_it_never_got_the_order() -> None:
    assert await _client(MCPToolError(_MISSING)).get_order_by_client_id("buy-1-2") is None
    for unclear in (MCPToolError("HTTP error 500 for buy-404-1"), "odd text", {}):
        with pytest.raises(MCPToolError):
            await _client(unclear).get_order_by_client_id("buy-404-1")


async def test_splits_are_read_both_ways() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["symbols"] == "AAA,BBB"
        rows = {
            "forward_splits": [
                {"symbol": "AAA", "ex_date": "2026-12-02", "new_rate": 4, "old_rate": 1}
            ],
            "reverse_splits": [
                {"symbol": "BBB", "ex_date": "2026-12-09", "new_rate": 1, "old_rate": 10}
            ],
        }
        return httpx.Response(200, json={"corporate_actions": rows})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    market = AlpacaMarketData("k", "s", paper=True, client=http)
    found = await market.splits(["bbb", "AAA"], start=date(2026, 12, 1), end=date(2026, 12, 10))
    assert found == [Split("AAA", date(2026, 12, 2), 4.0), Split("BBB", date(2026, 12, 9), 0.1)]


async def test_a_day_trader_position_without_a_stop_is_reported_once_it_lasts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scheduler, "beat", AsyncMock())
    alerts = SimpleNamespace(notify=AsyncMock())
    bot: Any = SimpleNamespace(_engine=None, _bare={}, _alerts=alerts)

    async def tick(*bare: str) -> None:
        await TradingBot._monitor_ticked(bot, {"unprotected": list(bare)})

    for _ in range(3):
        await tick("NVDA")
    await tick()  # protected again: the count starts over
    for _ in range(3):
        await tick("NVDA")
    alerts.notify.assert_not_awaited()
    await tick("NVDA")
    assert alerts.notify.await_args.args[0] == "stock.stop.unprotected"
