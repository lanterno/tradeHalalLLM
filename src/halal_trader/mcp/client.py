"""MCP client that spawns and connects to the Alpaca MCP server."""

import json
import logging
import re
from collections.abc import Sequence
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from halal_trader.config import Settings, get_settings
from halal_trader.domain.models import Account, MarketClock, Position
from halal_trader.market_hours import now_eastern, today_eastern

logger = logging.getLogger(__name__)


class MCPToolError(RuntimeError):
    """The MCP server reported a tool call as failed (``isError``)."""


def _flex_get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Look up a value trying multiple key variants (snake_case, camelCase, etc.).

    The Alpaca MCP server may return keys in different casings depending on version.
    """
    for key in keys:
        if key in d:
            return d[key]
    return default


def _unwrap_mcp_envelope(parsed: Any) -> Any:
    """Strip the Alpaca MCP security wrapper so callers see the real payload.

    The server wraps EVERY tool result as
    ``{"_alpaca_mcp_security": {...metadata...}, "data": <actual payload>}``.
    Only unwrap when both keys are present (the exact wrapper signature) so a
    genuine payload that merely has a ``data`` key is left untouched. Applied
    centrally in :meth:`call_tool` — 2026-07-01 this envelope silently broke
    clock (is_open→closed → no cycles), positions (→ 100% reconcile drift),
    account and bars all at once.
    """
    if isinstance(parsed, dict) and "data" in parsed and "_alpaca_mcp_security" in parsed:
        return parsed["data"]
    return parsed


# Where infra/Dockerfile installs the server's frozen closure at build time.
BAKED_SERVER = Path("/opt/alpaca-mcp/bin/alpaca-mcp-server")


def server_parameters(
    settings: Settings, *, baked_server: Path = BAKED_SERVER
) -> StdioServerParameters:
    """How the broker subprocess is launched: pinned version, paper flag, keys.

    The alpaca-mcp-server CLI has no "serve" subcommand: it defaults to the
    stdio transport when launched with no args, which is exactly what MCP's
    StdioServerParameters expects. In the Docker image the server is a
    build-time install launched by path; on a host it is
    `uvx alpaca-mcp-server@X.Y.Z` (see AlpacaSettings for why both are pinned).
    """
    if baked_server.exists():
        command, args = str(baked_server), []
    else:
        command, args = "uvx", [f"alpaca-mcp-server@{settings.alpaca.mcp_server_version}"]
    return StdioServerParameters(
        command=command,
        args=args,
        env={
            "ALPACA_API_KEY": settings.alpaca.api_key,
            "ALPACA_SECRET_KEY": settings.alpaca.secret_key,
            "ALPACA_PAPER_TRADE": str(settings.alpaca.paper_trade),
        },
    )


class AlpacaMCPClient:
    """Programmatic MCP client for the Alpaca trading server.

    Spawns ``alpaca-mcp-server`` as a subprocess and communicates
    via the stdio transport.
    """

    def __init__(self) -> None:
        self.session: ClientSession | None = None
        self._exit_stack = AsyncExitStack()
        self._tools: dict[str, Any] = {}

    # ── Lifecycle ───────────────────────────────────────────────

    async def connect(self) -> None:
        """Spawn the Alpaca MCP server and establish a session."""
        server_params = server_parameters(get_settings())

        transport = await self._exit_stack.enter_async_context(stdio_client(server_params))
        read_stream, write_stream = transport

        self.session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self.session.initialize()

        # Cache available tools
        response = await self.session.list_tools()
        self._tools = {tool.name: tool for tool in response.tools}
        logger.info("Connected to Alpaca MCP server (%d tools available)", len(self._tools))
        logger.debug("Available tools: %s", list(self._tools.keys()))

    async def disconnect(self) -> None:
        """Cleanly shut down the MCP session and subprocess."""
        try:
            await self._exit_stack.aclose()
        except Exception as e:  # noqa: BLE001 — shutdown cleanup only
            logger.debug("MCP exit stack cleanup error (safe to ignore): %r", e)
        self.session = None
        self._tools = {}
        logger.info("Disconnected from Alpaca MCP server")

    # ── Tool execution ──────────────────────────────────────────

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        raise_on_error: bool = False,
    ) -> Any:
        """Execute a tool on the Alpaca MCP server and return the result.

        A result the server flags ``isError`` is always logged at ERROR. With
        ``raise_on_error`` it raises :class:`MCPToolError` instead of being
        returned as if it were a payload; the position-closing wrappers and
        the account and positions reads use it, because their callers cannot
        tell a refusal from a success, an empty account or a flat book.

        Times every call and emits the ``halal_trader_broker_call_ms``
        histogram with ``broker="alpaca"`` + the tool name as ``method``,
        so the Grafana dashboard shows per-tool p50/p95 latency and the
        broker-error-rate panel covers MCP exceptions too.
        """
        if self.session is None:
            raise RuntimeError("Not connected to Alpaca MCP server. Call connect() first.")
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}. Available: {list(self._tools.keys())}")

        logger.debug("Calling MCP tool: %s(%s)", name, arguments or {})
        result = await self.session.call_tool(name, arguments or {})

        # Extract text content from the result
        contents = []
        for item in result.content:
            if hasattr(item, "text"):
                contents.append(item.text)
            elif hasattr(item, "data"):
                contents.append(item.data)

        # Try to parse JSON responses
        combined = "\n".join(str(c) for c in contents)
        logger.debug("Raw MCP response for %s: %s", name, combined[:500])
        if getattr(result, "isError", False):
            logger.error("MCP tool %s failed: %s", name, combined[:500])
            if raise_on_error:
                raise MCPToolError(f"{name}: {combined[:500]}")
        try:
            parsed = json.loads(combined)
        except json.JSONDecodeError, TypeError:
            return combined
        # Strip the Alpaca MCP security wrapper centrally (see the helper).
        return _unwrap_mcp_envelope(parsed)

    # ── Convenience wrappers ────────────────────────────────────

    async def get_account_info(self) -> Account:
        # A refusal raises: read as an account, its error text gave all-zero
        # equity, which the loss limit took for a $100k baseline.
        raw = await self.call_tool("get_account_info", raise_on_error=True)
        logger.debug(
            "get_account_info() raw response type=%s keys=%s",
            type(raw).__name__,
            list(raw.keys()) if isinstance(raw, dict) else repr(raw)[:200],
        )
        if isinstance(raw, dict):
            return Account(
                equity=float(_flex_get(raw, "equity", default=0) or 0),
                buying_power=float(
                    _flex_get(raw, "buying_power", "buyingPower", "buying_power", default=0) or 0
                ),
                cash=float(_flex_get(raw, "cash", default=0) or 0),
                portfolio_value=float(
                    _flex_get(raw, "portfolio_value", "portfolioValue", default=0) or 0
                ),
                status=str(_flex_get(raw, "status", default="")),
            )
        # Fallback: extract values from human-readable text response.
        # The Alpaca MCP server returns text like:
        #   Equity: $100000.00
        #   Buying Power: $200000.00
        #   Cash: $100000.00
        #   Portfolio Value: $100000.00
        #   Status: ACTIVE
        if isinstance(raw, str) and raw.strip():
            logger.debug(
                "get_account_info() received text instead of JSON — parsing: %s",
                raw[:200],
            )
            account = Account()
            equity_match = re.search(r"equity[:\s]*\$?([\d,]+\.?\d*)", raw, re.IGNORECASE)
            if equity_match:
                account.equity = float(equity_match.group(1).replace(",", ""))
            buying_power_match = re.search(
                r"buying.power[:\s]*\$?([\d,]+\.?\d*)", raw, re.IGNORECASE
            )
            if buying_power_match:
                account.buying_power = float(buying_power_match.group(1).replace(",", ""))
            cash_match = re.search(r"cash[:\s]*\$?([\d,]+\.?\d*)", raw, re.IGNORECASE)
            if cash_match:
                account.cash = float(cash_match.group(1).replace(",", ""))
            pv_match = re.search(r"portfolio.value[:\s]*\$?([\d,]+\.?\d*)", raw, re.IGNORECASE)
            if pv_match:
                account.portfolio_value = float(pv_match.group(1).replace(",", ""))
            status_match = re.search(r"status[:\s]*(\w+)", raw, re.IGNORECASE)
            if status_match:
                account.status = status_match.group(1)
            return account
        logger.error("get_account_info() returned unexpected response: %r", raw)
        return Account()

    async def get_clock(self) -> MarketClock:
        raw = await self.call_tool("get_clock")
        timestamp = now_eastern()
        logger.debug(
            "get_clock() raw response type=%s keys=%s",
            type(raw).__name__,
            list(raw.keys()) if isinstance(raw, dict) else repr(raw)[:200],
        )
        if isinstance(raw, dict):
            is_open_val = _flex_get(raw, "is_open", "isOpen", "is_market_open", default=False)
            # Handle string booleans like "true"/"false"
            if isinstance(is_open_val, str):
                is_open_val = is_open_val.lower() in ("true", "1", "yes")
            next_open = _flex_get(raw, "next_open", "nextOpen", "next_open_time", default="")
            next_close = _flex_get(raw, "next_close", "nextClose", "next_close_time", default="")
            return MarketClock(
                is_open=bool(is_open_val),
                next_open=str(next_open),
                next_close=str(next_close),
                timestamp=timestamp,
            )
        # Fallback: parse text response for market open/closed status.
        # The Alpaca MCP server returns human-readable text like:
        #   Is Open: Yes
        #   Next Open: 2026-02-12 09:30:00-05:00
        #   Next Close: 2026-02-11 16:00:00-05:00
        if isinstance(raw, str) and raw.strip():
            logger.debug(
                "get_clock() received text instead of JSON — parsing: %s",
                raw[:200],
            )
            text_lower = raw.lower()
            is_open = "is open: yes" in text_lower or "market is currently open" in text_lower
            next_open = ""
            next_close = ""
            open_match = re.search(r"next\s+open:\s*(.+)", raw, re.IGNORECASE)
            if open_match:
                next_open = open_match.group(1).strip()
            close_match = re.search(r"next\s+close:\s*(.+)", raw, re.IGNORECASE)
            if close_match:
                next_close = close_match.group(1).strip()
            return MarketClock(
                is_open=is_open,
                next_open=next_open,
                next_close=next_close,
                timestamp=timestamp,
            )
        logger.error("get_clock() returned unexpected response: %r", raw)
        return MarketClock(timestamp=timestamp)

    async def get_calendar(self, start: str | None = None, end: str | None = None) -> Any:
        """Get the market calendar (trading days and hours).

        Args:
            start: Start date (YYYY-MM-DD). Defaults to today (US/Eastern).
            end: End date (YYYY-MM-DD). Defaults to 30 days from start.
        """
        # Upstream Alpaca MCP renamed the tool's args from
        # ``start_date``/``end_date`` to ``start``/``end`` and added a
        # ``date_type`` knob. Sending the old names emits
        # ``Argument 'start_date' not found in parameter map for
        # LegacyCalendar`` warnings and silently no-ops the call.
        today = today_eastern()
        start_value = start or today.isoformat()
        end_value = end or (today + timedelta(days=30)).isoformat()
        return await self.call_tool("get_calendar", {"start": start_value, "end": end_value})

    async def get_all_positions(self) -> list[Position]:
        # A refusal raises: read as a book, its error text was an empty one,
        # which let every position cap pass and the monitor close trades flat.
        raw = await self.call_tool("get_all_positions", raise_on_error=True)
        logger.debug(
            "get_all_positions() raw response type=%s len=%s",
            type(raw).__name__,
            len(raw) if isinstance(raw, (list, dict)) else repr(raw)[:200],
        )
        # Upstream Alpaca MCP wraps the response as ``{"result": [...]}``
        # (mirrors ``get_calendar`` after that tool's rename). A bare
        # list shape is also accepted as legacy fallback. Without this
        # unwrap, every position appeared as 0 → 100% reconcile drift
        # on every cycle. The "{}" empty-result case (no open
        # positions) returns an empty list.
        items: list[Any] = []
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict):
            wrapped = raw.get("result")
            if isinstance(wrapped, list):
                items = wrapped
            else:
                # Some MCP versions return ``{}`` for "no positions".
                # Treat any non-list ``result`` as empty.
                items = []
        elif isinstance(raw, str) and raw.strip():
            logger.debug("get_all_positions() text response: %s", raw[:200])

        positions: list[Position] = []
        for p in items:
            if not isinstance(p, dict):
                continue
            positions.append(
                Position(
                    symbol=str(_flex_get(p, "symbol", default="")),
                    qty=float(_flex_get(p, "qty", "quantity", default=0) or 0),
                    avg_entry_price=float(
                        _flex_get(p, "avg_entry_price", "avgEntryPrice", default=0) or 0
                    ),
                    current_price=float(
                        _flex_get(p, "current_price", "currentPrice", default=0) or 0
                    ),
                    unrealized_pl=float(
                        _flex_get(
                            p,
                            "unrealized_pl",
                            "unrealizedPl",
                            "unrealized_pnl",
                            default=0,
                        )
                        or 0
                    ),
                    unrealized_plpc=float(
                        _flex_get(
                            p,
                            "unrealized_plpc",
                            "unrealizedPlpc",
                            "unrealized_pnl_pct",
                            default=0,
                        )
                        or 0
                    ),
                )
            )
        return positions

    async def get_stock_snapshot(self, symbols: str) -> Any:
        """Get a comprehensive snapshot for one or more symbols (comma-separated).

        Upstream Alpaca MCP renamed ``symbol_or_symbols`` → ``symbols``
        but the schema still accepts the legacy comma-separated string
        shape (not a list — sending a list 400s with "multiple values
        for single value parameter").
        """
        return await self.call_tool("get_stock_snapshot", {"symbols": symbols})

    async def get_stock_bars(
        self,
        symbol: str,
        days: int = 5,
        timeframe: str = "1Day",
    ) -> Any:
        # Upstream Alpaca MCP renamed ``symbol`` → ``symbols`` (still
        # a string; "Missing required argument: symbols" without rename).
        return await self.call_tool(
            "get_stock_bars",
            {"symbols": symbol, "days": days, "timeframe": timeframe},
        )

    async def get_option_chain(
        self,
        underlying: str,
        *,
        feed: str = "indicative",
        expiration_date_gte: str | None = None,
        expiration_date_lte: str | None = None,
        strike_price_gte: float | None = None,
        strike_price_lte: float | None = None,
        limit: int = 200,
    ) -> Any:
        """Option chain snapshots for ``underlying`` (read-only market data).

        NOTE (verified 2026-07-14): on the free ``indicative`` feed the
        snapshots carry quotes/trades/bars but NO greeks/IV — the ATM
        straddle mid is still present, which is all the expected-move
        computation needs (`quant/expected_move.py`).
        """
        args: dict[str, Any] = {
            "underlying_symbol": underlying,
            "feed": feed,
            "limit": limit,
        }
        if expiration_date_gte:
            args["expiration_date_gte"] = expiration_date_gte
        if expiration_date_lte:
            args["expiration_date_lte"] = expiration_date_lte
        if strike_price_gte is not None:
            args["strike_price_gte"] = strike_price_gte
        if strike_price_lte is not None:
            args["strike_price_lte"] = strike_price_lte
        return await self.call_tool("get_option_chain", args)

    async def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        time_in_force: str = "day",
        *,
        client_order_id: str | None = None,
    ) -> Any:
        # Upstream Alpaca MCP changes this round:
        # * ``quantity`` → ``qty`` (matches Alpaca's REST naming)
        # * ``qty`` schema is ``{anyOf: [string, null]}`` — must send
        #   the quantity as a STRING, not int/float. Numeric values
        #   400 with "Input should be a valid string".
        # * ``order_type`` → ``type``.
        # Render as integer-ish string when whole-shares; full repr
        # otherwise (fractional-share orders carry decimals).
        if float(quantity).is_integer():
            qty_str = str(int(quantity))
        else:
            qty_str = repr(float(quantity))
        order = {
            "symbol": symbol,
            "side": side,
            "qty": qty_str,
            "type": order_type,
            "time_in_force": time_in_force,
        }
        if client_order_id is not None:
            order["client_order_id"] = client_order_id
        return await self.call_tool("place_stock_order", order)

    async def place_stop_order(
        self, symbol: str, quantity: float, stop_price: float, *, client_order_id: str
    ) -> Any:
        """A day sell-stop (it becomes a market order at ``stop_price``)."""
        whole = float(quantity).is_integer()
        return await self.call_tool(
            "place_stock_order",
            {
                "symbol": symbol,
                "side": "sell",
                "qty": str(int(quantity)) if whole else repr(float(quantity)),
                "type": "stop",
                "stop_price": f"{stop_price:.2f}",
                "time_in_force": "day",
                "client_order_id": client_order_id,
            },
        )

    async def list_orders(
        self, *, status: str, symbols: Sequence[str] = ()
    ) -> list[dict[str, Any]]:
        """Orders by status (``open``, ``closed``, ``all``), newest first, at most 500.

        A refusal raises: read as "no orders" it would leave a resting stop
        unnoticed.
        """
        args: dict[str, Any] = {"status": status, "limit": 500}
        if symbols:
            args["symbols"] = ",".join(symbols)
        raw = await self.call_tool("get_orders", args, raise_on_error=True)
        if isinstance(raw, dict):
            raw = raw.get("result", raw)
        if not isinstance(raw, list):
            raise MCPToolError(f"get_orders: expected a list, got {str(raw)[:200]}")
        return [dict(o) for o in raw]

    async def get_order_by_id(self, order_id: str) -> dict[str, Any]:
        """Fetch a single order by id — used for fill confirmation polling."""
        result = await self.call_tool("get_order_by_id", {"order_id": order_id})
        if isinstance(result, dict):
            return result
        return {}

    async def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        """The order sent under our own id; None when Alpaca never got it.

        Any other failure raises: read as "never got it", it would drop an order
        that was placed.
        """
        try:
            found = await self.call_tool(
                "get_order_by_client_id",
                {"client_order_id": client_order_id},
                raise_on_error=True,
            )
        except MCPToolError as exc:
            if "HTTP error 404" in str(exc):
                return None
            raise
        if isinstance(found, dict) and found.get("id"):
            return found
        raise MCPToolError(f"get_order_by_client_id: unexpected answer {str(found)[:200]}")

    async def cancel_order(self, symbol: str, order_id: str) -> dict[str, Any]:
        """Cancel a single open order by id.

        ``symbol`` is accepted for ``Broker``-port parity / logging only —
        Alpaca cancels purely by order id. Used by the position monitor to
        clear a resting order that's blocking an exit with a wash-trade
        rejection (40310000) before it resubmits the market sell.
        """
        result = await self.call_tool("cancel_order_by_id", {"order_id": order_id})
        return result if isinstance(result, dict) else {"result": result}

    async def close_position(self, symbol: str) -> Any:
        # The 2.x server's argument is ``symbol_or_asset_id``; ``symbol`` was
        # refused on every call, silently, until 2026-10-01.
        return await self.call_tool(
            "close_position", {"symbol_or_asset_id": symbol}, raise_on_error=True
        )

    async def close_all_positions(self) -> Any:
        return await self.call_tool(
            "close_all_positions", {"cancel_orders": True}, raise_on_error=True
        )
