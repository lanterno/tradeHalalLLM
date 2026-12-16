"""Intra-cycle stock position monitor — enforces SL/TP between LLM cycles.

The stock cycle runs every 15 minutes. Without a monitor, a stock position
can breach its stop and bleed out for a full quarter-hour before the next
analysis fires. This module fills that gap:

* Polls open stock positions every ``check_interval`` seconds.
* Pulls the latest snapshot from Alpaca (via the same MCP client the
  cycle uses — no extra credentials, no extra rate buckets).
* Closes the position via market order when the latest price crosses
  the recorded SL or TP.
* Honours market hours (no point polling at 4 AM ET) and the global
  kill-switch (the monitor still *closes* — that's reducing risk —
  but doesn't open new positions; that's the executor's job).

Halal note: closes only. The monitor never opens, leverages, or shorts.
A halt or compliance failure means we *exit* the position; we never
hedge it with derivatives.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from halal_trader.core import events
from halal_trader.db.repos import TradeRepo
from halal_trader.domain.ports import Broker
from halal_trader.domain.status import EntryType
from halal_trader.market_hours import is_market_open_local
from halal_trader.trading.bars import bars_to_klines
from halal_trader.trading.bars import extract_last_price as _extract_last_price
from halal_trader.trading.unsettled import settle_buys

if TYPE_CHECKING:
    from halal_trader.core.post_close import CloseRecorders
    from halal_trader.trading.protective_stops import FilledStop, ProtectedBroker

logger = logging.getLogger(__name__)

# Throttle bar-based trend-break checks so a tight monitor loop doesn't
# refetch bars every tick — structural breaks evolve over minutes, not
# seconds. Per-trade timestamp gate in ``_maybe_trend_break_exit``.
_TREND_BREAK_MIN_INTERVAL_S = 300.0

# When a recorded stop sits at/above entry (a bogus stop that would
# instant-trigger), repair it to this fraction below the real entry —
# matches the executor's order-time fallback (_FALLBACK_STOP_PCT).
_BOGUS_STOP_REPAIR_PCT = 0.05


class StockPositionMonitor:
    """Watches open stock trades against their SL / TP between LLM cycles."""

    def __init__(
        self,
        mcp: Broker,
        repo: TradeRepo,
        *,
        check_interval: float = 60.0,
        trailing_stop_activation_pct: float | None = None,
        trailing_stop_distance_pct: float = 0.005,
        reactor_trailing_stop_distance_pct: float = 0.08,
        trend_break_enabled: bool = True,
        trend_break_ma_period: int = 20,
        trend_break_timeframe: str = "1Hour",
        close_recorders: CloseRecorders | None = None,
        notifier: Any = None,
        on_tick: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        stops: ProtectedBroker | None = None,
    ) -> None:
        self._mcp = mcp
        # Keeps a stop resting at the broker under every open trade
        # (trading/protective_stops.py). None in tests that don't need it.
        self._stops = stops
        # Called after every completed tick (market open or not) so liveness
        # is visible outside the process; a tick that raises does not call
        # it, which is what makes a crash-looping monitor show up as stale.
        self._on_tick = on_tick
        self._repo = repo
        self._check_interval = check_interval
        self._trailing_activation_pct = trailing_stop_activation_pct
        self._trailing_distance_pct = trailing_stop_distance_pct
        # Trend-break exit (reactor positions only) — see
        # ``_maybe_trend_break_exit``.
        self._trend_break_enabled = trend_break_enabled
        self._trend_break_ma_period = trend_break_ma_period
        self._trend_break_timeframe = trend_break_timeframe
        # Per-trade-id last trend-break check timestamp (monotonic).
        self._last_trend_check: dict[int, float] = {}
        # Reactor (news-momentum) positions are locked from LLM exits, so
        # the trailing stop is their main exit. It's WIDE (~8%) and
        # activates immediately (no activation gate) so a winner runs but
        # is never left unprotected — the "slow out" half of the strategy.
        self._reactor_trailing_distance_pct = reactor_trailing_stop_distance_pct
        # Optional post-close fan-out (core.post_close.record_close).
        self._close_recorders = close_recorders
        # Optional Telegram notifier — fires `notify_sl_tp` on each
        # SL/TP exit.
        self._notifier = notifier
        self._running = False
        # Per-trade-id high water mark for trailing-stop ratchet.
        self._high_water: dict[int, float] = {}

    async def run(self) -> None:
        """Supervisor entry point — runs the SL/TP loop until cancelled."""
        self._running = True
        logger.info("Stock position monitor started (check every %.0fs)", self._check_interval)
        try:
            await self._run_loop()
        finally:
            self._running = False

    async def stop(self) -> None:
        """Ask :meth:`run` to exit; the scheduler cancels its task."""
        self._running = False
        logger.info("Stock position monitor stopped")

    async def _run_loop(self) -> None:
        while self._running:
            try:
                if not is_market_open_local():
                    await self._tick_done({"market_open": False})
                    # Sleep longer outside hours so we're not spinning a
                    # tight loop overnight; one minute is plenty for the
                    # 9:30 ET re-open detection.
                    await asyncio.sleep(60)
                    continue

                trades = await self._repo.get_open_trades()
                if await settle_buys(self._mcp, self._repo, trades):
                    trades = await self._repo.get_open_trades()
                open_trades, unprotected = await self._sync_stops(trades)
                failed = 0
                for trade in open_trades:
                    if not trade.stop_loss and not trade.target_price:
                        continue
                    # One trade that fails to check must not leave every
                    # trade after it without its stop for the whole tick.
                    try:
                        price = await self._latest_price(trade.symbol)
                        if price is None:
                            continue
                        await self._check_trade(trade, price)
                    except Exception as e:  # noqa: BLE001 — checked again on the next tick
                        failed += 1
                        logger.warning("Stock monitor check failed for %s: %r", trade.symbol, e)
                await self._tick_done(
                    {
                        "market_open": True,
                        "open_trades": len(open_trades),
                        "failed": failed,
                        "unprotected": unprotected,
                    }
                )
            except asyncio.CancelledError:
                break
            except Exception as e:  # noqa: BLE001 — never let monitor crash the bot
                logger.warning("Stock monitor loop error: %r", e)

            try:
                await asyncio.sleep(self._check_interval)
            except asyncio.CancelledError:
                break

    async def _sync_stops(self, trades: list[Any]) -> tuple[list[Any], list[str]]:
        """Bring the resting stops in line and book those that filled.

        Returns the trades still open, and the symbols with no resting stop. A
        failure leaves the stops to this monitor for the tick, as before.
        """
        if self._stops is None:
            return trades, []
        try:
            synced = await self._stops.sync(trades)
        except Exception as e:  # noqa: BLE001 -- tried again on the next tick
            logger.warning("Resting stops not synced: %r", e)
            return trades, sorted({t.symbol for t in trades})
        still_open = []
        for trade in trades:
            if (stop := synced.filled.get(trade.id)) is not None:
                await self._book_filled_stop(trade, stop)
            else:
                still_open.append(trade)
        return still_open, synced.unprotected

    async def book_filled_stops(self) -> None:
        """Book stops that filled since the last tick (before the end-of-day close,
        which would otherwise record those trades as sold at their entry price)."""
        await self._sync_stops(await self._repo.get_open_trades())

    async def _book_filled_stop(self, trade: Any, stop: FilledStop) -> None:
        await self._book_exit(
            trade,
            stop.price,
            "stop_loss",
            {"id": stop.order_id},
            datetime.now(UTC),
            stop.quantity,
        )

    async def _tick_done(self, detail: dict[str, Any]) -> None:
        if self._on_tick is None:
            return
        try:
            await self._on_tick(detail)
        except Exception as exc:  # noqa: BLE001 -- liveness reporting must not stop exits
            logger.debug("monitor on_tick failed: %r", exc)

    async def _latest_price(self, symbol: str) -> float | None:
        """Pull the latest snapshot price for ``symbol``, or None on failure."""
        try:
            snap = await self._mcp.get_stock_snapshot(symbol)
        except Exception as e:  # noqa: BLE001 — retried on the next pass
            logger.debug("Snapshot fetch failed for %s: %r", symbol, e)
            return None
        return _extract_last_price(snap, symbol)

    async def _check_trade(self, trade: Any, price: float) -> None:
        """Close the trade if SL/TP/trend-break triggered, else trail."""
        if trade.stop_loss is not None and price <= trade.stop_loss:
            # The stop would trigger now. Distinguish a real stop hit from a
            # BOGUS stop that would instant-trigger: a bogus stop sits ABOVE
            # entry AND the price never rose to reach it (high-water below
            # it) — i.e. it was recorded above the actual fill at entry (the
            # executor clamps LLM stops at order time, but a fresh market
            # order reports filled_price late, so a stop between the estimate
            # and a lower fill slips through — observed 2026-06-18: INTU
            # filled 263.03 with stop 264.04). Repair that. A trailing stop a
            # winner ratcheted ABOVE entry then fell back to has high-water
            # >= stop and is a legitimate exit, NOT bogus — never repair it.
            entry = trade.filled_price or trade.price
            high_water = self._known_high(trade, entry or 0.0)
            if entry and trade.stop_loss > entry and high_water < trade.stop_loss:
                fixed = round(entry * (1 - _BOGUS_STOP_REPAIR_PCT), 2)
                logger.warning(
                    "%s: repairing bogus stop_loss %.2f (> entry %.2f, never reached; "
                    "price %.2f) → %.2f",
                    trade.symbol,
                    trade.stop_loss,
                    entry,
                    price,
                    fixed,
                )
                try:
                    await self._repo.update_stock_trade_stop_loss(trade.id, fixed)
                except Exception as e:  # noqa: BLE001 — best-effort; use fixed value regardless
                    logger.debug("stop-loss repair DB update failed for %s: %r", trade.symbol, e)
                trade.stop_loss = fixed
                # Not an exit — the repaired stop now sits below price; fall
                # through so the trailing stop can manage from here.
            else:
                await self._exit(trade, price, "stop_loss")
                return
        if trade.target_price is not None and price >= trade.target_price:
            await self._exit(trade, price, "take_profit")
            return
        if await self._maybe_trend_break_exit(trade, price):
            return
        await self._update_trailing_stop(trade, price)

    def _known_high(self, trade: Any, entry: float) -> float:
        """Highest price seen since entry: this process's memory, else the
        value persisted with the trade (survives restarts), else entry."""
        if trade.id not in self._high_water:
            persisted = getattr(trade, "high_water_price", None)
            self._high_water[trade.id] = max(float(persisted or 0.0), entry)
        return self._high_water[trade.id]

    async def _maybe_trend_break_exit(self, trade: Any, price: float) -> bool:
        """Exit a *winning* reactor position on a structural trend break.

        The wide trailing stop alone gives back ~8% before exiting; this
        locks in gains sooner when the price structure actually reverses
        — defined as the latest price closing below an SMA of recent
        bars. Scoped to reactor-momentum positions (the slow-out ones)
        and only when already in profit, so a fresh entry dipping below
        its MA on noise isn't force-closed (the hard stop covers losers).

        Returns True when it closed the position. Best-effort: any bar /
        broker failure returns False so the trailing stop still governs.
        """
        if not self._trend_break_enabled:
            return False
        if str(getattr(trade, "entry_type", "") or "") != EntryType.REACTOR_MOMENTUM:
            return False
        entry = trade.filled_price or trade.price
        if not entry or price <= entry:
            return False  # only lock in winners; losers ride the hard stop

        import time as _t

        now = _t.monotonic()
        # None, not 0.0, for "never checked": monotonic time counts from
        # host boot, so on a freshly booted machine `now - 0.0` is below the
        # interval and the first check of every trade was silently skipped.
        last = self._last_trend_check.get(trade.id)
        if last is not None and (now - last) < _TREND_BREAK_MIN_INTERVAL_S:
            return False
        self._last_trend_check[trade.id] = now

        ma = await self._trend_reference(trade.symbol)
        if ma is None or price >= ma:
            return False
        logger.info(
            "Trend-break exit on %s: price %.2f < SMA%d %.2f (entry %.2f)",
            trade.symbol,
            price,
            self._trend_break_ma_period,
            ma,
            entry,
        )
        await self._exit(trade, price, "trend_break")
        return True

    async def _trend_reference(self, symbol: str) -> float | None:
        """SMA of the last ``ma_period`` closes, or None if unavailable."""
        try:
            raw = await self._mcp.get_stock_bars(
                symbol,
                days=max(self._trend_break_ma_period, 5),
                timeframe=self._trend_break_timeframe,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("trend-break bars fetch failed for %s: %r", symbol, exc)
            return None
        klines = bars_to_klines(raw)
        closes = [float(k.close) for k in klines if getattr(k, "close", None)]
        if len(closes) < self._trend_break_ma_period:
            return None
        window = closes[-self._trend_break_ma_period :]
        return sum(window) / len(window)

    async def _update_trailing_stop(self, trade: Any, price: float) -> None:
        """Ratchet the SL up as the position runs.

        Reactor-momentum positions trail wide (~8%) and activate
        immediately — the trailing stop is their only rule-based exit
        (the LLM is locked out). Ordinary cycle positions keep the
        opt-in activation gate + tighter distance.
        """
        is_reactor = str(getattr(trade, "entry_type", "") or "") == EntryType.REACTOR_MOMENTUM
        if is_reactor:
            distance_pct = self._reactor_trailing_distance_pct
            activation_pct = 0.0  # trail from the first tick in profit
        else:
            if self._trailing_activation_pct is None:
                return
            distance_pct = self._trailing_distance_pct
            activation_pct = self._trailing_activation_pct

        entry = trade.filled_price or trade.price
        if not entry:
            return
        gain = (price - entry) / entry
        if gain < activation_pct:
            return
        prior_high = self._known_high(trade, entry)
        if price > prior_high:
            self._high_water[trade.id] = price
        new_stop = self._high_water[trade.id] * (1 - distance_pct)
        if trade.stop_loss is None or new_stop > trade.stop_loss:
            await self._repo.update_stock_trade_stop_loss(
                trade.id, new_stop, high_water=self._high_water[trade.id]
            )
            logger.info(
                "Trailing stop on %s: SL %.2f → %.2f (high %.2f, price %.2f)",
                trade.symbol,
                trade.stop_loss or 0.0,
                new_stop,
                self._high_water[trade.id],
                price,
            )

    async def _held_long_qty(self, symbol: str) -> float | None:
        """Broker's current LONG quantity for ``symbol``.

        Returns ``None`` when the broker lookup fails — the caller must then
        SKIP the tick and retry, because selling blind risks opening a short.
        A flat or *short* position is reported as ``0.0`` (shorts clamped up)
        so the caller never sells into a short. Mirrors
        ``executor._fetch_position_qty`` but with the failure-vs-flat
        distinction the monitor's hot path needs.
        """
        try:
            positions = await self._mcp.get_all_positions()
        except Exception as e:  # noqa: BLE001 — broker flake → skip, don't sell blind
            logger.warning("get_all_positions failed during %s exit lookup: %r", symbol, e)
            return None
        wanted = symbol.upper()
        for pos in positions:
            if str(getattr(pos, "symbol", "")).upper() == wanted:
                try:
                    return max(0.0, float(getattr(pos, "qty", 0) or 0))
                except TypeError, ValueError:
                    return 0.0
        return 0.0

    async def _place_exit_order(
        self, trade: Any, reason: str, quantity: float
    ) -> dict[str, Any] | None:
        """Submit the market sell that flattens ``trade``.

        ``quantity`` is the broker-verified sell size (clamped to the held
        long qty by the caller) — NOT ``trade.quantity``, which is the
        originally *requested* size and can exceed the held shares on a
        partial fill, opening a short.

        Returns the raw MCP result as a dict, or ``None`` if the call raised
        (already logged). Non-dict MCP shapes are wrapped so callers can probe
        ``.get("error")`` uniformly.
        """
        try:
            result = await self._mcp.place_order(
                symbol=trade.symbol,
                side="sell",
                quantity=quantity,
                order_type="market",
                time_in_force="day",
            )
        except Exception as e:  # noqa: BLE001 — retried on the next pass
            logger.warning("Stock exit failed for %s (%s): %r", trade.symbol, reason, e)
            return None
        return result if isinstance(result, dict) else {"_raw": result}

    @staticmethod
    def _wash_trade_conflict_id(result: dict[str, Any]) -> str | None:
        """Extract the resting-order id from an Alpaca wash-trade rejection.

        A market sell is rejected with code 40310000 ("potential wash trade
        detected") when an order on the same symbol is already resting (e.g. a
        leftover protective stop). The rejection carries that order's id in
        ``error.detail.existing_order_id`` — return it so the caller can cancel
        the blocker and retry, instead of re-submitting the same doomed sell on
        every monitor tick.
        """
        err = result.get("error")
        if not isinstance(err, dict):
            return None
        detail = err.get("detail")
        if not isinstance(detail, dict) or detail.get("code") != 40310000:
            return None
        oid = detail.get("existing_order_id")
        return str(oid) if oid else None

    async def _record_exit_sell(
        self,
        trade: Any,
        price: float,
        reason: str,
        result: dict[str, Any],
        submitted_at: datetime,
        sell_qty: float,
    ) -> None:
        """Record the monitor's executed market sell as its own SELL Trade row.

        The LLM-sell path records a SELL row AND closes the BUY; the monitor
        historically only closed the BUY, so the signed buy-minus-sell ledger
        that ``core/reconcile.py`` aggregates phantom-counted every monitor
        exit as a still-held position (the chronic ~100% stock drift).
        Mirror the EOD synthetic-SELL contract (executor ``close_all``):

        * ``status='filled'`` explicitly — the ``record_trade`` default
          ``'pending'`` is in reconcile's non-executed skip set (the fix would
          be a silent no-op) and would later be flipped ``rejected`` by the
          fix-orphans backfiller.
        * ``sell_qty`` is the quantity ACTUALLY sold at the broker (the
          held-clamped size), so the recorded SELL equals the executed
          fill — on a partial fill this pairs against the BUY's held shares
          and any residual surfaces honestly as reconcile drift, rather than
          fabricating an offset for shares we never sold.
        * ``entry_type='monitor_exit'`` tags the row for audit queries.

        Forward-only by design: historical monitor exits must NOT be
        backfilled — past drift was already compensated by applied
        RECONCILE-ADJ rows, and a backfill would double-correct.

        Best-effort: the position is already closed at the broker and in the
        DB by the time this runs, so a ledger-write failure must not break
        the exit flow (notifier / post-close still follow).
        """
        from halal_trader.trading.executor import extract_order_id

        qty = float(sell_qty or 0)
        if qty <= 0:
            return
        try:
            await self._repo.record_trade(
                symbol=trade.symbol,
                side="sell",
                quantity=qty,
                price=price,
                order_id=extract_order_id(result),
                status="filled",
                llm_reasoning=f"monitor exit ({reason})",
                submitted_at=submitted_at,
                filled_at=datetime.now(UTC),
                filled_price=price,
                filled_quantity=qty,
                entry_type="monitor_exit",
            )
        except Exception as e:  # noqa: BLE001 — ledger row is best-effort
            logger.warning(
                "Failed to record monitor-exit SELL row for %s (%s): %r",
                trade.symbol,
                reason,
                e,
            )

    async def _exit(self, trade: Any, price: float, reason: str) -> None:
        """Submit a market sell to close the position; record exit on success."""
        submitted_at = datetime.now(UTC)

        # Halal guard — never sell more than the broker actually holds long.
        # The monitor's SL/TP hot path bypasses the executor, so the
        # executor's short-clamp doesn't protect it: on a partial-fill BUY
        # the DB row's requested ``quantity`` exceeds the held shares, and
        # selling the requested qty would open a SHORT on the paper margin
        # account (exactly the AMAT/AMD/QCOM incident that forced the halt).
        held = await self._held_long_qty(trade.symbol)
        if held is None:
            return  # broker lookup flaked — skip this tick, retry the next one
        sell_qty = min(float(trade.quantity or 0.0), held)
        if sell_qty <= 0 and self._stops is not None:
            # The resting stop may have sold it since this tick began.
            if (stop := await self._stops.filled_stop(trade)) is not None:
                await self._book_filled_stop(trade, stop)
                return
        if sell_qty <= 0:
            # Broker holds nothing long (flat, or already short). A sell here
            # would OPEN a short. Close the stale DB row so the monitor stops
            # re-firing on it every tick, but record NO SELL row — we moved no
            # shares, so a fabricated fill would mis-state the ledger; a real
            # BUY/broker mismatch correctly surfaces as a reconcile drift alert.
            logger.warning(
                "%s exit (%s): broker holds 0 long — closing stale DB row, no order placed",
                trade.symbol,
                reason,
            )
            await self._repo.close_trade(
                trade.id, exit_price=price, exit_reason="balance_exhausted"
            )
            self._high_water.pop(trade.id, None)
            self._last_trend_check.pop(trade.id, None)
            return
        if sell_qty < float(trade.quantity or 0.0):
            logger.info(
                "%s exit clamped: requested %g but only %g held long — selling held "
                "qty to avoid opening a short",
                trade.symbol,
                float(trade.quantity or 0.0),
                sell_qty,
            )

        result = await self._place_exit_order(trade, reason, sell_qty)
        if result is None:
            return

        # The MCP shape varies; treat anything truthy with a non-error as success.
        if result.get("error"):
            # Wash-trade rejection: a resting order on this symbol is blocking
            # the sell. Cancel that order and retry ONCE — otherwise the monitor
            # loops a bare market sell every tick forever (seen re-submitting
            # every ~30 s against a leftover stop). Other rejections just abort.
            conflict_id = self._wash_trade_conflict_id(result)
            if conflict_id is None:
                logger.warning("Alpaca rejected exit for %s: %s", trade.symbol, result.get("error"))
                return
            logger.warning(
                "Exit on %s blocked by wash trade vs order %s — cancelling it and retrying",
                trade.symbol,
                conflict_id,
            )
            try:
                await self._mcp.cancel_order(trade.symbol, conflict_id)
            except Exception as e:  # noqa: BLE001
                logger.warning("cancel_order(%s) failed for %s: %r", conflict_id, trade.symbol, e)
                return
            result = await self._place_exit_order(trade, reason, sell_qty)
            if result is None:
                return
            if result.get("error"):
                logger.warning(
                    "Exit retry after wash-trade cancel still rejected for %s: %s",
                    trade.symbol,
                    result.get("error"),
                )
                return

        await self._book_exit(trade, price, reason, result, submitted_at, sell_qty)

    async def _book_exit(
        self,
        trade: Any,
        price: float,
        reason: str,
        result: dict[str, Any],
        submitted_at: datetime,
        sell_qty: float,
    ) -> None:
        """Record an executed exit: the trade closed, its SELL row, the alerts."""
        await self._repo.close_trade(trade.id, exit_price=price, exit_reason=reason)
        # Ledger consistency: record the executed sell as its own SELL row so
        # the reconcile signed sum nets this position to zero (close_trade
        # alone leaves the BUY phantom-counting against the broker). Runs
        # AFTER close_trade so a ledger failure can never leave the position
        # un-closed and re-selling every tick. The post-close
        # hooks below stay keyed on the BUY id — the SELL row is ledger-only.
        await self._record_exit_sell(trade, price, reason, result, submitted_at, sell_qty)
        self._high_water.pop(trade.id, None)
        self._last_trend_check.pop(trade.id, None)
        logger.info(
            "Closed %s on %s at %.2f",
            trade.symbol,
            reason,
            price,
            extra={
                "event": {
                    "stop_loss": events.TRADE_EXIT_SL,
                    "take_profit": events.TRADE_EXIT_TP,
                }.get(reason, events.TRADE_EXIT_OTHER),
                "symbol": trade.symbol,
                "exit_reason": reason,
            },
        )

        if self._notifier and getattr(self._notifier, "enabled", False):
            try:
                entry_price = trade.filled_price or trade.price or 0.0
                pnl = (price - entry_price) * (trade.quantity or 0.0)
                await self._notifier.notify_sl_tp(
                    symbol=trade.symbol,
                    exit_reason=reason,
                    entry_price=float(entry_price),
                    exit_price=float(price),
                    pnl=float(pnl),
                    quantity=float(trade.quantity or 0.0),
                    market="stocks",
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("notify_sl_tp failed for %s: %r", trade.symbol, e)

        if self._close_recorders is not None:
            try:
                from halal_trader.core.post_close import (
                    CloseEvent,
                    record_close,
                )

                entry = trade.filled_price or trade.price or 0.0
                return_pct = (price - entry) / entry if entry else 0.0
                pnl_usd = (price - entry) * (trade.filled_quantity or trade.quantity or 0)
                hold_seconds = 0
                if trade.timestamp:
                    now_ts = datetime.now(UTC)
                    ts = (
                        trade.timestamp
                        if trade.timestamp.tzinfo
                        else trade.timestamp.replace(tzinfo=UTC)
                    )
                    hold_seconds = max(0, int((now_ts - ts).total_seconds()))

                await record_close(
                    CloseEvent(
                        trade_id=str(trade.id),
                        symbol=trade.symbol,
                        side=trade.side,
                        entry_price=entry,
                        exit_price=price,
                        exit_reason=reason,
                        realized_pnl_usd=pnl_usd,
                        return_pct=return_pct,
                        quantity=trade.filled_quantity or trade.quantity or 0,
                        hold_seconds=hold_seconds,
                        reasoning=trade.llm_reasoning or "",
                    ),
                    self._close_recorders,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("stocks post-close recorder failed: %r", e)


__all__ = ["StockPositionMonitor", "_extract_last_price"]
