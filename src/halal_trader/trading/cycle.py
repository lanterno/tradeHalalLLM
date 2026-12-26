"""Intraday trading cycle — gathers market data, analyzes, and executes."""

import asyncio
import logging
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from halal_trader.core.cycle import BaseCycleService
from halal_trader.domain.ports import Broker, ComplianceScreener
from halal_trader.market_hours import (
    MARKET_TZ,
    effective_close_time,
    is_market_open_local,
    now_eastern,
    trading_days_back,
)
from halal_trader.portfolio.core_account import configured_day_trader
from halal_trader.research.intraday_entry import BENCHMARK
from halal_trader.trading.executor import TradeExecutor
from halal_trader.trading.portfolio import PortfolioTracker
from halal_trader.trading.self_improve import OBSERVATION_DAYS, observation_kind
from halal_trader.trading.strategy import TradingStrategy
from halal_trader.trading.tape import Tape, TapeReader, from_daily

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

    from halal_trader.core.drawdown import Drawdown
    from halal_trader.core.safeguards import LiveModeChecker
    from halal_trader.notifications.telegram import AlertSink

logger = logging.getLogger(__name__)

# Maximum number of symbols to fetch market data for per cycle.
_MAX_SYMBOLS_PER_CYCLE = 20

# Daily-bar lookback for the per-symbol market-data sweep. The indicator
# stack (RSI-14, MACD-26/9, BB-20, ATR-14, EMA-21) and the ML snapshot
# writer both require >=30 klines; the prior 5-day window yielded only
# ~3 trading-day bars, so EVERY snapshot was skipped and the risk/regime
# indicators ran on near-empty input. 60 calendar days ≈ 42 trading days,
# comfortably clearing the 30-bar floor in a single Alpaca call per symbol.
_BARS_LOOKBACK_DAYS = 60

_TAPE_TIMEOUT_S = 60


def _day_of(at: datetime) -> date:
    """The New York date of a database time (UTC, with or without its zone)."""
    return (at if at.tzinfo else at.replace(tzinfo=UTC)).astimezone(MARKET_TZ).date()


class TradingCycleService(BaseCycleService):
    """Runs a single intraday trading cycle: gather data, analyze, execute.

    Extracted from the scheduler so the cycle logic is independently testable
    and the scheduler stays a thin scheduling layer.
    """

    def __init__(
        self,
        broker: Broker,
        screener: ComplianceScreener,
        strategy: TradingStrategy,
        executor: TradeExecutor,
        portfolio: PortfolioTracker,
        catalyst_feed: Any = None,
        alerts: AlertSink | None = None,
        engine: AsyncEngine | None = None,
        live_mode_checker: LiveModeChecker | None = None,
        timeframe_analyzer: Any = None,
        notifier: Any = None,
        analytics: Any = None,
        self_review: Any = None,
        news_collector: Any = None,
        tape_reader: TapeReader | None = None,
    ) -> None:
        super().__init__(alerts=alerts, engine=engine)
        self._live_mode_checker = live_mode_checker
        self._broker = broker
        self._screener = screener
        self._strategy = strategy
        self._executor = executor
        self._portfolio = portfolio
        # The risk engine's verdict from the most recent cycle that computed
        # one (None = not halted). The news reactor enters between cycles and
        # reads this, so a cycle-level risk halt also stops reactor entries.
        self.last_risk_halt: str | None = None
        # The latest portfolio risk read, for the dashboard. The web is a
        # separate process, so the scheduler publishes this in the cycle
        # heartbeat's detail (core/heartbeat.py) rather than in memory.
        self.last_risk_snapshot: dict[str, Any] | None = None
        # Optional StockCatalystFeed — gives the LLM live news,
        # earnings, insider activity. Cycle proceeds normally if absent.
        self._catalyst_feed = catalyst_feed
        # Optional multi-timeframe analyzer — pulls hourly/daily/weekly
        # bars and surfaces a trend-alignment score per symbol.
        self._timeframes = timeframe_analyzer
        # Optional Telegram notifier — fires `notify_trade` on filled
        # buys/sells so the operator gets a Telegram alert per fill.
        self._notifier = notifier
        # Rolling-window performance summary + active self-improve
        # adjustments. The analytics impl just needs ``compute_stats`` +
        # ``format_for_prompt`` (``portfolio.analytics.PerformanceAnalytics``
        # satisfies);
        # ``self_review`` just needs ``format_adjustments_for_prompt()``.
        # Both default to None — stage emits an empty block.
        self._analytics = analytics
        self._self_review = self_review
        # Stocks-side equities news source — Yahoo Finance search
        # endpoint (see :mod:`sentiment.stocks_news`). When None the
        # ``FetchStockNewsStage`` is a no-op and ``state.news_text``
        # stays empty.
        self._news_collector = news_collector
        # The whole market's tape, 16 minutes late (trading/tape.py). Without a
        # reader the prompt says today's open, range and volume are not known.
        self._tape_reader = tape_reader

    async def _pre_cycle_checks(self) -> bool:
        now = now_eastern()
        logger.info(
            "=== TRADING CYCLE === (current time: %s ET)", now.strftime("%Y-%m-%d %H:%M:%S")
        )

        if not is_market_open_local():
            logger.info("Market is closed (local check), skipping trading cycle")
            return False

        clock = await self._broker.get_clock()
        logger.info(
            "Market clock: is_open=%s next_open='%s' next_close='%s'",
            clock.is_open,
            clock.next_open,
            clock.next_close,
        )
        if not clock.is_open:
            logger.info("Market is closed (broker API), skipping trading cycle")
            return False

        return True

    async def _should_halt(self) -> bool:
        if await self._portfolio.should_halt_trading():
            logger.warning("Daily loss limit reached — halting trades")
            return True
        return False

    async def _post_cycle(self) -> None:
        """After the orders: reconcile (cheap), then read what the next look needs."""
        if self._engine is not None:
            await self._reconcile(self._engine)
        if self._tape_reader is not None:
            try:
                async with asyncio.timeout(_TAPE_TIMEOUT_S):
                    await self._tape_reader.prepare()
            except Exception as exc:  # noqa: BLE001 — the next look reads it itself
                logger.warning("The usual volume was not read ahead: %r", exc)

    async def _reconcile(self, engine: AsyncEngine) -> None:
        try:
            from halal_trader.core.reconcile import reconcile_stocks

            await reconcile_stocks(
                engine=engine,
                broker=self._broker,
                alerts=self._alerts,
            )
        except Exception as exc:  # noqa: BLE001 — the cycle is done; the next one reconciles again
            logger.warning("Stock reconcile failed: %r", exc)

    async def _read_risk_level(self) -> int | None:
        """The risk meter's level for this cycle, which each buy records.

        The cycle doesn't apply the level yet (HAL-14): it only records it.
        """
        if self._engine is None:
            return None
        from halal_trader.core.risk_meter import get_status

        try:
            return (await get_status(self._engine)).level
        except Exception as e:  # noqa: BLE001 -- the buy is recorded without its level
            logger.warning("Risk meter unreadable: %r", e)
            return None

    async def _read_drawdown(self, equity: float) -> Drawdown | None:
        """The drawdown breaker at this equity, alerting when it trips now.

        Raises when it can't be read: the cycle fails and alerts, and buys nothing.
        """
        if self._engine is None:
            return None
        from halal_trader.config import get_settings
        from halal_trader.core import drawdown, events

        state, tripped_now = await drawdown.check(
            self._engine,
            configured_day_trader(),
            equity=equity,
            max_drawdown_pct=get_settings().stocks.max_drawdown_pct,
        )
        if tripped_now and self._alerts is not None:
            await self._alerts.notify(
                events.DRAWDOWN_TRIPPED,
                f"The day trader stopped buying: {state.reason}. Exits still run. "
                "`halal-trader resume` lets it buy again.",
            )
        return state

    async def _run_cycle_impl(self) -> None:
        self._executor.risk_level = await self._read_risk_level()
        account = await self._broker.get_account_info()

        if self._live_mode_checker is not None and self._live_mode_checker.active:
            safe = await self._live_mode_checker.assert_safe(
                account_balance=account.effective_equity,
                cash=account.cash,
                engine=self._engine,
                alerts=self._alerts,
            )
            if not safe:
                logger.error("Stock live-mode safeguard tripped — refusing to trade.")
                return

        drawdown = await self._read_drawdown(account.effective_equity)
        if drawdown is not None and drawdown.tripped:
            # The reactor reads this between cycles and stops too.
            self.last_risk_halt = f"Drawdown breaker: {drawdown.reason}"
            logger.warning("No new trades until resumed. %s", self.last_risk_halt)
            return

        positions = await self._broker.get_all_positions()

        if not positions and self._buys_locked(now_eastern()):
            # Every buy would be refused and there is nothing to sell: no answer
            # could do anything, so it is not paid for.
            logger.info("Nothing held and new buys are refused until the close: no LLM call")
            return

        halal_symbols = await self._screener.get_halal_symbols()
        if not halal_symbols:
            logger.warning("No halal symbols available, skipping cycle")
            return

        snapshots, bars = await self._fetch_market_data(halal_symbols)
        today_pnl = await self._portfolio.get_current_pnl()

        now = now_eastern()
        tape = await self._read_tape(halal_symbols[:_MAX_SYMBOLS_PER_CYCLE], bars, now)
        try:
            snapshots[BENCHMARK] = await self._broker.get_stock_snapshot(BENCHMARK)
        except Exception as e:  # noqa: BLE001 — shown as not known
            logger.warning("Failed to get snapshot for %s: %r", BENCHMARK, e)

        # ── Drive a single CycleState through the stage list ──
        from halal_trader.core.cycle_pipeline import CycleState, run_stages
        from halal_trader.core.cycle_stages import (
            BuildActiveAdjustmentsStage,
            BuildCatalystsStage,
            BuildPerformanceStage,
            BuildStockRiskStage,
            BuildTimeframeStage,
            FetchStockNewsStage,
        )

        state = CycleState(
            account=account,
            halal_pairs=halal_symbols[:_MAX_SYMBOLS_PER_CYCLE],
            open_positions=positions,
            today_pnl=today_pnl,
            snapshots=snapshots,
            bars=bars,
        )
        await run_stages(
            state,
            [
                BuildStockRiskStage(equity_peak=drawdown.peak if drawdown else 0.0),
                BuildTimeframeStage(self._timeframes),
                BuildCatalystsStage(self._catalyst_feed),
                # 7-day lookback — stocks cycle is daily-ish (15min cron,
                # but trades close intraday).
                BuildPerformanceStage(self._analytics, lookback_days=7),
                BuildActiveAdjustmentsStage(self._self_review),
                # Equities news pull (Yahoo Finance) — 15-min cadence
                # absorbs the per-symbol HTTP latency. Cached for the
                # same TTL inside the collector.
                FetchStockNewsStage(self._news_collector),
            ],
            stop_on_halt=True,
        )
        rs = state.risk_state
        if rs is not None:
            self.last_risk_snapshot = {
                "portfolio_heat_pct": getattr(rs, "portfolio_heat_pct", None),
                "drawdown_pct": getattr(rs, "drawdown_pct", None),
                "avg_correlation": getattr(rs, "avg_correlation", None),
                "is_halted": bool(getattr(rs, "is_halted", False)),
                "halt_reason": getattr(rs, "halt_reason", "") or "",
                "summary": state.risk_text,
            }
        self.last_risk_halt = (
            str(getattr(rs, "halt_reason", "") or "unspecified") if state.halt else None
        )
        if state.halt and rs is None:
            # The engine failed: the last look's figures say nothing about this one.
            self.last_risk_halt = "the risk engine failed"
            self.last_risk_snapshot = {"is_halted": True, "halt_reason": self.last_risk_halt}
            if self._alerts is not None:
                await self._alerts.notify(
                    "stock.risk_engine.failed",
                    "The day trader's risk engine failed, so this look bought nothing and asked "
                    "no model. Stops and the closing sale still run. The error is in the log.",
                )
        if state.halt:
            logger.warning("Stocks risk engine halt: %s", self.last_risk_halt)
            return

        # Surface recent exits + their hard buy-gate status to the LLM
        # so it stops proposing mechanically-blocked re-buys (observed
        # 2026-07-02: ADBE/INTU proposed and auto-rejected on consecutive
        # cycles). Empty / failing fetch degrades to the default
        # "no recent closes" string — never aborts the cycle.
        recent_closed_text = "No closed trades in the last two hours."
        slippage_text = "No slippage data yet."
        learnings_text = "No prior observations yet."
        # Per-symbol "minutes since open" so the LLM can pick SELL
        # candidates intelligently — without this, every cycle
        # blindly proposes selling the freshest position and gets
        # rejected by the min-hold gate (observed 2026-05-22
        # cycles 11:15, 11:30, 11:45, 12:30 — all wasted cycles).
        holding_minutes_by_symbol: dict[str, float] = {}
        try:
            from halal_trader.db.repos import RepoBundle
            from halal_trader.trading.strategy import (
                _format_learnings,
                _format_recent_closed,
                _format_slippage,
                gated_buy_symbols,
            )

            repos = RepoBundle.from_engine(self._engine) if self._engine else None
            if repos is not None:
                # Fetch the FULL gate horizon (stop-loss re-entry is the
                # longest window), not just 60 min — otherwise a symbol
                # in minutes 61-120 of its re-entry gate vanishes from
                # the prompt while the executor still rejects it.
                close_cd = int(getattr(self._executor, "_recent_close_cooldown_minutes", 30))
                reentry_cd = int(
                    getattr(self._executor, "_stop_loss_reentry_cooldown_minutes", 120)
                )
                rows = await repos.trades.get_recently_closed(minutes=max(60, close_cd, reentry_cd))
                recent_closed_text = _format_recent_closed(
                    rows,
                    close_cooldown_min=close_cd,
                    reentry_cooldown_min=reentry_cd,
                )
                # Drop gated symbols from the buy universe shown to the
                # LLM — three wording escalations later (2026-07-02
                # 10:15 cycle) the model still proposed flagged symbols,
                # so they simply can't be presented as buyable. Held
                # symbols stay visible for position management; the
                # executor gates remain authoritative either way.
                gated = gated_buy_symbols(
                    rows,
                    close_cooldown_min=close_cd,
                    reentry_cooldown_min=reentry_cd,
                )
                held = {p.symbol.upper() for p in positions}
                droppable = (gated - held) & {s.upper() for s in halal_symbols}
                if droppable:
                    halal_symbols = [s for s in halal_symbols if s.upper() not in droppable]
                    # Also drop their market-data sections — the 11:00
                    # cycle showed the model mining buy candidates out
                    # of any context that still renders them (it
                    # proposed gated ADBE from the RECENTLY CLOSED
                    # block alone). Keep the exit-history line (it
                    # explains the absence); remove the price action
                    # that invites a fresh thesis.
                    snapshots = {s: v for s, v in snapshots.items() if s.upper() not in droppable}
                    bars = {s: v for s, v in bars.items() if s.upper() not in droppable}
                    logger.info(
                        "Buy universe filtered: %s inside executor gates (%d symbol(s) remain)",
                        ", ".join(sorted(droppable)),
                        len(halal_symbols),
                    )
                recent_trades = await repos.trades.get_recent_trades(limit=20)
                slippage_text = _format_slippage(
                    [r for r in recent_trades if (r.get("side") or "").lower() == "buy"]
                )
                # Compute holding time for each currently-held symbol —
                # use the YOUNGEST open BUY per symbol (matches the
                # gate's logic). Older positions show longer hold;
                # fresh positions show their actual age + the
                # ⚠ SELL BLOCKED flag in the rendered prompt.
                try:
                    opens = await repos.trades.get_open_trades()
                except Exception:  # noqa: BLE001
                    opens = []
                now_utc = datetime.now(UTC)
                youngest_ts_by_sym: dict[str, datetime] = {}
                for trade in opens:
                    sym = str(getattr(trade, "symbol", "") or "").upper()
                    if not sym:
                        continue
                    ts = getattr(trade, "timestamp", None)
                    if not isinstance(ts, datetime):
                        continue
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=UTC)
                    prev = youngest_ts_by_sym.get(sym)
                    if prev is None or ts > prev:
                        youngest_ts_by_sym[sym] = ts
                for sym, ts in youngest_ts_by_sym.items():
                    holding_minutes_by_symbol[sym] = (now_utc - ts).total_seconds() / 60.0

                # This account's own self-review observations of the last
                # trading days (trading/self_improve.py:observation_kind).
                try:
                    kind = observation_kind(configured_day_trader())
                    since = trading_days_back(now.date(), OBSERVATION_DAYS)[0]
                    adjustments = await repos.strategy_adjustments.get_recent_adjustments(limit=30)
                    obs = [
                        (day, row.get("reasoning") or "")
                        for row in adjustments
                        if row.get("parameter") == kind
                        and (day := _day_of(row["timestamp"])) >= since
                    ]
                    learnings_text = _format_learnings(obs)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("self-review observation read failed: %r", exc)
        except Exception as exc:  # noqa: BLE001
            logger.debug("prompt-context fetch failed: %r", exc)

        plan = await self._strategy.analyze(
            account=account,
            positions=positions,
            halal_symbols=halal_symbols,
            snapshots=snapshots,
            bars=bars,
            today_pnl=today_pnl,
            tape=tape,
            now=now_eastern(),
            lockout_minutes=self._executor.buy_lockout_minutes,
            risk_text=state.risk_text,
            timeframe_text=state.timeframe_text,
            catalysts_text=state.catalysts_text,
            performance_text=state.performance_text,
            active_adjustments=state.active_adjustments,
            news_text=state.news_text,
            recent_closed_text=recent_closed_text,
            slippage_text=slippage_text,
            learnings_text=learnings_text,
            holding_minutes_by_symbol=holding_minutes_by_symbol,
        )

        logger.info(
            "Trading plan: %s | %d buys, %d sells",
            plan.market_outlook[:80],
            len(plan.buys),
            len(plan.sells),
        )

        if plan.decisions:
            # Pass current positions so the executor can apply the
            # per-sector halal allocation cap on each candidate buy.
            results = await self._executor.execute_plan(plan, positions=positions)
            await self._handle_execution_results(results)
        else:
            logger.info("No trades to execute this cycle")

    # ── Private helpers ──────────────────────────────────────────

    def _buys_locked(self, now: datetime) -> bool:
        """Is it so late that the executor refuses every buy? (Its own rule:
        ``TradeExecutor._check_market_close_lockout``.)"""
        minutes = self._executor.buy_lockout_minutes
        close = datetime.combine(now.date(), effective_close_time(now.date()), MARKET_TZ)
        return minutes > 0 and now >= close - timedelta(minutes=minutes)

    async def _read_tape(self, symbols: list[str], bars: dict[str, Any], now: datetime) -> Tape:
        """The tape, or one that says it could not be read. Never fails the cycle."""
        if self._tape_reader is not None:
            try:
                async with asyncio.timeout(_TAPE_TIMEOUT_S):
                    return await self._tape_reader.read(symbols, now=now, daily=bars)
            except Exception as exc:  # noqa: BLE001 — the prompt says it is not known
                logger.warning("Tape not read: %r", exc)
        return from_daily(bars, today=now.date(), unread=True)

    async def _handle_execution_results(self, results: list[dict[str, Any]]) -> None:
        """Process executor results: notify on fills, record failures.

        Kept inline because the stocks cycle doesn't drive the post-LLM
        block through a stage list.

        Failures (``status`` in ``"error"`` / ``"rejected"``) bump the
        self-review's per-symbol counter so the 10-failures trigger
        can fire on persistent failure modes. Filled trades fire a
        Telegram notification. Both side effects are best-effort —
        the cycle never aborts on a missing collaborator or a
        downstream blow-up.

        If the cycle proposed actions but every result was rejected /
        errored / skipped, emit a ``cycle.no_action`` event so we can
        grep wasted-cycle frequency from the JSON log. (Empty plans
        are silently no-op — the LLM had nothing to do.)
        """
        from halal_trader.core import events as _events

        no_action_statuses = {"error", "rejected", "skipped"}
        total = len(results)
        rejected_count = 0
        rejection_reasons: list[str] = []
        for r in results:
            logger.info("Execution result: %s", r)
            status = r.get("status")
            if status in no_action_statuses:
                rejected_count += 1
                reason = str(r.get("reason", status))[:120]
                rejection_reasons.append(f"{r.get('symbol', '?')}:{reason}")
            if status in ("error", "rejected") and self._self_review is not None:
                try:
                    self._self_review.record_execution_failure(
                        r.get("symbol", "?"),
                        str(r.get("reason", status)),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Failed to record execution failure: %r", exc)
            if self._notifier and status in ("submitted", "filled"):
                try:
                    await self._notifier.notify_trade(
                        symbol=r.get("symbol", ""),
                        side=r.get("action", ""),
                        quantity=r.get("filled_quantity") or r.get("quantity", 0),
                        price=r.get("price") or 0,
                        market="stocks",
                        order_id=str(r.get("order_id", "")),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Failed to send trade notification: %r", exc)

        # If the LLM proposed work AND every result was rejected/errored/
        # skipped, the cycle was a no-op despite a full LLM call. Emit
        # a structured event so we can grep wasted-cycle frequency and
        # tune the system prompt (e.g. position-cap awareness).
        if total > 0 and rejected_count == total:
            logger.warning(
                "Cycle proposed %d action(s) but every one was rejected/errored: %s",
                total,
                "; ".join(rejection_reasons[:5]),
                extra={
                    "event": _events.CYCLE_NO_ACTION,
                    "proposed": total,
                    "rejected": rejected_count,
                    "reasons": rejection_reasons[:5],
                },
            )

    async def _fetch_market_data(
        self, halal_symbols: list[str]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Fetch snapshots and bars for halal symbols, capped to avoid rate limits."""
        snapshots: dict[str, Any] = {}
        bars: dict[str, Any] = {}
        for sym in halal_symbols[:_MAX_SYMBOLS_PER_CYCLE]:
            try:
                snap = await self._broker.get_stock_snapshot(sym)
                snapshots[sym] = snap
            except Exception as e:  # noqa: BLE001 — one symbol's data gap leaves the rest
                logger.debug("Failed to get snapshot for %s: %r", sym, e)
            try:
                bar = await self._broker.get_stock_bars(
                    sym, days=_BARS_LOOKBACK_DAYS, timeframe="1Day"
                )
                bars[sym] = bar
            except Exception as e:  # noqa: BLE001 — one symbol's data gap leaves the rest
                logger.debug("Failed to get bars for %s: %r", sym, e)
        return snapshots, bars
