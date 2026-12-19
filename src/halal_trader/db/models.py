"""SQLModel table definitions and database initialization."""

# SQLModel types Field(sa_type=) as a class, but a timezone-aware or sized
# column needs an instance (sa.DateTime(timezone=True), sa.Numeric(14, 6)),
# which no Field overload accepts. SQLAlchemy takes either.
# mypy: disable-error-code="call-overload"

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlmodel import Field, SQLModel

# Embedding dimensions are pinned constants; if they change the
# corresponding pgvector column needs an alembic migration that
# REINDEXes the HNSW index.
RAG_EMBEDDING_DIM = 512
REGIME_EMBEDDING_DIM = 10

logger = logging.getLogger(__name__)


# ── Stock Tables ────────────────────────────────────────────────


class Trade(SQLModel, table=True):
    """Record of a single trade (buy or sell)."""

    __tablename__ = "trades"

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    symbol: str
    side: str  # 'buy' or 'sell'
    quantity: float
    # The day-trader's broker account: "paper" or "live" (portfolio/core_account.py).
    account: str = Field(default="paper", sa_column_kwargs={"server_default": "paper"})
    price: float | None = None
    order_id: str | None = None
    status: str = Field(default="pending")
    llm_reasoning: str | None = None

    # Fill confirmation (populated by FillConfirmer after place_order).
    submitted_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    filled_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    filled_price: float | None = None
    filled_quantity: float | None = None

    # Halal audit FK — links to the screening decision that gated this trade.
    halal_screening_id: int | None = Field(default=None, foreign_key="halal_screenings.id")

    # SL/TP + close lifecycle, read by the position monitor and analytics.
    stop_loss: float | None = None
    target_price: float | None = None

    # How the trade entered the book. Used by the slow-out discipline
    # (memory: strategy-fast-in-slow-out): "reactor_momentum" trades
    # are LLM-untouchable on the SELL side — only the monitor's
    # rule-based exit can close them. None = legacy / "scheduled"
    # (default for cron-cycle entries).
    entry_type: str | None = None
    # The risk meter's level a buy was placed under (core/risk_meter.py),
    # so results can be read level by level. Sells and older rows: None.
    risk_level: int | None = None
    # Highest price seen since entry, persisted whenever the trailing stop
    # ratchets. The monitor's bogus-stop repair compares it with stop_loss;
    # held only in memory, a restart made a ratcheted, profit-locking stop
    # look "never reached" and repaired it DOWN instead of exiting.
    high_water_price: float | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    closed_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))

    # Realized slippage (signed, in fraction of price) so the operator can
    # sanity-check the backtester's assumptions against fills. Only
    # paper_slippage_pct is written today; live_slippage_pct and
    # predicted_slippage_pct (a slippage-model forecast) have no writer.
    paper_slippage_pct: float | None = None
    live_slippage_pct: float | None = None
    predicted_slippage_pct: float | None = None


class DailyPnl(SQLModel, table=True):
    """Daily profit-and-loss snapshot."""

    __tablename__ = "daily_pnl"
    __table_args__ = (sa.UniqueConstraint("account", "date", name="daily_pnl_account_date_key"),)

    id: int | None = Field(default=None, primary_key=True)
    # Which day-trader account: "paper" or "live" (portfolio/core_account.py).
    account: str = Field(default="paper", sa_column_kwargs={"server_default": "paper"})
    date: str
    starting_equity: float
    ending_equity: float | None = None
    realized_pnl: float = Field(default=0)
    return_pct: float | None = None
    trades_count: int = Field(default=0)


class HalalCache(SQLModel, table=True):
    """Cached Shariah-compliance status for a stock symbol."""

    __tablename__ = "halal_cache"

    symbol: str = Field(primary_key=True)
    compliance: str  # 'halal', 'not_halal', 'doubtful'
    detail: str | None = None
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class LlmDecision(SQLModel, table=True):
    """Audit log entry for an LLM trading decision."""

    __tablename__ = "llm_decisions"

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    provider: str
    model: str
    prompt_summary: str | None = None
    raw_response: str | None = None
    parsed_action: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("parsed_action", JSONB, nullable=True)
    )
    symbols: list[Any] | None = Field(
        default=None, sa_column=sa.Column("symbols", JSONB, nullable=True)
    )
    execution_ms: int | None = None
    thinking: str | None = None  # reasoning chain from thinking-mode LLMs

    # Cost / cache attribution. Lets us cap daily spend, measure cache
    # hit rate, and replay any decision against its exact prompt version.
    prompt_version: str | None = None  # registry "name@hash", e.g. "trading.strategy.system@abc123"
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    cost_usd: float | None = None  # rounded float — Decimal aggregation done in code


class StrategyAdjustment(SQLModel, table=True):
    """Audit log for LLM self-improvement parameter changes."""

    __tablename__ = "strategy_adjustments"

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    parameter: str
    old_value: float | None = None
    new_value: float
    reasoning: str | None = None


class ReconciliationLog(SQLModel, table=True):
    """Append-only log of DB-vs-broker drift events surfaced by the Reconciler."""

    __tablename__ = "reconciliation_log"

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    market: str  # 'stocks'
    symbol: str  # asset/ticker affected
    db_quantity: float
    broker_quantity: float
    drift_pct: float  # |db - broker| / max(db, broker, 1e-9)
    drift_usd: float | None = None
    notes: str | None = None


class DailyRecommendation(SQLModel, table=True):
    """LLM-picked "stock of the day" — the single most promising halal stock.

    Advisory only: surfaced on the dashboard / CLI / API, never auto-traded.
    One row per generation; the most recent row for a given ``date`` is the
    active pick, and regenerating appends a new row so history is preserved.
    """

    __tablename__ = "daily_recommendations"

    id: int | None = Field(default=None, primary_key=True)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    date: str = Field(index=True)  # trading day, YYYY-MM-DD (US/Eastern)
    symbol: str
    conviction: float = Field(default=0.0)  # 0..1
    thesis: str = ""  # why this is the most promising buy today
    halal_note: str = ""  # Shariah-compliance justification
    suggested_entry: float | None = None
    suggested_target: float | None = None
    suggested_stop: float | None = None
    catalysts: str | None = None
    risks: str | None = None
    universe_size: int = Field(default=0)  # candidates considered
    model: str | None = None  # LLM model that produced the pick
    prompt_version: str | None = None
    # Per-symbol context the model weighed (price/trend/indicator summary),
    # kept for transparency on the dashboard.
    candidates: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("candidates", JSONB, nullable=True)
    )
    # ── Outcome tracking (forward-return labeling; advisory track record) ──
    # Populated by the scorecard backfill once the pick has matured. Honest
    # measurement of whether the recommendations actually work.
    outcome_status: str = Field(default="pending")  # pending | scored | skipped
    scored_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    entry_close: float | None = None  # close on/after the rec date (return baseline)
    fwd_return_1d: float | None = None  # % forward return, 1 trading day
    fwd_return_5d: float | None = None  # % forward return, 5 trading days
    fwd_return_20d: float | None = None  # % forward return, 20 trading days
    benchmark_return_5d: float | None = None  # halal benchmark (SPUS) over 5d
    # ── Path outcomes over the 5-day anchor window (bars AFTER the entry bar).
    # These score the LLM's *plan* (suggested_target/stop), not just direction.
    realized_high_5d: float | None = None  # max bar high over the 5d window
    realized_low_5d: float | None = None  # min bar low over the 5d window
    mfe_pct: float | None = None  # max favorable excursion % vs entry_close
    mae_pct: float | None = None  # max adverse excursion % vs entry_close (≤0)
    target_hit: bool | None = None  # any bar high ≥ suggested_target within 5d
    stop_hit: bool | None = None  # any bar low ≤ suggested_stop within 5d
    # Which level was touched first: target | stop | both_same_bar | none.
    # Daily bars can't sequence within a day — both_same_bar is honest ignorance.
    first_hit: str | None = None
    # ── Plan-anchored outcome: the actionable plan buys at the entry bar's
    # OPEN (the rec lands pre-market) and bracket-exits at target/stop, with
    # a time exit after 5 sessions (entry day included). Same-bar ties
    # resolve to the stop — pessimistic, honest for a long plan.
    entry_open: float | None = None  # open of the entry bar (plan fill proxy)
    plan_return_5d: float | None = None  # % outcome of the stated plan
    plan_exit: str | None = None  # target | stop | time


class QuantTrial(SQLModel, table=True):
    """One evaluated strategy/forecast variant — the anti-overfitting ledger.

    Every quant experiment (level-family validation, band calibration,
    backtest arm, …) records a row, INCLUDING failures: the Deflated Sharpe
    Ratio needs an honest trial count, and with ~10-20 tried variants the
    expected max in-sample Sharpe of pure noise already exceeds 1.0
    (docs/QUANT_PREDICTION_ROADMAP.md, honest foundations). Advisory
    bookkeeping — never read by any trading path.
    """

    __tablename__ = "quant_trials"

    id: int | None = Field(default=None, primary_key=True)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    name: str = Field(index=True)  # e.g. "levels.swing_zones.touch_hold_5d"
    kind: str  # level_family | band_calibration | backtest | signal
    config_hash: str  # short digest of the config dict (dedup/count aid)
    config: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("config", JSONB, nullable=True)
    )
    window: str = ""  # human description of the data window
    metrics: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("metrics", JSONB, nullable=True)
    )
    # Success criterion decided BEFORE looking at results (pre-registration).
    criterion: str | None = None
    verdict: str | None = None  # pass | fail | inconclusive


class WebAction(SQLModel, table=True):
    """Audit log row for one dashboard mutation request.

    Written by ``web/audit.py`` *before* the underlying handler runs so
    even a mutation that crashes mid-execution leaves a trace. The
    ``outcome`` column gets updated to "ok"/"error" once the handler
    returns; rows that stay "pending" point at handlers that crashed
    without cleanup.
    """

    __tablename__ = "web_actions"

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    actor: str  # the request_id ContextVar value, or "anon" if missing
    method: str  # POST | DELETE | PATCH | PUT
    path: str  # e.g. "/api/admin/halt"
    payload: str | None = None  # JSON-serialised request body (truncated)
    outcome: str = Field(default="pending")  # 'pending' | 'ok' | 'error'
    status_code: int | None = None
    error: str | None = None


class HalalScreening(SQLModel, table=True):
    """Per-decision audit row for a Shariah-compliance screening.

    Every trade should reference one of these via ``halal_screening_id`` so
    we can prove, after the fact, *why* a position was deemed compliant —
    which source said so, with what criteria, at what time. Cache hits
    record a row too (with ``cache_hit=True``) so the audit trail never
    has gaps even when the underlying provider isn't queried.
    """

    __tablename__ = "halal_screenings"

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    symbol: str = Field(index=True)
    asset_class: str  # 'stock'
    source: str  # 'override' | 'cache' | …
    decision: str  # 'halal' | 'not_halal' | 'doubtful'
    criteria: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("criteria", JSONB, nullable=True)
    )
    cache_hit: bool = Field(default=False)


class RoundTripPurificationRow(SQLModel, table=True):
    """One round-trip purification accrual on a closed-and-realised gain.

    Capital-gains side of the purification accounting (the dividend side is
    ``purification_accruals``, compliance/purification.py). Idempotent on
    ``(symbol, source_ref)`` so the close hook can call freely.
    """

    __tablename__ = "round_trip_purification"

    entry_id: str = Field(primary_key=True)
    symbol: str = Field(index=True)
    gain_amount_usd: float
    impure_ratio: float
    purification_due_usd: float
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    source_ref: str = ""
    note: str = ""
    disbursed: bool = Field(default=False)
    disbursed_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    disbursed_to: str = ""


class RationaleRow(SQLModel, table=True):
    """RAG store row — one closed-trade rationale + outcome.

    Vector column is JSON-serialised today; a pgvector(512) column
    with an HNSW index is one alembic migration away — the public
    storage API doesn't change.
    """

    __tablename__ = "rag_rationales"
    __table_args__ = (
        sa.Index(
            "ix_rag_rationales_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    trade_id: str = Field(primary_key=True)
    symbol: str = Field(index=True)
    text: str
    embedding: list[float] = Field(
        sa_column=sa.Column("embedding", Vector(RAG_EMBEDDING_DIM), nullable=False)
    )
    outcome_pnl_pct: float
    outcome_win: bool
    setup_type: str | None = None
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class BrokerActivity(SQLModel, table=True):
    """Alpaca's own record of every account activity -- the ledger of truth.

    Synced (insert-only, keyed by Alpaca's activity id) by
    execution/ledger.py. Fills, fees, dividends and transfers all land here
    as the broker reported them; the internal ``trades`` table is reconciled
    against this, never the other way round.
    """

    __tablename__ = "broker_activities"
    __table_args__ = (sa.Index("ix_broker_activities_account_time", "account", "transaction_time"),)

    id: str = Field(primary_key=True)
    activity_type: str = Field(index=True)
    transaction_time: datetime = Field(index=True, sa_type=sa.DateTime(timezone=True))
    symbol: str | None = Field(default=None, index=True)
    side: str | None = None
    qty: float | None = None
    price: float | None = None
    net_amount: float | None = None
    order_id: str | None = None
    raw: dict[str, Any] = Field(sa_column=sa.Column("raw", JSONB, nullable=False))
    # Which Alpaca account: "paper" (the day-trader's) or "core".
    account: str = Field(default="paper", sa_column_kwargs={"server_default": "paper"})


class BrokerEquity(SQLModel, table=True):
    """Daily closing account equity as Alpaca reports it (portfolio history).

    The basis for performance measurement: returns, drawdown and Sharpe come
    from here, not from the bot's own daily_pnl bookkeeping, which disagreed
    with the broker by several points over the 2026 paper record.
    """

    __tablename__ = "broker_equity"

    account: str = Field(
        default="paper", primary_key=True, sa_column_kwargs={"server_default": "paper"}
    )
    day: date = Field(primary_key=True)
    equity: float
    profit_loss: float
    profit_loss_pct: float
    synced_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class LlmSpend(SQLModel, table=True):
    """LLM spend per UTC day and consumer process (core/llm/spend.py).

    One shared total across the stock bot and the shadow engine, which bill
    the same OpenRouter key; the daily cap is checked against the sum.
    """

    __tablename__ = "llm_spend"

    day: date = Field(primary_key=True)
    consumer: str = Field(primary_key=True)
    calls: int = Field(default=0)
    spent_usd: Decimal = Field(default=Decimal("0"), sa_type=sa.Numeric(14, 6))


class Heartbeat(SQLModel, table=True):
    """Last-seen time of each long-running component, one row per component.

    The bots and the dashboard run in separate containers, so "is the bot
    alive?" has to be answered from the database: the stock bot upserts a
    row per component (process, cycle, monitor) and /api/health/bot,
    `just health` and the System page read them. Before this the
    dashboard's "Bot Running" came from in-process state the web container
    never had, and /api/health was a hard-coded constant.
    """

    __tablename__ = "heartbeats"

    component: str = Field(primary_key=True)
    beat_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    detail: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("detail", JSONB, nullable=True)
    )


class KillSwitch(SQLModel, table=True):
    """Single-row operator kill-switch.

    Both bots check this row at the top of every cycle and refuse to
    enter new positions while ``enabled`` is True. The monitor still
    enforces SL/TP exits — closing risk is *less* dangerous than holding
    overnight under unknown failure.
    """

    __tablename__ = "kill_switch"

    id: int = Field(default=1, primary_key=True)
    enabled: bool = Field(default=False)
    reason: str | None = None
    set_by: str | None = None
    set_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))


class RiskMeter(SQLModel, table=True):
    """Single-row operator risk meter for the day trader (core/risk_meter.py).

    ``level`` is the level last chosen. A raise waits for the next trading
    day: until ``effective_from``, ``previous_level`` stays in effect.
    """

    __tablename__ = "risk_meter"

    id: int = Field(default=1, primary_key=True)
    level: int
    previous_level: int
    effective_from: date | None = None
    reason: str | None = None
    set_by: str | None = None
    set_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))


class DrawdownBreaker(SQLModel, table=True):
    """One row per day-trader account: its drawdown trip (core/drawdown.py).

    ``tripped_at`` is set while new buys are off. ``resumed_on`` is the day the
    operator last resumed it, from which the equity peak counts again.
    """

    __tablename__ = "drawdown_breaker"

    account: str = Field(primary_key=True)
    tripped_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    reason: str | None = None
    resumed_on: date | None = None
    resumed_by: str | None = None


# ── Schema authority ────────────────────────────────────────────
#
# Alembic is the single source of truth for schema. `init_db` opens the
# engine and verifies the DB is on the expected revision; it never runs
# DDL itself. Apply migrations explicitly with `halal-trader db migrate`.


class AgentSession(SQLModel, table=True):
    """One sitting of the trading agent or its tool-less twin (agent/loop.py):
    why it ran, what it cost, and what it said it did."""

    __tablename__ = "agent_sessions"
    __table_args__ = (sa.Index("ix_agent_sessions_book_started", "book", "started_at"),)

    id: int | None = Field(default=None, primary_key=True)
    book: str  # agent | agent-twin (portfolio/core_account.py) | reading (stock_reading.py)
    kind: str  # scheduled | wake | manual
    trigger: str  # the slot ("10:20") or what woke it
    day: date  # the US/Eastern session day
    started_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    finished_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    status: str = "running"  # running | done | out_of_turns | out_of_budget | failed
    model: str
    prompt_version: str
    equity: float | None = None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    summary: str | None = None
    error: str | None = None


class AgentStep(SQLModel, table=True):
    """One tool call of a session, or one thing the model wrote, in order: the
    record that says which tools change its decisions."""

    __tablename__ = "agent_steps"
    __table_args__ = (sa.Index("ix_agent_steps_session_seq", "session_id", "seq"),)

    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="agent_sessions.id")
    seq: int
    at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    tool: str | None = None  # None: text
    args: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("args", JSONB, nullable=True)
    )
    output: str | None = None
    is_error: bool = False
    elapsed_ms: int = 0


class AgentPosition(SQLModel, table=True):
    """One holding of the agent or its twin, from the buy to the exit, with the
    reason it was bought and what would prove that wrong (agent/desk.py)."""

    __tablename__ = "agent_positions"
    __table_args__ = (
        sa.Index(
            "uq_agent_positions_open",
            "book",
            "symbol",
            unique=True,
            postgresql_where=sa.text("closed_at IS NULL"),
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    book: str
    symbol: str
    sector: str | None = None
    opened_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    opened_session: int | None = Field(default=None, foreign_key="agent_sessions.id")
    quantity: float
    entry_price: float
    initial_stop: float
    stop_loss: float  # only ever raised
    target_price: float | None = None
    review_on: date
    thesis: str
    invalidation: str
    high_water: float
    screen_as_of: date | None = None
    # Splits with an ex-date up to this day are in the numbers above.
    splits_through: date | None = None
    closed_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    closed_session: int | None = Field(default=None, foreign_key="agent_sessions.id")
    exit_price: float | None = None
    exit_kind: str | None = None  # stop | not_halal | or the kind the agent gave
    exit_reason: str | None = None


class AgentOrder(SQLModel, table=True):
    """One order of the agent or its twin. Written before it is sent, so a crash
    in between leaves a row to resolve; a refusal keeps its reason."""

    __tablename__ = "agent_orders"
    __table_args__ = (
        sa.Index("ix_agent_orders_book_submitted", "book", "submitted_at"),
        sa.UniqueConstraint("client_order_id", name="uq_agent_orders_client_order_id"),
    )

    id: int | None = Field(default=None, primary_key=True)
    book: str
    session_id: int | None = Field(default=None, foreign_key="agent_sessions.id")
    position_id: int | None = Field(default=None, foreign_key="agent_positions.id")
    client_order_id: str
    submitted_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    symbol: str
    side: str
    quantity: float
    est_price: float
    status: str  # intended | filled | partially_filled | refused | ...
    broker_order_id: str | None = None
    filled_quantity: float | None = None
    filled_price: float | None = None
    detail: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("detail", JSONB, nullable=True)
    )


class AgentWatch(SQLModel, table=True):
    """Something the agent asked to be woken for: a price, a date, or news."""

    __tablename__ = "agent_watches"
    __table_args__ = (sa.Index("ix_agent_watches_book_created", "book", "created_at"),)

    id: int | None = Field(default=None, primary_key=True)
    book: str
    session_id: int | None = Field(default=None, foreign_key="agent_sessions.id")
    created_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    symbol: str
    kind: str  # price_above | price_below | on_date | filing
    level: float | None = None
    due: date
    note: str
    fired_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    ended_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))


class SchemaError(RuntimeError):
    """Raised when the DB schema is not at the expected Alembic revision."""


def create_engine(database_url: str) -> AsyncEngine:
    """The one way every process opens the database.

    pool_pre_ping: liveness-check each pooled connection on checkout and
    transparently replace dead ones -- fixes the recurring "connection is
    closed" / "ConnectionDoesNotExist" InterfaceErrors that surfaced in the
    long-lived loops when Postgres (or a proxy) dropped an idle asyncpg
    connection out from under the pool. pool_recycle: retire connections
    older than 30 min, below typical server-side idle timeouts.
    """
    return create_async_engine(database_url, pool_pre_ping=True, pool_recycle=1800)


async def init_db(database_url: str) -> AsyncEngine:
    """Open the async engine after verifying Alembic is at head.

    Behavior:
      * If `alembic_version` is missing AND any expected table exists, the DB
        was populated by a pre-Alembic `create_all` codepath. Raise
        `SchemaError` directing the operator to `halal-trader db stamp head`.
      * If `alembic_version` is missing AND the DB is empty, raise
        `SchemaError` directing the operator to `halal-trader db migrate`.
      * If `alembic_version` is present but != head, raise `SchemaError`
        directing the operator to `halal-trader db migrate`.
      * Otherwise, return the engine.
    """
    import sqlalchemy as sa

    engine = create_engine(database_url)

    expected_head = _alembic_head_revision()
    expected_tables = set(SQLModel.metadata.tables.keys())

    async with engine.connect() as conn:
        existing_tables = set(await conn.run_sync(lambda c: sa.inspect(c).get_table_names()))
        alembic_table_present = "alembic_version" in existing_tables

        current_revision: str | None = None
        if alembic_table_present:
            row = await conn.execute(sa.text("SELECT version_num FROM alembic_version"))
            first = row.first()
            current_revision = first[0] if first else None

    if current_revision == expected_head:
        return engine

    await engine.dispose()
    adopted = expected_tables.intersection(existing_tables)

    if current_revision is None:
        if adopted:
            raise SchemaError(
                f"Database has tables {sorted(adopted)} but no recorded Alembic "
                f"revision. This DB pre-dates Alembic-managed schema. "
                f"Run `halal-trader db stamp head` once to adopt it."
            )
        raise SchemaError(
            "Database is empty and not initialized. "
            "Run `halal-trader db migrate` to create the schema."
        )

    raise SchemaError(
        f"Database is at revision {current_revision!r}, expected {expected_head!r}. "
        f"Run `halal-trader db migrate`."
    )


@asynccontextmanager
async def open_db(database_url: str) -> AsyncIterator[AsyncEngine]:
    """:func:`init_db`, disposed when the block ends: for one-shot work."""
    engine = await init_db(database_url)
    try:
        yield engine
    finally:
        await engine.dispose()


def _alembic_head_revision() -> str:
    """Return the head revision id from the local alembic config."""
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config(str(_alembic_ini_path()))
    script = ScriptDirectory.from_config(cfg)
    head = script.get_current_head()
    if head is None:
        raise SchemaError("Alembic has no head revision — migration tree is empty.")
    return head


def _alembic_ini_path() -> Path:
    """Locate alembic.ini at the project root."""
    return Path(__file__).resolve().parent.parent.parent.parent / "alembic.ini"


# ── Research data store (data/, plan Phase 3) ─────────────────────────
# Re-derivable from Alpaca, so excluded from the nightly backup.


class MarketAsset(SQLModel, table=True):
    """Alpaca's active US-equity asset list (stocks and ETFs), as last synced."""

    __tablename__ = "market_assets"

    symbol: str = Field(primary_key=True)
    name: str
    exchange: str = Field(index=True)
    tradable: bool
    fractionable: bool
    status: str
    synced_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class DailyBarRow(SQLModel, table=True):
    """One daily SIP bar per (symbol, session, adjustment).

    ``adjustment`` is 'raw' (the prices that traded -- what executions and
    stops see) or 'all' (split- and dividend-adjusted -- what returns and
    factors need). Adjusted history is rewritten by every corporate action,
    so ``fetched_at`` records which vintage a row is.
    """

    __tablename__ = "daily_bars"

    symbol: str = Field(primary_key=True)
    day: date = Field(primary_key=True)
    adjustment: str = Field(primary_key=True)
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None
    trades: int | None = None
    fetched_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class HalalScreenResult(SQLModel, table=True):
    """One in-house Shariah screening verdict per (as_of, symbol, method) (compliance/).

    Every run is kept, so the screening history is point-in-time: a backtest
    asks what the screen said on a given day. A re-screen under a new method
    adds rows beside the old ones rather than rewriting them; readers use the
    ``halal_screen_current`` view (the newest method per as_of and symbol).
    ``metrics`` stores the inputs and ratios behind the verdict so each
    decision can be audited.
    """

    __tablename__ = "halal_screen_results"

    as_of: date = Field(primary_key=True)
    symbol: str = Field(primary_key=True)
    cik: int | None = None
    sic_description: str = ""
    verdict: str = Field(index=True)
    reasons: list[str] = Field(sa_column=sa.Column("reasons", JSONB, nullable=False))
    metrics: dict[str, Any] = Field(sa_column=sa.Column("metrics", JSONB, nullable=False))
    method: str = Field(primary_key=True)
    screened_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class ForwardBook(SQLModel, table=True):
    """A strategy run forward on paper, with no orders (research/forward_book.py)."""

    __tablename__ = "forward_books"

    name: str = Field(primary_key=True)
    strategy: str
    params: dict[str, Any] = Field(sa_column=sa.Column("params", JSONB, nullable=False))
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class ForwardBookDay(SQLModel, table=True):
    """One session of a forward book: NAV, return, turnover and end-of-day weights.

    Append-only: a session is written the evening it closes and never
    recomputed, so the record cannot be revised with hindsight.
    """

    __tablename__ = "forward_book_days"

    book: str = Field(primary_key=True, foreign_key="forward_books.name")
    day: date = Field(primary_key=True)
    nav: float
    day_return: float
    turnover: float
    weights: dict[str, float] = Field(sa_column=sa.Column("weights", JSONB, nullable=False))
    rebalance_next: bool = False
    recorded_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class StockNumbers(SQLModel, table=True):
    """The figures a stock page shows, read from one company's SEC facts
    (portfolio/stock_numbers.py): trailing-twelve-month flows and the newest
    balances, as ``raw``. One row per symbol, rewritten when read again."""

    __tablename__ = "stock_numbers"

    symbol: str = Field(primary_key=True)
    cik: int
    raw: dict[str, Any] = Field(sa_column=sa.Column("raw", JSONB, nullable=False))
    computed_at: datetime = Field(sa_type=sa.DateTime(timezone=True))


class StockReading(SQLModel, table=True):
    """One reading of one stock by a model, for its page (portfolio/stock_reading.py):
    a ``deep`` dive, kept until the company files again, or a ``note`` on what
    changed since, kept a few hours. Append-only: a reading is never edited, so a
    deep dive's ``stance`` and ``price`` can be scored later against what happened."""

    __tablename__ = "stock_readings"
    __table_args__ = (
        sa.Index("ix_stock_readings_symbol_layer_written", "symbol", "layer", "written_at"),
    )

    id: int | None = Field(default=None, primary_key=True)
    symbol: str
    layer: str
    written_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    model: str
    prompt_version: str
    price: float | None = None
    stance: str | None = None
    summary: str
    body: str
    basis: dict[str, Any] = Field(sa_column=sa.Column("basis", JSONB, nullable=False))
    cost_usd: float = 0.0


class AnnualFundamentals(SQLModel, table=True):
    """Gross profit and total assets per SEC filer per calendar-year frame: the
    quality factor's input (data/fundamentals.py)."""

    __tablename__ = "annual_fundamentals"

    cik: int = Field(primary_key=True)
    year: int = Field(primary_key=True)
    gross_profit: float | None = None
    assets: float | None = None


class Event(SQLModel, table=True):
    """One market event (a news article, a filing) about one symbol: the event
    store's append-only row (events/store.py). ``published_at`` is the source's
    timestamp; ``seen_at`` is when this system first stored it."""

    __tablename__ = "events"
    __table_args__ = (
        sa.UniqueConstraint("source", "source_id", "symbol", name="uq_events_source_item"),
        sa.Index("ix_events_kind_published", "kind", "published_at"),
        sa.Index("ix_events_symbol_published", "symbol", "published_at"),
    )

    id: int | None = Field(default=None, sa_column=sa.Column(sa.BigInteger(), primary_key=True))
    source: str
    source_id: str
    kind: str
    symbol: str
    published_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    seen_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    payload: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("payload", JSONB, nullable=True)
    )


class EventScore(SQLModel, table=True):
    """One scorer's judgement of one event; a new prompt or model is a new scorer."""

    __tablename__ = "event_scores"
    __table_args__ = (
        sa.UniqueConstraint("event_id", "scorer", name="uq_event_scores_event_scorer"),
    )

    id: int | None = Field(default=None, sa_column=sa.Column(sa.BigInteger(), primary_key=True))
    event_id: int = Field(
        sa_column=sa.Column(sa.BigInteger(), sa.ForeignKey("events.id"), nullable=False)
    )
    scorer: str
    score: float
    tag: str | None = None
    rationale: str | None = None
    scored_at: datetime = Field(sa_type=sa.DateTime(timezone=True))


class EventFact(SQLModel, table=True):
    """A structured fact an extractor read from an event (e.g. EPS vs consensus).
    Several per event are possible (a result and its guidance)."""

    __tablename__ = "event_facts"
    __table_args__ = (
        sa.Index("ix_event_facts_event_extractor", "event_id", "extractor"),
        sa.Index("ix_event_facts_kind", "kind"),
    )

    id: int | None = Field(default=None, sa_column=sa.Column(sa.BigInteger(), primary_key=True))
    event_id: int = Field(
        sa_column=sa.Column(sa.BigInteger(), sa.ForeignKey("events.id"), nullable=False)
    )
    extractor: str
    kind: str
    fields: dict[str, Any] = Field(sa_column=sa.Column("fields", JSONB, nullable=False))


class EventLabel(SQLModel, table=True):
    """An event's realised return over ``horizon`` sessions, raw and versus SPUS."""

    __tablename__ = "event_labels"

    event_id: int = Field(
        sa_column=sa.Column(sa.BigInteger(), sa.ForeignKey("events.id"), primary_key=True)
    )
    horizon: int = Field(primary_key=True)
    ret: float
    abn_ret: float
    labeled_at: datetime = Field(sa_type=sa.DateTime(timezone=True))


class NewsStory(SQLModel, table=True):
    """One story of the news engine's builder: every admitted item of one symbol
    that shares a reaction session (events/stories.py).

    Derived from the event store and rebuilt per ``builder_version``, so it is
    left out of the backup. ``type_close`` is for display and counts only: a
    playbook asks the story for its card at the moment it decides.
    """

    __tablename__ = "news_stories"
    __table_args__ = (
        sa.Index("ix_news_stories_symbol_session", "symbol", "session"),
        sa.Index("ix_news_stories_family_ever_session", "family_ever", "session"),
    )

    builder_version: str = Field(primary_key=True)
    story_id: str = Field(primary_key=True)  # "<symbol>:<session ISO date>"
    symbol: str
    session: date  # the reaction session
    start_case: str  # "in" | "out"
    detect_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    nsn_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    at_news: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    type_detect: str
    type_close: str
    family_ever: str | None = None
    follower_close: bool
    parent: str | None = None  # the parent story's story_id
    n_items: int
    n_distinct: int
    # [{event_id, at, available_at, itype, dup_of, supersedes, entity_ok}]
    items: list[Any] = Field(sa_column=sa.Column("items", JSONB, nullable=False))
    flags: Any = Field(sa_column=sa.Column("flags", JSONB, nullable=False))


class StoryAlias(SQLModel, table=True):
    """One name the story builder's entity check accepts for a symbol
    (events/aliases.py). ``source`` is name, learned, override, ticker or former.

    Backed up: it is pinned by the pre-registration and cannot be rebuilt
    later, because the asset names it was learned from change.
    """

    __tablename__ = "story_aliases"

    builder_version: str = Field(primary_key=True)
    symbol: str = Field(primary_key=True)
    alias: str = Field(primary_key=True)
    source: str = Field(primary_key=True)


class Dividend(SQLModel, table=True):
    """A cash dividend from Alpaca's corporate actions: rate per share, by ex-date."""

    __tablename__ = "dividends"
    __table_args__ = (sa.Index("ix_dividends_symbol_ex", "symbol", "ex_date"),)

    source_id: str = Field(primary_key=True)
    symbol: str
    ex_date: date
    payable_date: date | None = None
    record_date: date | None = None
    rate: float
    special: bool = False


class PurificationAccrual(SQLModel, table=True):
    """The share of one dividend owed to charity: dividend x the payer's impure-income
    ratio from the screen in force at the ex-date (compliance/purification.py)."""

    __tablename__ = "purification_accruals"

    account: str = Field(primary_key=True)  # "paper", or "book:<name>" (per notional)
    dividend_id: str = Field(primary_key=True)
    symbol: str
    ex_date: date
    payable_date: date | None = None
    shares: float
    dividend: float
    impure_ratio: float
    screen_as_of: date | None = None
    amount: float
    method: str
    accrued_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    paid_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    paid_to: str | None = None  # the charity, as the operator records it


class ZakatAssessment(SQLModel, table=True):
    """One account's zakat for one hawl, by both of Dar al-Ifta's methods (trade
    goods: 2.5% of market value; income: 2.5% of dividends net of purification),
    the higher chosen (compliance/zakat.py)."""

    __tablename__ = "zakat_assessments"

    account: str = Field(primary_key=True)
    hawl_date: date = Field(primary_key=True)
    hawl_hijri: str
    period_start: date
    market_value: float
    trade_goods_zakat: float
    dividends: float
    purified: float
    income_zakat: float
    chosen: str
    amount: float
    holdings: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("holdings", JSONB, nullable=True)
    )
    source: str
    computed_at: datetime = Field(sa_type=sa.DateTime(timezone=True))


class CoreOrder(SQLModel, table=True):
    """One order of the core portfolio (portfolio/core_executor.py), filled or
    refused, with the screen verdict it relied on: the receipt for every fill."""

    __tablename__ = "core_orders"
    __table_args__ = (sa.Index("ix_core_orders_submitted", "submitted_at"),)

    id: int | None = Field(default=None, primary_key=True)
    # "core" (paper) or "core-live": portfolio/core_account.py.
    account: str = Field(default="core", sa_column_kwargs={"server_default": "core"})
    submitted_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    symbol: str
    side: str
    qty: float
    est_price: float
    notional: float
    reason: str
    screen_as_of: date | None = None
    # The method of the verdict the order relied on (halal_screen_current's row
    # for screen_as_of and the symbol): with screen_as_of, an exact receipt.
    screen_method: str | None = None
    status: str
    broker_order_id: str | None = None
    response: dict[str, Any] | None = Field(
        default=None, sa_column=sa.Column("response", JSONB, nullable=True)
    )


class ReactorDecision(SQLModel, table=True):
    """What the news reactor did with one scored catalyst (trading/reactor_log.py):
    a shadow entry (what it would have bought), a placed order, or why it did not.
    The record its rebuilt versions are measured on."""

    __tablename__ = "reactor_decisions"
    __table_args__ = (sa.Index("ix_reactor_decisions_decided_at", "decided_at"),)

    id: int | None = Field(default=None, primary_key=True)
    decided_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    symbol: str
    score: float
    tag: str | None = None
    headline: str
    status: str  # shadow | filled | partially_filled | submitted | skipped | rejected | observed
    reason: str | None = None  # why not, or the observation-only note
    placed: bool  # an order went to the broker
    price: float | None = None
    intraday_change: float | None = None
    quantity: float | None = None
    stop_loss: float | None = None


class CoreRun(SQLModel, table=True):
    """One run of the core executor: monthly or forced-sales-only, executed or a plan."""

    __tablename__ = "core_runs"
    __table_args__ = (sa.Index("ix_core_runs_account_run_on", "account", "run_on"),)

    id: int | None = Field(default=None, primary_key=True)
    account: str = Field(default="core", sa_column_kwargs={"server_default": "core"})
    run_on: date
    monthly: bool
    # Orders were placed (or the plan was legitimately empty). A halted run is
    # never executed, so it neither ends the month nor counts for the gate.
    executed: bool
    equity: float
    cash: float
    orders: int
    halted: str | None = None
    screen_as_of: date | None = None
    notes: list[Any] = Field(
        default_factory=list,
        sa_column=sa.Column("notes", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
    )
    recorded_at: datetime = Field(sa_type=sa.DateTime(timezone=True))


class MinuteBar(SQLModel, table=True):
    """One raw SIP minute bar (regular session) around an event: the intraday
    entry study's prices and, later, the slippage model's arrival prices."""

    __tablename__ = "minute_bars"

    symbol: str = Field(primary_key=True)
    ts: datetime = Field(primary_key=True, sa_type=sa.DateTime(timezone=True))
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None


class BackfillProgress(SQLModel, table=True):
    """One completed unit (a day, a quarter, a company) of a resumable backfill."""

    __tablename__ = "backfill_progress"

    task: str = Field(primary_key=True)
    unit: str = Field(primary_key=True)
    items: int
    done_at: datetime = Field(sa_type=sa.DateTime(timezone=True))


class EpsFact(SQLModel, table=True):
    """One reported earnings-per-share value from XBRL, with the date it was filed:
    the input to standardized unexpected earnings, known only from ``filed``."""

    __tablename__ = "eps_facts"
    __table_args__ = (sa.Index("ix_eps_facts_cik_filed", "cik", "filed"),)

    cik: int = Field(primary_key=True)
    concept: str = Field(primary_key=True)
    start: date = Field(primary_key=True)
    end: date = Field(primary_key=True)
    accn: str = Field(primary_key=True)
    val: float
    form: str
    fp: str | None = None
    fy: int | None = None
    filed: date


class EtfHolding(SQLModel, table=True):
    """One equity holding of a halal index ETF from an N-PORT filing, dated by
    the filing (when it became public), not only by the period it reports."""

    __tablename__ = "etf_holdings"
    __table_args__ = (sa.Index("ix_etf_holdings_etf_filed", "etf", "filed"),)

    id: int | None = Field(default=None, primary_key=True)
    etf: str
    filed: date
    period_end: date
    ticker: str | None = None
    name: str
    cusip: str
    weight_pct: float


class TickerCik(SQLModel, table=True):
    """A ticker SEC's current ticker file does not list, matched to its filer by
    name (compliance/delisted.py). ``status`` says whether it was: mapped,
    fund (an ETF or fund, never a company), no_name, ambiguous, no_match."""

    __tablename__ = "ticker_ciks"

    symbol: str = Field(primary_key=True)
    status: str
    cik: int | None = None
    asset_name: str | None = None
    filer_name: str | None = None
    matched_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class MonthlyBar(SQLModel, table=True):
    """One raw monthly SIP bar per (symbol, month), listed and delisted stocks
    alike: the input to the point-in-time liquidity universe (data/universe.py)."""

    __tablename__ = "monthly_bars"

    symbol: str = Field(primary_key=True)
    month: date = Field(primary_key=True)  # first of the month
    close: float
    volume: float
    vwap: float | None = None


class AccountSnapshot(SQLModel, table=True):
    """The newest value of one broker account (portfolio/snapshots.py): equity,
    cash, the previous close's equity and its positions. Overwritten each minute."""

    __tablename__ = "account_snapshots"

    account: str = Field(primary_key=True)
    taken_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    equity: float
    cash: float
    last_equity: float | None = None
    positions: list[Any] = Field(
        default_factory=list, sa_column=sa.Column("positions", JSONB, nullable=False)
    )


class Quote(SQLModel, table=True):
    """The newest price of a symbol and its previous close (portfolio/snapshots.py)."""

    __tablename__ = "quotes"

    symbol: str = Field(primary_key=True)
    taken_at: datetime = Field(sa_type=sa.DateTime(timezone=True))
    price: float
    prev_close: float | None = None
