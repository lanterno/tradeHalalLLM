"""Domain models — trading decisions, market data value objects, and portfolio state."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

# ── Broker Data (Stocks) ──────────────────────────────────────


class Account(BaseModel):
    """Brokerage account snapshot."""

    equity: float = 0.0
    buying_power: float = 0.0
    cash: float = 0.0
    portfolio_value: float = 0.0
    status: str = ""
    # Which account the keys reach, and whether it can borrow. None when the
    # adapter does not report them (the MCP server): every check that needs
    # them treats unknown as a refusal.
    account_id: str | None = None
    account_number: str | None = None
    multiplier: float | None = None  # 1 = a cash account; 2 or 4 = margin
    shorting_enabled: bool | None = None

    @property
    def effective_equity(self) -> float:
        """Best available equity figure, preferring ``equity`` over ``portfolio_value``."""
        return self.equity or self.portfolio_value


class Position(BaseModel):
    """A single open position."""

    symbol: str
    qty: float = 0.0
    avg_entry_price: float = 0.0
    current_price: float = 0.0
    unrealized_pl: float = 0.0
    unrealized_plpc: float = 0.0


class MarketClock(BaseModel):
    """Market clock status."""

    is_open: bool = False
    next_open: str = ""
    next_close: str = ""
    timestamp: datetime | None = None  # When this clock reading was taken (ET)


class Kline(BaseModel):
    """A single candlestick (kline) bar."""

    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int


# ── Trading Decisions ───────────────────────────────────────────


class TradeAction(str, Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


class TradeDecision(BaseModel):
    """A single trading decision produced by the LLM (stocks)."""

    action: TradeAction
    symbol: str
    quantity: float = Field(ge=0, description="Number of shares; a fraction on a live account")
    confidence: float = Field(ge=0.0, le=1.0, description="0-1 confidence score")
    reasoning: str = Field(description="Brief explanation of the decision")
    target_price: float | None = Field(default=None, description="Expected target price")
    stop_loss: float | None = Field(default=None, description="Suggested stop-loss price")
    # Optional setup tag — drives the SL/TP profile in core.sl_tp.
    # Older prompts that don't ask for it leave this None and fall back
    # to the UNKNOWN/legacy profile.
    setup_type: str | None = Field(
        default=None,
        description="Setup classification: breakout | mean_reversion | momentum | range",
    )


class TradingPlan(BaseModel):
    """The complete trading plan returned by the LLM for one analysis cycle."""

    decisions: list[TradeDecision] = Field(default_factory=list)
    market_outlook: str = Field(default="", description="Overall market assessment")
    risk_notes: str = Field(default="", description="Risk factors identified")

    @property
    def buys(self) -> list[TradeDecision]:
        return [d for d in self.decisions if d.action == TradeAction.BUY]

    @property
    def sells(self) -> list[TradeDecision]:
        return [d for d in self.decisions if d.action == TradeAction.SELL]

    @property
    def holds(self) -> list[TradeDecision]:
        return [d for d in self.decisions if d.action == TradeAction.HOLD]
