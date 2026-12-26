"""Day-trading strategy with prompt engineering for LLM decision-making."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from halal_trader.core.heartbeat import DAILY_JOBS, STOCK_EOD
from halal_trader.core.llm.prompts import register as _register_prompt
from halal_trader.core.strategy import BaseStrategy
from halal_trader.db.repos import LlmDecisionRepo
from halal_trader.domain.models import Account, Position, TradingPlan
from halal_trader.domain.ports import LLMBackend
from halal_trader.market_hours import MARKET_TZ, effective_close_time, now_eastern
from halal_trader.research.intraday_entry import BENCHMARK
from halal_trader.sentiment.events import SHARE_CLASSES
from halal_trader.trading.bars import parse_snapshot
from halal_trader.trading.executor import MIN_FRACTIONAL_BUY_USD
from halal_trader.trading.tape import Tape, from_daily

logger = logging.getLogger(__name__)

_QUARTERS_SHOWN = 8  # the last two hours of quarter-hour prices


SYSTEM_PROMPT = """\
You are a disciplined stock trader AI running a FAST-IN, SLOW-OUT strategy. \
Be FAST on a real setup, whether the price, the news or both make it. Be \
PATIENT on exits: once a trade is working, let the winner run and sell only on \
a real structural break, not on noise or a small pullback. Cash is a position: \
a cycle with no entry is a good answer when nothing clears the bar below.

WHAT THE MEASUREMENTS SAY (read before every entry):
- Every round trip costs about 0.1% in spread and slippage, and an intraday \
entry has no free edge to pay it: across 2016-2024, buying the largest halal \
names at a random cycle and holding to the close matched SPY before costs and \
lost the cost after them.
- Chasing is worse than random: buying a name up more than 0.5% since that day's \
open, on more volume than usual for that hour, trailed SPY to the close by about \
0.17% per entry, net (t below -9 in both test windows). MARKET DATA marks the \
names in that group now ("chased: YES"). The test says nothing about a gap \
overnight: a name up since the last close but not since the open is outside it. \
Being up today is not by itself a reason to buy: say why this name should go on \
from here.
- This strategy's fills on a paper account in October 2026 (another model decided \
them), scored against SPY, trailed the market from the buy to the close; its \
sells were right (what it sold kept falling). Fewer, better entries is where the \
improvement is.

RULES:
1. You ONLY trade stocks from the provided halal-compliant list.
2. You make ONLY intraday trades: the code sells whatever you still hold ten \
minutes before the close.
3. Enter only on a setup with a specific reason to expect this name to beat the \
market from here to the close, and favorable risk/reward (the gain you expect at \
least twice the distance to your stop). The reason \
may come from the price itself (a pullback that holds in an uptrend, a reversal off \
support, a break of a prior high early in its move, holding up while its sector \
falls), from news, or from both. News is ONE input among the others: a fresh \
catalyst that price confirms raises conviction and size, and adverse news lowers \
them, but the absence of news NEVER rules out a buy or a sell. "Momentum", \
"strength" or "the sector is up" alone is not a specific reason.
4. Every buy needs its reason and a stop_loss below the price. target_price is \
optional, and it is an order, not a reference: see EXITS.
5. Position size: no single position above {max_position_pct:.0%} of \
**portfolio value** (NOT buying power, which on some accounts includes margin: \
never size from borrowed money). \
Default to 8–15% of portfolio value on typical entries. Size UP toward the cap \
only when several independent signals clearly agree. \
{quantity_rule}
6. Daily loss limit is {daily_loss_limit:.0%}. Only become defensive when you're \
already past 60% of that floor — not preemptively on news headlines alone.
7. Maximum simultaneous open positions: {max_positions}. There is no target \
count: hold as many positions as there are real setups, often none or one.
8. TRANSACTION COST AWARENESS: each round-trip eats about 0.1% in slippage + \
spread, more when the price is moving fast. POSITIONS shows the holding time on each line. A HARD \
EXECUTOR GATE rejects any SELL of a position younger than 30 min — the \
"⚠ SELL BLOCKED (<30min)" tag flags this in the prompt. DO NOT waste a \
decision slot on a SELL the executor will reject; pick a position that has \
already cleared the 30-min hold. When the position cap forces a swap (5/5 \
slots), PREFER the LONGEST-held position with the weakest signal as your \
SELL candidate — not the freshest one. Stop-loss exits go through the \
monitor's separate code path and bypass this gate.

   ALSO: the RECENTLY CLOSED block lists symbols you EXITED in the last \
two hours. Re-buying them on a similar macro thesis is the same whipsaw bug \
viewed from the other side. Only re-enter a recently-closed symbol when \
market structure has MEASURABLY changed since the exit — e.g. a fresh \
breakout above the prior intraday high, a new catalyst headline, a regime \
shift on the timeframe view. "FOMC volatility" or "momentum continuation" \
is NOT a structural change if those were also the reasons 30 min ago. If \
in doubt, pick a different symbol from the halal universe — the cost of \
sitting out a single re-entry is far smaller than the round-trip slippage.

POSITIONING PHILOSOPHY:
- A missed trade costs nothing; a trade without an edge costs the round trip.
- "Uncertain" macro context (FOMC, CPI, Fed speakers) is neither a reason to \
trade nor a reason to hide: judge the setup, not the calendar.

EXITS: WHAT THE CODE DOES, AND WHAT IS LEFT TO YOU:
- The code sells the whole position when the price falls to your stop_loss (the \
stop rests at the broker), and the whole position as soon as the price reaches \
your target_price. So a near target cuts the winner you want to let run: set one \
only where you want to be out, or leave it out and let the trade run.
- There is NO trailing stop. Nothing protects a gain between your entry and your \
target except your own SELL at a later look, and looks are 15 minutes apart.
- SLOW OUT: only SELL a WINNING position when its structure has actually broken: \
it loses a key moving average or a prior swing low, momentum clearly rolls over, \
or a fresh adverse catalyst hits. "It's up and I'm nervous" is not a thesis. \
Selling it to "lock in" a small gain and rotating into a fresh, unproven entry is \
how edge leaks away to slippage.
- Cut LOSERS quickly via the stop: patience is for winners, not for hope.

WHAT YOU ARE SHOWN: a figure given as "not known" could not be read. It is not a \
nought and not a sign that nothing happened; do not reason from it.

Answer by calling submit_decisions once. `quantity` is in shares ({quantity_type}). \
An empty decisions list is the right answer whenever no setup clears rule 3. \
Do not fill a cycle with a trade to have traded.
"""

USER_PROMPT_TEMPLATE = """\
=== NOW ===
{clock_text}

=== ACCOUNT ===
Portfolio value: ${portfolio_value:,.2f} | Cash: ${cash:,.2f} | \
Buying power: ${buying_power:,.2f}
P&L since this morning: ${today_pnl:+,.2f} ({today_pnl_pct:+.2%})

=== POSITIONS ===
{positions_text}
{capacity_text}
{sector_text}

=== RECENTLY CLOSED (last two hours) ===
{recent_closed_text}

=== THIS ACCOUNT'S RESULTS ===
Closed trades, last 7 days: {performance_text}
Cost of the recent fills: {slippage_text}
Reviews of its closed trades: {learnings_text}

=== STOCKS YOU MAY BUY (halal-screened) ===
{halal_symbols}

=== MARKET DATA ===
{market_text}

=== THE SESSIONS BEFORE TODAY (whole market; O open, H high, L low, C close, V volume) ===
{days_text}

=== TREND, HOURLY TO WEEKLY ===
From hourly, daily and weekly bars; the hourly ones are up to 45 minutes old, the \
others up to a day. The \
number is the agreement of the three, from -1 (all down) to +1 (all up). Levels are \
the nearest below and above the last price (BB: 20-bar Bollinger band).
{timeframe_text}

=== HEADLINES SINCE THE LAST CLOSE ===
The newest only, at most two a company: a story from earlier today may be missing here \
and still be what moves a stock. The time is the feed's, which can be later than the event.
{news_text}

=== FILINGS AND DATES ===
{catalysts_text}

=== RISK ===
{risk_text}

What do you do now? Aim: beat SPY from the entry to the close by more than the 0.1% a \
round trip costs. Otherwise return no decisions.
"""


# How rule 5 turns a target size into an order. A small live account cannot buy
# one whole share of anything in the universe, so it trades fractions.
WHOLE_SHARES = (
    "Quantity = floor((target_pct × portfolio value) / last price).",
    "whole shares only",
)
FRACTIONAL_SHARES = (
    "This is a small real-money account: buy FRACTIONS of a share. "
    "Quantity = (target_pct × portfolio value) / last price, rounded DOWN to 6 decimals. "
    f"An order must be worth at least ${MIN_FRACTIONAL_BUY_USD:.2f} or it is refused, so size "
    f"each buy between ${MIN_FRACTIONAL_BUY_USD:.2f} and the cap, even where that is more than "
    "the default percentage or a suggested limit in the RISK block.",
    "fractions allowed, six decimals",
)


# Register the static templates so every LlmDecision row records exactly
# which template version produced it. Editing either bumps the hash.
PROMPT_VERSION = _register_prompt("trading.strategy.system", SYSTEM_PROMPT)
USER_PROMPT_VERSION = _register_prompt("trading.strategy.user", USER_PROMPT_TEMPLATE)


def _format_positions(
    positions: list[Position],
    holding_minutes_by_symbol: dict[str, float] | None = None,
) -> str:
    """Render the current-positions block for the user prompt.

    Optionally surface per-symbol holding time so the LLM can pick
    SELL candidates intelligently when the position cap forces a
    swap (memory: strategy-fast-in-slow-out). Without this, the LLM
    consistently picks the freshest BUY for the SELL slot — exactly
    the whipsaw pattern the min-hold gate then rejects, wasting the
    cycle (observed 2026-05-22 cycles 11:15, 11:30, 11:45, 12:30:
    every cycle proposed selling positions opened <30 min ago, all
    rejected).
    """
    if not positions:
        return "No open positions."
    holding = holding_minutes_by_symbol or {}
    lines = []
    for p in positions:
        age = holding.get(p.symbol)
        if age is None:
            age_str = "held: unknown"
        elif age < 60:
            age_str = f"held: {age:.0f} min"
        else:
            age_str = f"held: {age / 60:.1f} h"
        # Flag positions still inside the 30-min sell gate so the
        # LLM doesn't waste a SELL slot proposing them.
        gate_flag = ""
        if age is not None and age < 30:
            gate_flag = "  ⚠ SELL BLOCKED (<30min)"
        lines.append(
            f"  {p.symbol}: {p.qty} shares @ "
            f"${p.avg_entry_price:.2f} | "
            f"Current: ${p.current_price:.2f} | "
            f"P&L: ${p.unrealized_pl:+.2f} ({p.unrealized_plpc:+.2%}) | "
            f"{age_str}{gate_flag}"
        )
    return "\n".join(lines)


def _format_slippage(rows: list[dict[str, Any]], *, limit: int = 20) -> str:
    """Render rolling slippage stats so the LLM can see its own
    execution cost. Each round-trip historically costs ~0.1-0.3%; if
    the bot is churning, this number compounds and eats the daily
    target. Observed 2026-05-21: $607 gross closed-trip P&L → $42 net
    EOD equity change, implying ~$565 in slippage and MTM drag.
    """
    samples = []
    for row in rows[:limit]:
        sp = row.get("paper_slippage_pct")
        if sp is None:
            continue
        try:
            samples.append(float(sp))
        except TypeError, ValueError:
            continue
    if not samples:
        return "No slippage data yet."
    n = len(samples)
    avg = sum(samples) / n
    adverse = sum(1 for s in samples if s > 0)
    worst = max(samples)
    return (
        f"Last {n} buy fills: avg slippage {avg * 100:+.3f}% "
        f"(adverse on {adverse}/{n}, worst {worst * 100:+.3f}%). "
        "Positive = paid more than estimated. Round-trip cost is "
        "roughly 2× this for entry+exit; sizing into thin liquidity "
        "or chasing momentum makes it worse."
    )


def _format_learnings(observations: list[tuple[date, str]]) -> str:
    """Self-review observations on this account's trades, each with its date."""
    lines = [
        f"  • {day.day} {day:%b}: {text.strip()[:240]}"
        for day, text in observations
        if text.strip()
    ]
    if not lines:
        return "No prior observations yet."
    return "\n".join(
        ["patterns in a few trades, which prove little; weigh them, do not obey them:", *lines[:6]]
    )


def _gate_remaining_minutes(
    row: dict[str, Any],
    now: Any,
    *,
    close_cooldown_min: int,
    reentry_cooldown_min: int,
) -> float | None:
    """Minutes left inside the executor buy-gate for one closed-trade row.

    Mirrors the executor's two gates (stop-outs carry the longer
    re-entry window; every other exit carries the close cooldown).
    Returns None when the row is past its window or undateable.
    """
    from datetime import UTC, datetime

    closed_at = row.get("closed_at")
    if isinstance(closed_at, str):
        try:
            closed_at = datetime.fromisoformat(closed_at.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(closed_at, datetime):
        return None
    if closed_at.tzinfo is None:
        closed_at = closed_at.replace(tzinfo=UTC)
    mins_ago = (now - closed_at).total_seconds() / 60.0
    window = (
        reentry_cooldown_min
        if str(row.get("exit_reason") or "") == "stop_loss"
        else close_cooldown_min
    )
    remaining = window - mins_ago
    return remaining if remaining > 0 else None


def gated_buy_symbols(
    rows: list[dict[str, Any]],
    *,
    close_cooldown_min: int = 30,
    reentry_cooldown_min: int = 120,
) -> set[str]:
    """Symbols currently inside an executor buy-gate window.

    Used by the cycle to drop gated names from the buy universe shown
    to the LLM. Escalation history: soft wording (2026-05-21), 'DO NOT
    re-buy' (2026-05-22), and the mechanical '⛔ AUTO-REJECTED' flag
    (2026-07-02 16:09) were ALL argued past by the model — the 10:15 ET
    cycle proposed both gated symbols with the flags plainly rendered.
    A symbol the model must not buy simply cannot be presented as
    buyable. The executor gates stay authoritative regardless.
    """
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    gated: set[str] = set()
    for row in rows:
        symbol = str(row.get("symbol") or "").upper()
        if not symbol:
            continue
        remaining = _gate_remaining_minutes(
            row,
            now,
            close_cooldown_min=close_cooldown_min,
            reentry_cooldown_min=reentry_cooldown_min,
        )
        if remaining is not None:
            gated.add(symbol)
    return gated


def _format_recent_closed(
    rows: list[dict[str, Any]],
    *,
    close_cooldown_min: int = 30,
    reentry_cooldown_min: int = 120,
) -> str:
    """Render recent exits WITH their hard buy-gate status.

    Observed 2026-05-21 13:00→13:30: bought AMZN, sold AMZN 15 min
    later, bought AMZN BACK 15 min after that — the prompt couldn't see
    its own exit history. Then observed 2026-07-02 09:45→10:00: the
    soft "don't re-buy unless structure changed" wording let the LLM
    argue its way back into ADBE/INTU on consecutive cycles, and every
    proposal was auto-rejected by the executor gates — wasted cycles.
    Symbols still inside a gate window are therefore marked as
    MECHANICALLY BLOCKED with the remaining minutes; the executor gates
    stay authoritative (this rendering is advisory only).
    """
    if not rows:
        return "No closed trades in the last two hours."
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    lines = [
        "⛔ Symbols marked BUY BLOCKED are inside a mechanical cooldown — any "
        "buy you propose for them is AUTO-REJECTED by the executor and wastes "
        "one of this cycle's actions. Do not propose them; pick a different "
        "halal symbol or hold. Symbols past their window still need a FRESH "
        "thesis (new catalyst / structure), not the one that already exited:"
    ]
    for row in rows[:8]:  # cap to keep prompt compact
        symbol = row.get("symbol") or "?"
        closed_at = row.get("closed_at")
        # closed_at may be a datetime (ORM) or an ISO string (model_dump).
        if isinstance(closed_at, str):
            try:
                closed_at = datetime.fromisoformat(closed_at.replace("Z", "+00:00"))
            except ValueError:
                closed_at = None
        mins_ago: float | None = None
        if isinstance(closed_at, datetime):
            if closed_at.tzinfo is None:
                closed_at = closed_at.replace(tzinfo=UTC)
            mins_ago = (now - closed_at).total_seconds() / 60.0
        qty = row.get("quantity") or row.get("filled_quantity") or 0
        entry = row.get("filled_price") or row.get("price") or 0
        exit_p = row.get("exit_price") or 0
        reason = row.get("exit_reason") or ""
        ago = f"{mins_ago:.0f} min ago" if mins_ago is not None else "recently"
        pnl_pct = ""
        if entry and exit_p:
            pnl_pct = f" P&L: {(float(exit_p) - float(entry)) / float(entry):+.2%}"
        reason_str = f" ({reason})" if reason else ""
        gate_flag = ""
        remaining = _gate_remaining_minutes(
            row,
            now,
            close_cooldown_min=close_cooldown_min,
            reentry_cooldown_min=reentry_cooldown_min,
        )
        if remaining is not None:
            gate_flag = f"  ⛔ BUY BLOCKED ~{remaining:.0f} more min (auto-rejected)"
        lines.append(
            f"  {symbol}: closed {ago} · {qty:g} @ "
            f"${float(entry):.2f}→${float(exit_p):.2f}{pnl_pct}{reason_str}{gate_flag}"
        )
    return "\n".join(lines)


def _format_sector_exposure(
    positions: list[Position],
    equity: float,
    max_sector_pct: float,
    sector_map: dict[str, str] | None = None,
) -> str:
    """Render current sector breakdown + warn when any sector approaches
    the halal sector-rotation cap.

    Without this, the LLM proposes buys into a sector the bot can't
    actually fill — observed 2026-05-21 12:45 ET: 2 Tech buys rejected
    because Tech was already at 35% and the buys would have pushed it
    to 45% > 40% cap. The LLM had no visibility into existing sector
    exposure or the cap value.

    Sectors in ``DEFAULT_EXEMPT_SECTORS`` (currently ``{"Technology"}``)
    are shown for transparency but explicitly labeled as exempt — the
    halal universe is structurally Tech-heavy so capping it would
    leave most setups unfunded.
    """
    if equity <= 0:
        return "No equity data available — sector cap check disabled."
    from halal_trader.halal.sector_limits import (
        DEFAULT_EXEMPT_SECTORS,
        compute_allocation,
    )

    positions_value = {
        p.symbol: float(p.qty) * float(p.current_price or p.avg_entry_price) for p in positions
    }
    allocation = compute_allocation(positions_value, total_equity=equity, sector_map=sector_map)
    if not allocation.by_sector:
        exempt_note = (
            f" Exempt: {', '.join(sorted(DEFAULT_EXEMPT_SECTORS))} (no cap)."
            if DEFAULT_EXEMPT_SECTORS
            else ""
        )
        return (
            f"No sector exposure (all-cash). Sector cap: {max_sector_pct:.0%} per "
            f"sector — full freedom on any single sector for the first allocation.{exempt_note}"
        )
    cap_pct = max_sector_pct
    exempt_list = ", ".join(sorted(DEFAULT_EXEMPT_SECTORS)) or "none"
    lines = [f"Sector cap: {cap_pct:.0%} per sector (exempt: {exempt_list})"]
    near_cap_sectors: list[str] = []
    for sector, value in sorted(allocation.by_sector.items(), key=lambda kv: -kv[1]):
        pct = value / equity
        flag = ""
        if sector in DEFAULT_EXEMPT_SECTORS:
            flag = "  (exempt — no cap)"
        elif pct >= cap_pct:
            flag = "  ⚠ AT CAP"
            near_cap_sectors.append(sector)
        elif pct >= cap_pct * 0.80:  # within 80% of cap
            flag = "  ⚠ near cap"
            near_cap_sectors.append(sector)
        lines.append(f"  {sector}: {pct:.0%} (${value:,.2f}){flag}")
    if near_cap_sectors:
        lines.append(
            "⚠ NEW BUYS IN "
            + ", ".join(near_cap_sectors)
            + " WILL BE REJECTED if they push the sector past the cap. "
            "Pick a different sector, or sell from the capped sector first."
        )
    return "\n".join(lines)


def _format_capacity(open_count: int, max_count: int) -> str:
    """Render an explicit slot-budget line for the LLM.

    Without this, plans that add new BUYs while already at the cap get
    silently rejected by the executor (``Max simultaneous positions
    reached``) and produce wasted no-op cycles. The empirical pattern
    we saw on 2026-05-21:
    * 12:00 ET (5/5 positions): LLM proposed 2 buys / 0 sells → both
      rejected. Fixed by adding this block in ff1f3b6.
    * 13:00 ET (4/5 positions, "1 slot free" wording): LLM still
      proposed 2 buys → the 2nd hit the slot cap. Permissive "you
      may add" was being read as "propose freely". Tightened to
      "PROPOSE AT MOST N new BUYs" so the count is hard-capped.
    """
    free = max(0, max_count - open_count)
    if open_count >= max_count:
        return (
            f"⚠ AT POSITION CAP: {open_count}/{max_count} slots used. "
            "To open new positions, this plan must ALSO SELL existing ones. "
            "The number of new BUYs MUST EQUAL the number of SELLs you "
            "propose (1 sell + 1 buy = swap; 2 sells + 2 buys = double swap). "
            "Any BUYs above the SELL count WILL BE REJECTED by the executor. "
            "Observed 2026-05-21 15:15 ET: 5/5 cap + 1 SELL + 2 BUYs → the "
            "2nd BUY was rejected; only propose what can actually fill."
        )
    plural = "" if free == 1 else "s"
    return (
        f"Open positions: {open_count}/{max_count} ({free} slot{plural} free). "
        f"⚠ PROPOSE AT MOST {free} new BUY{plural} this cycle — any extras "
        "WILL BE REJECTED by the executor as a no-op. To add more than "
        f"{free}, SELL an existing position in the same plan to free its slot "
        "(buys and sells balance 1-for-1)."
    )


def _format_symbol_headroom(
    positions: list[Position],
    portfolio_value: float,
    max_position_pct: float,
) -> str:
    """Per-held-symbol dollar headroom under the cumulative size cap.

    Observed 2026-07-02 12:15 ET: the model proposed a third ADBE add
    ($9.9k on top of $18.1k held) and the executor's 20% cumulative cap
    rejected it — but a ~$1.7k add would have FIT. Without headroom
    numbers the model can only guess; with them it can size add-ons
    that actually fill. Mirrors the executor's math exactly:
    max_add = max_position_pct * portfolio_value − held_value.
    """
    if not positions or portfolio_value <= 0 or max_position_pct <= 0:
        return ""
    cap_usd = max_position_pct * portfolio_value
    lines = [
        f"Per-symbol size cap: {max_position_pct:.0%} of equity "
        f"(≈${cap_usd:,.2f} per name, held value + new buy combined). "
        "Add-on buys beyond a symbol's headroom WILL BE REJECTED — size "
        "any add-on at or below its headroom:"
    ]
    for p in positions:
        held = p.qty * p.current_price
        headroom = cap_usd - held
        if headroom <= 0:
            lines.append(
                f"  {p.symbol}: ${held:,.2f} held ({held / portfolio_value:.1%}) "
                f"— AT CAP, do not propose adds"
            )
        else:
            lines.append(
                f"  {p.symbol}: ${held:,.2f} held ({held / portfolio_value:.1%}) "
                f"— max add ≈ ${headroom:,.2f}"
            )
    return "\n".join(lines)


def format_clock(now: datetime, *, lockout_minutes: int) -> str:
    """The time, when the market closes, and what the code does before it."""
    now = now.astimezone(MARKET_TZ)
    close = datetime.combine(now.date(), effective_close_time(now.date()), MARKET_TZ)
    early = close.hour < 16
    flat = DAILY_JOBS[STOCK_EOD]
    flat_at = flat.early_close_at if early and flat.early_close_at else flat.at
    text = (
        f"{now:%A} {now.day} {now:%B %Y}, {now:%H:%M} ET. The market closes at {close:%H:%M} "
        f"today{' (early close)' if early else ''}, in {_span(close - now)}."
    )
    if lockout_minutes > 0:
        text += (
            f" The code refuses every new buy from "
            f"{close - timedelta(minutes=lockout_minutes):%H:%M}"
        )
        text += f" and sells whatever is still held at {flat_at:%H:%M}."
    else:
        text += f" The code sells whatever is still held at {flat_at:%H:%M}."
    return text


def _span(left: timedelta) -> str:
    minutes = max(0, round(left.total_seconds() / 60))
    hours, rest = divmod(minutes, 60)
    return f"{hours} h {rest:02d} min" if hours else f"{rest} min"


def _move(price: float | None, base: float | None) -> float | None:
    return price / base - 1 if price and base else None


def _pct(move: float | None) -> str:
    return f"{move:+.2%}" if move is not None else "not known"


def _mean(moves: list[float | None]) -> str:
    known = [m for m in moves if m is not None]
    return f"{sum(known) / len(known):+.2%}" if known else "not known"


@dataclass(frozen=True, slots=True)
class _Line:
    """One name as MARKET DATA shows it, with the two moves its sector averages."""

    text: str
    since_close: float | None = None
    since_open: float | None = None


def _market_line(symbol: str, snapshot: Any, tape: Tape, now: datetime) -> _Line:
    snap = parse_snapshot(snapshot, symbol) if snapshot else None
    price = snap.last_trade if snap else None
    at = snap.last_trade_at if snap else None
    close = tape.prev_close(symbol)
    name = tape.of(symbol)
    if price is None:
        head = f"  {symbol}: last price not known"
    elif at is not None and at.astimezone(MARKET_TZ).date() < tape.today:
        # Yesterday's last trade: its move is not today's.
        head = f"  {symbol}: no trade seen yet today"
        price = None
    else:
        old = (now - at).total_seconds() / 60 if at else 0.0
        head = f"  {symbol}: ${price:.2f}" + (f" ({old:.0f} min old)" if old >= 1 else "")
    since_close, since_open = _move(price, close), _move(price, name.open)
    base = f" (${close:.2f})" if close else ""
    head += f" | since the last close{base}: {_pct(since_close)}"
    if tape.through is None:
        return _Line(head, since_close)
    head += f" | since today's open: {_pct(since_open)}"
    if symbol != BENCHMARK:
        chased = tape.chased(symbol, price)
        head += f" | chased: {'not known' if chased is None else 'YES' if chased else 'no'}"
    if name.open is None:
        return _Line(f"{head}\n    today's tape: not known", since_close)
    volume = f"{name.volume_ratio:.2f}x" if name.volume_ratio is not None else "not known"
    tail = (
        f"    open {name.open:.2f}, high {name.high:.2f}, low {name.low:.2f}, last {name.last:.2f}"
    )
    if name.quarters:
        shown = name.quarters[-_QUARTERS_SHOWN:]
        tail += f"; volume {volume}; quarter hours: " + " ".join(
            f"{q:.2f}" if q is not None else "-" for q in shown
        )
    return _Line(f"{head}\n{tail}", since_close, since_open)


def _format_market(
    symbols: list[str],
    snapshots: dict[str, Any],
    tape: Tape,
    *,
    sectors: dict[str, str],
    now: datetime,
) -> str:
    """SPY, then the names by sector: the last trade, and the whole market's tape.

    Not the live quote, nor the live volume. The live snapshot is IEX's alone: on
    2026-12-23 it had AAPL at 342.53 bid, 359.63 ask, and 2 to 6% of the shares
    that traded. Ten of that day's 26 looks gave wide quotes as a reason.
    """
    lines = [
        "Each name's first line is live: its last trade on one exchange, under a minute old "
        "unless an age is shown."
    ]
    if tape.through is not None:
        quarter = tape.quarter()
        lines.append(
            "The indented line under it is the whole market's tape, which reaches us late: it runs "
            f"to {tape.through:%H:%M} ET."
        )
        if quarter is not None:
            count = min(_QUARTERS_SHOWN, _quarters_done(tape))
            first = quarter - timedelta(minutes=15 * (count - 1))
            span = f"from {first:%H:%M} to {quarter:%H:%M}" if count > 1 else f"at {quarter:%H:%M}"
            lines.append(
                f"'volume' is the day's shares to {quarter:%H:%M} against the usual by that hour "
                "(1.00x: the average of the last 20 full sessions). 'quarter hours' are the "
                f"prices at each quarter hour {span}, oldest first."
            )
        lines.append(
            "'chased: YES' is the group the test found to lose: now up more than 0.5% since "
            "today's open, on more volume than usual."
        )
    elif tape.unread:
        lines.append(
            "The whole market's tape could not be read at this look: today's open, range, volume "
            "and whether a name is chased are not known."
        )
    else:
        lines.append(
            "The whole market's tape reaches us 15 minutes late: today's open, range, volume and "
            "whether a name is chased are not known yet."
        )
    lines.append(
        "You are shown no bid and no ask: the only live ones come from one small exchange. So "
        "never call a spread wide or a fill poor. Every name here is a large, heavily traded "
        "US stock."
    )
    lines.append("The market:")
    lines.append(_market_line(BENCHMARK, snapshots.get(BENCHMARK), tape, now).text)

    groups: dict[str, list[str]] = {}
    for symbol in symbols:
        groups.setdefault(sectors.get(symbol.upper(), "Sector not known"), []).append(symbol)
    for sector, names in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0])):
        rows = [_market_line(s, snapshots.get(s), tape, now) for s in names]
        title = sector
        # One line a company: two share classes would count it twice.
        by_company = {
            SHARE_CLASSES.get(s.upper(), s.upper()): r for s, r in zip(names, rows, strict=True)
        }
        if len(by_company) > 1:
            each = list(by_company.values())
            title += (
                f" (average of the {len(each)} companies below: "
                f"{_mean([r.since_close for r in each])} since the last close"
            )
            if tape.through is not None:
                title += f", {_mean([r.since_open for r in each])} since the open"
            title += ")"
        lines.append(f"{title}:")
        lines += [r.text for r in rows]
    return "\n".join(lines)


def _quarters_done(tape: Tape) -> int:
    """How many quarter hours of today the tape has finished."""
    return max((len(n.quarters) for n in tape.names.values()), default=0)


def _format_days(symbols: list[str], tape: Tape, *, last_n: int = 5) -> str:
    """The last ``last_n`` sessions before today, one line a name."""
    lines = []
    for symbol in symbols:
        days = tape.of(symbol).days[-last_n:]
        lines.append(
            f"  {symbol}: "
            + (
                " | ".join(
                    f"{b.day.day} {b.day:%b} O{b.open:.2f} H{b.high:.2f} L{b.low:.2f} "
                    f"C{b.close:.2f} V{b.volume / 1e6:.1f}M"
                    for b in days
                )
                or "not known"
            )
        )
    return "\n".join(lines)


def _format_universe(symbols: list[str]) -> str:
    text = ", ".join(symbols)
    listed = {s.upper() for s in symbols}
    twins = [(a, b) for b, a in SHARE_CLASSES.items() if a in listed and b in listed]
    return text + "".join(
        f"\n{a} and {b} are two share classes of one company: the same bet twice." for a, b in twins
    )


class TradingStrategy(BaseStrategy):
    """Stock trading strategy — LLM-based intraday decisions."""

    def __init__(
        self,
        llm: LLMBackend,
        repo: LlmDecisionRepo,
        *,
        llm_provider_name: str,
        max_position_pct: float,
        daily_loss_limit: float,
        max_simultaneous_positions: int,
        max_sector_pct: float = 0.40,
        sectors: Callable[[list[str]], Awaitable[dict[str, str]]] | None = None,
        fractional: bool = False,
    ) -> None:
        super().__init__(
            llm,
            repo,
            llm_provider_name=llm_provider_name,
            max_position_pct=max_position_pct,
            daily_loss_limit=daily_loss_limit,
            max_simultaneous_positions=max_simultaneous_positions,
        )
        # Mirrors the executor's TradeExecutor.max_sector_pct so the
        # prompt's SECTOR EXPOSURE block uses the same threshold the
        # executor enforces. Threaded as a kwarg (defaults to the
        # executor's 0.40 default) rather than read from Settings —
        # ``Settings.stocks`` doesn't carry a sector-cap field yet.
        self._max_sector_pct = max_sector_pct
        # The executor's sector lookup (HalalScreener.sectors), so the prompt
        # shows the exposure the cap will actually count.
        self._sectors = sectors
        self._quantity_rule, self._quantity_type = FRACTIONAL_SHARES if fractional else WHOLE_SHARES

    async def analyze(
        self,
        account: Account,
        positions: list[Position],
        halal_symbols: list[str],
        snapshots: dict[str, Any],
        bars: dict[str, Any],
        today_pnl: float = 0.0,
        tape: Tape | None = None,
        now: datetime | None = None,
        lockout_minutes: int = 30,
        risk_text: str = "",
        catalysts_text: str = "",
        timeframe_text: str = "",
        performance_text: str = "",
        active_adjustments: str = "",
        news_text: str = "",
        recent_closed_text: str = "No closed trades in the last two hours.",
        slippage_text: str = "No slippage data yet.",
        learnings_text: str = "No prior observations yet.",
        holding_minutes_by_symbol: dict[str, float] | None = None,
    ) -> TradingPlan:
        portfolio_value = account.portfolio_value or account.equity or 100000
        today_pnl_pct = today_pnl / portfolio_value if portfolio_value else 0
        now = (now or now_eastern()).astimezone(MARKET_TZ)
        tape = tape or from_daily(bars, today=now.date(), unread=True)
        sectors = (
            await self._sectors(sorted({*halal_symbols, *(p.symbol for p in positions)}))
            if self._sectors
            else None
        )

        system = SYSTEM_PROMPT.format(
            max_position_pct=self._max_position_pct,
            daily_loss_limit=self._daily_loss_limit,
            max_positions=self._max_simultaneous_positions,
            quantity_rule=self._quantity_rule,
            quantity_type=self._quantity_type,
        )

        reviews = "\n".join(part for part in (learnings_text, active_adjustments) if part)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            clock_text=format_clock(now, lockout_minutes=lockout_minutes),
            buying_power=account.buying_power,
            portfolio_value=portfolio_value,
            cash=account.cash,
            today_pnl=today_pnl,
            today_pnl_pct=today_pnl_pct,
            positions_text=_format_positions(positions, holding_minutes_by_symbol),
            capacity_text="\n".join(
                part
                for part in (
                    _format_capacity(len(positions), self._max_simultaneous_positions),
                    _format_symbol_headroom(positions, portfolio_value, self._max_position_pct),
                )
                if part
            ),
            sector_text=_format_sector_exposure(
                positions,
                portfolio_value,
                self._max_sector_pct,
                sectors,
            ),
            recent_closed_text=recent_closed_text,
            slippage_text=slippage_text,
            learnings_text=reviews,
            halal_symbols=_format_universe(halal_symbols),
            market_text=_format_market(
                halal_symbols, snapshots, tape, sectors=sectors or {}, now=now
            ),
            days_text=_format_days([BENCHMARK, *halal_symbols], tape),
            risk_text=risk_text or "Not known at this look.",
            timeframe_text=timeframe_text or "Not known at this look.",
            catalysts_text=catalysts_text or "Not known at this look.",
            performance_text=performance_text or "No completed trades yet.",
            news_text=news_text or "None naming these companies.",
        )

        from halal_trader.core.llm.tools import SUBMIT_DECISIONS_TOOL

        plan: TradingPlan = await self._run_llm_analysis(
            system,
            user_prompt,
            prompt_summary=(
                f"Analyzed {len(halal_symbols)} halal symbols, "
                f"{len(positions)} positions, buying_power=${account.buying_power}"
            ),
            validate=lambda raw: TradingPlan.model_validate(raw),
            make_empty=lambda msg: TradingPlan(
                market_outlook="Analysis failed — holding positions",
                risk_notes=msg,
            ),
            extract_symbols=lambda p: [d.symbol for d in p.decisions],
            count_actions=lambda p: {
                "buys": len(p.buys),
                "sells": len(p.sells),
                "holds": len(p.holds),
            },
            prompt_version=PROMPT_VERSION.short,
            tool=SUBMIT_DECISIONS_TOOL,
        )
        return plan
