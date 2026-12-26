"""What the day-trader is shown of the market, the clock and its exits."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from halal_trader.config import get_settings
from halal_trader.core.llm.tools import SUBMIT_DECISIONS_TOOL
from halal_trader.data.alpaca_market import DailyBar
from halal_trader.domain.models import Account
from halal_trader.market_hours import MARKET_TZ
from halal_trader.trading.strategy import (
    SYSTEM_PROMPT,
    TradingStrategy,
    _format_days,
    _format_market,
    _format_universe,
    format_clock,
)
from halal_trader.trading.tape import NameTape, Tape

TODAY = date(2026, 12, 23)
NOW = datetime(2026, 12, 23, 10, 36, 5, tzinfo=MARKET_TZ)


def _day(day: int, close: float) -> DailyBar:
    return DailyBar(
        "NVDA", date(2026, 12, day), close - 1, close + 2, close - 2, close, 207_164_489, None, None
    )


def _snap(price: float, at: datetime = NOW) -> dict[str, Any]:
    return {"latestTrade": {"p": price, "t": at.isoformat()}, "latestQuote": {"bp": 1, "ap": 999}}


NVDA = NameTape(
    days=(_day(21, 141.44), _day(22, 134.93)),
    open=133.90,
    high=136.58,
    low=133.61,
    last=135.15,
    quarters=(135.99, 135.96, 136.35),
    volume_ratio=1.31,
)
TAPE = Tape(
    TODAY,
    through=NOW.replace(minute=21, second=0),
    names={"NVDA": NVDA, "SPY": NameTape(days=NVDA.days, open=728.51, high=731, low=726, last=728)},
)


def _market(tape: Tape = TAPE, **snaps: Any) -> str:
    return _format_market(["NVDA"], snaps, tape, sectors={"NVDA": "Technology"}, now=NOW)


def test_a_name_shows_both_its_moves_the_tape_and_the_tested_group() -> None:
    text = _market(NVDA=_snap(135.23))
    assert "it runs to 10:21 ET" in text
    line, tape = text[text.index("  NVDA:") :].splitlines()
    assert line == (
        "  NVDA: $135.23 | since the last close ($134.93): +0.22% | since today's open: +0.99% "
        "| chased: YES"
    )
    assert "open 133.90, high 136.58, low 133.61, last 135.15; volume 1.31x" in tape
    assert "135.99 135.96 136.35" in tape
    assert "from 09:45 to 10:15" in text
    assert "999" not in text  # one small exchange's quote is never shown


def test_a_gap_overnight_is_not_called_chased() -> None:
    gapped = Tape(TODAY, through=TAPE.through, names={"NVDA": NVDA})
    line = _market(gapped, NVDA=_snap(134.0))  # down on the open's scale
    assert "chased: no" in line


def test_spy_is_there_to_be_beaten() -> None:
    text = _market(NVDA=_snap(135.23), SPY=_snap(729.20))
    spy = text[text.index("  SPY:") :].splitlines()[0]
    assert "$729.20" in spy and "since today's open: +0.09%" in spy and "chased" not in spy


def test_what_is_missing_is_not_known() -> None:
    yesterday = _snap(135.0, NOW - timedelta(days=1))
    assert "no trade seen yet today" in _market(NVDA=yesterday)
    assert "last price not known" in _market()
    early = _market(Tape(TODAY, names={"NVDA": NameTape(days=NVDA.days)}), NVDA=_snap(135.23))
    assert "not known yet" in early and "+0.22%" in early and "chased:" not in early
    down = _market(Tape(TODAY, unread=True), NVDA=_snap(135.23))
    assert "could not be read" in down and "since the last close: not known" in down


def test_an_old_last_trade_says_its_age() -> None:
    assert "$135.23 (12 min old)" in _market(NVDA=_snap(135.23, NOW - timedelta(minutes=12)))
    # A slow source between the snapshots and the prompt ages every price.
    assert "$135.23 (2 min old)" in _market(NVDA=_snap(135.23, NOW - timedelta(seconds=95)))
    assert "min old" not in _market(NVDA=_snap(135.23, NOW - timedelta(seconds=40)))


def test_a_sector_shows_how_its_names_move_together() -> None:
    names = {"NVDA": NVDA, "AMD": NVDA}
    text = _format_market(
        ["NVDA", "AMD"],
        {"NVDA": _snap(133.90), "AMD": _snap(133.90 * 1.02)},
        Tape(TODAY, through=TAPE.through, names=names),
        sectors={"NVDA": "Technology", "AMD": "Technology"},
        now=NOW,
    )
    assert "Technology (average of the 2 companies below: " in text
    assert "+1.00% since the open):" in text


def test_two_share_classes_count_once_in_their_sectors_average() -> None:
    names = {"GOOG": NVDA, "GOOGL": NVDA, "META": NVDA}
    text = _format_market(
        ["GOOG", "GOOGL", "META"],
        {"GOOG": _snap(133.90 * 0.97), "GOOGL": _snap(133.90 * 0.97), "META": _snap(133.90)},
        Tape(TODAY, through=TAPE.through, names=names),
        sectors=dict.fromkeys(names, "Media"),
        now=NOW,
    )
    assert "Media (average of the 2 companies below: " in text
    assert "-1.50% since the open):" in text  # not -2.00%
    assert "  GOOG: " in text and "  GOOGL: " in text


def test_the_sessions_before_today_on_one_line() -> None:
    [line, unknown] = _format_days(["NVDA", "AMD"], TAPE).splitlines()
    assert line.endswith("| 22 Dec O133.93 H136.93 L132.93 C134.93 V207.2M")
    assert unknown == "  AMD: not known"


def test_two_share_classes_are_named_as_one_company() -> None:
    assert "one company" in _format_universe(["AAPL", "GOOG", "GOOGL"])
    assert _format_universe(["AAPL", "GOOG"]) == "AAPL, GOOG"


# ── the clock ──────────────────────────────────────────────────


def test_the_clock_on_a_half_day() -> None:
    """On 2026-12-24 at 09:45 it wrote "little time left before the early close"."""
    now = datetime(2026, 12, 24, 9, 45, 3, tzinfo=MARKET_TZ)
    assert format_clock(now, lockout_minutes=30) == (
        "Thursday 24 December 2026, 09:45 ET. The market closes at 13:00 today (early close), "
        "in 3 h 15 min. The code refuses every new buy from 12:30 and sells whatever is still "
        "held at 12:50."
    )


def test_the_clock_on_a_full_day() -> None:
    text = format_clock(NOW, lockout_minutes=30)
    assert "closes at 16:00 today, in 5 h 24 min" in text
    assert "from 15:30" in text and "held at 15:50" in text


# ── the whole prompt ───────────────────────────────────────────


async def _prompt(**kw: Any) -> tuple[str, str]:
    strategy = TradingStrategy(
        MagicMock(),
        MagicMock(),
        llm_provider_name="t",
        max_position_pct=0.2,
        daily_loss_limit=0.02,
        max_simultaneous_positions=5,
    )
    strategy._run_llm_analysis = AsyncMock()  # type: ignore[method-assign]
    account = Account(equity=10.0, portfolio_value=10.0)
    await strategy.analyze(account, [], ["NVDA"], {"NVDA": _snap(135.23)}, {}, now=NOW, **kw)
    system, user = strategy._run_llm_analysis.await_args.args
    return system, user


async def test_the_prompt_asks_for_one_thing_from_top_to_bottom() -> None:
    system, user = await _prompt(tape=TAPE)
    assert user.startswith("=== NOW ===\nWednesday 23 December 2026, 10:36 ET.")
    assert user.rstrip().endswith("Otherwise return no decisions.")
    for gone in ("1%+ daily", "MARKET REGIME", "SENTIMENT", "Fed-speak", "{", "}"):
        assert gone not in user
    assert "not known" in system


async def test_a_tape_never_read_still_shows_the_prices() -> None:
    _, user = await _prompt()
    assert "$135.23" in user and "could not be read at this look" in user


def test_the_prompt_says_what_the_code_does_with_a_target_and_a_gain() -> None:
    """The monitor sells everything at the target, and this bot's trades have no trailing
    stop. Whoever switches one on changes these words too."""
    assert get_settings().stocks.trailing_stop_activation_pct is None
    assert get_settings().stocks.reactor_places_orders is False
    assert "There is NO trailing stop" in SYSTEM_PROMPT
    assert "the whole position as soon as the price reaches" in SYSTEM_PROMPT.replace("\\\n", "")
    for untrue in ("WIDE trailing stop", "NOT a hard ceiling", "trend-break"):
        assert untrue not in SYSTEM_PROMPT
    fields = SUBMIT_DECISIONS_TOOL.input_schema["properties"]["decisions"]["items"]["properties"]
    assert "sold as soon as the price reaches it" in fields["target_price"]["description"]
    for name in ("target_price", "stop_loss"):
        assert "configured percentage" not in fields[name]["description"]


def test_the_rule_against_chasing_is_the_one_that_was_tested() -> None:
    assert "since that day's open, on more volume than usual for that hour" in SYSTEM_PROMPT
    assert "says nothing about a gap overnight" in SYSTEM_PROMPT


@pytest.mark.parametrize("words", ["Your own fills", "2x portfolio_value"])
def test_another_accounts_facts_are_not_told_as_this_ones(words: str) -> None:
    assert words not in SYSTEM_PROMPT
