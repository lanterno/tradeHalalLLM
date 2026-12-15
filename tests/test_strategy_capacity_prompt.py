"""Pin the position-cap awareness wording in the stocks user prompt.

On 2026-05-21 12:00 ET we observed a fully wasted cycle: bot held
5/5 positions, LLM proposed 2 buys + 0 sells, both rejected by the
executor's position cap. Root cause: the prompt's `Maximum
simultaneous open positions: 5` rule was static and easy to ignore.
The fix injects a dynamic CAPACITY STATUS block that calls out the
cap explicitly when reached.
"""

from __future__ import annotations

from halal_trader.trading.strategy import _format_capacity

SECTORS = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "JNJ": "Healthcare",
    "LLY": "Healthcare",
    "XOM": "Energy",
}


def test_capacity_at_cap_warns_explicitly():
    out = _format_capacity(5, 5)
    assert "AT POSITION CAP" in out
    assert "5/5" in out
    # The LLM must be told that adding a buy without a sell will fail.
    assert "REJECTED" in out
    assert "SELL" in out
    # And that # BUYs must equal # SELLs (cycle-1f3fe6fa edge case:
    # the LLM proposed 2 BUYs against 1 SELL and the 2nd hit the
    # position cap).
    assert "EQUAL" in out or "1-for-1" in out


def test_capacity_below_cap_hard_caps_proposal_count():
    """Permissive wording ("you may add") was read by the LLM as
    "propose freely" — observed 2026-05-21 13:00 ET, 4/5 positions,
    LLM proposed 2 buys and the 2nd hit the slot cap. Tighten to
    "PROPOSE AT MOST N" so the count is unambiguous."""
    out = _format_capacity(3, 5)
    assert "3/5" in out
    assert "2 slots free" in out
    assert "PROPOSE AT MOST 2" in out
    # No "AT POSITION CAP" alarm when not at cap.
    assert "AT POSITION CAP" not in out


def test_capacity_one_slot_free_uses_singular_grammar():
    out = _format_capacity(4, 5)
    assert "4/5" in out
    assert "1 slot free" in out  # singular
    assert "PROPOSE AT MOST 1 new BUY" in out  # singular BUY
    assert "AT POSITION CAP" not in out


def test_capacity_at_zero_open():
    out = _format_capacity(0, 5)
    assert "0/5" in out
    assert "5 slots free" in out
    assert "PROPOSE AT MOST 5" in out


def test_capacity_over_cap_defensive():
    """Should not crash if open_count somehow exceeds the cap."""
    out = _format_capacity(7, 5)
    assert "AT POSITION CAP" in out
    assert "7/5" in out


# ── Sector exposure ──────────────────────────────────────────


def _pos(symbol: str, qty: float, price: float):
    """Build a Position with current_price set so values are computable."""
    from halal_trader.domain.models import Position

    return Position(symbol=symbol, qty=qty, avg_entry_price=price, current_price=price)


def test_sector_exposure_empty_when_no_positions():
    from halal_trader.trading.strategy import _format_sector_exposure

    out = _format_sector_exposure([], equity=100_000, max_sector_pct=0.40, sector_map=SECTORS)
    assert "all-cash" in out
    assert "40%" in out


def test_sector_exposure_below_cap_no_warning():
    from halal_trader.trading.strategy import _format_sector_exposure

    # MSFT 10% of equity — well below 40% cap
    out = _format_sector_exposure(
        [_pos("MSFT", 50, 200)], equity=100_000, max_sector_pct=0.40, sector_map=SECTORS
    )
    assert "Technology" in out
    assert "10%" in out
    # No alarm wording when comfortably below the cap.
    assert "AT CAP" not in out
    assert "near cap" not in out
    assert "WILL BE REJECTED" not in out


def test_sector_exposure_at_cap_emits_warning():
    """Tech is exempt; use a non-exempt sector (Healthcare via JNJ) to
    exercise the AT-CAP warning."""
    from halal_trader.trading.strategy import _format_sector_exposure

    # JNJ $40k of $100k equity = exactly 40% — at cap
    out = _format_sector_exposure(
        [_pos("JNJ", 250, 160)], equity=100_000, max_sector_pct=0.40, sector_map=SECTORS
    )
    assert "AT CAP" in out
    assert "WILL BE REJECTED" in out
    assert "Healthcare" in out


def test_sector_exposure_near_cap_emits_warning():
    from halal_trader.trading.strategy import _format_sector_exposure

    # JNJ $33k of $100k = 33% — within 80% of 40% cap (>=32%)
    out = _format_sector_exposure(
        [_pos("JNJ", 206, 160)], equity=100_000, max_sector_pct=0.40, sector_map=SECTORS
    )
    assert "near cap" in out
    assert "WILL BE REJECTED" in out


def test_sector_exposure_aggregates_multiple_symbols_in_same_sector():
    """Two Healthcare symbols sum to 45% → past the cap warning fires."""
    from halal_trader.trading.strategy import _format_sector_exposure

    # JNJ 20% + LLY 25% = 45% Healthcare — over cap
    out = _format_sector_exposure(
        [_pos("JNJ", 125, 160), _pos("LLY", 50, 500)],
        equity=100_000,
        max_sector_pct=0.40,
        sector_map=SECTORS,
    )
    assert "AT CAP" in out
    assert "Healthcare" in out
    # 45% Healthcare total
    assert "45%" in out


def test_sector_exposure_marks_technology_exempt():
    """Tech positions render with "(exempt)" and never trigger the
    cap warning, even when 80%+ of portfolio."""
    from halal_trader.trading.strategy import _format_sector_exposure

    # MSFT $80k of $100k = 80% — would normally scream AT CAP.
    out = _format_sector_exposure(
        [_pos("MSFT", 400, 200)], equity=100_000, max_sector_pct=0.40, sector_map=SECTORS
    )
    assert "Technology" in out
    assert "exempt" in out
    # The cap-warning footer must NOT mention Technology.
    assert "AT CAP" not in out
    assert "near cap" not in out
    assert "WILL BE REJECTED" not in out
    # Header should advertise the exempt list to the LLM.
    assert "exempt: Technology" in out


def test_sector_exposure_mixed_tech_and_capped_sectors():
    """Tech is silent (exempt); Healthcare at 40% still triggers the
    warning footer."""
    from halal_trader.trading.strategy import _format_sector_exposure

    out = _format_sector_exposure(
        [
            _pos("MSFT", 400, 200),  # $80k Tech (exempt)
            _pos("JNJ", 100, 160),  # $16k Healthcare
            _pos("LLY", 30, 500),  # $15k Healthcare — total 31%, below 32% threshold
        ],
        equity=100_000,
        max_sector_pct=0.40,
        sector_map=SECTORS,
    )
    assert "Technology" in out
    assert "(exempt — no cap)" in out
    assert "Healthcare" in out
    # Healthcare at 31% is below the 32% "near-cap" threshold
    # (80% × 40%), so no warning marker should appear on Healthcare.
    assert "near cap" not in out


def test_system_prompt_has_transaction_cost_rule():
    """Pin the rule that discourages whipsaw round-trips on noise.

    Observed 2026-05-21: QCOM bought 11:30 / sold 11:45 (15 min hold),
    GOOG bought 11:45 / sold 12:30 (45 min hold). Without explicit cost
    awareness, the LLM keeps flipping fresh positions on similar macro
    reasoning. The rule tells it to leave <30-min positions alone unless
    SL is breached, capacity demands the swap, or a hard catalyst hits.
    """
    from halal_trader.trading.strategy import SYSTEM_PROMPT

    assert "TRANSACTION COST AWARENESS" in SYSTEM_PROMPT
    assert "round-trip" in SYSTEM_PROMPT
    assert "30 min" in SYSTEM_PROMPT or "30-min" in SYSTEM_PROMPT
    # Refactored 2026-05-22 evening: the prior "three valid exit
    # reasons" list (stop-loss / capacity / catalyst) was replaced
    # with a more direct instruction — the executor hard-rejects
    # <30min SELLs, so the LLM should pick a longer-held position
    # for swap candidates. Pin the new structural assertions.
    assert "HARD EXECUTOR GATE" in SYSTEM_PROMPT
    assert "LONGEST-held position" in SYSTEM_PROMPT
    assert "Stop-loss exits" in SYSTEM_PROMPT  # monitor path still mentioned


def test_symbol_headroom_shows_max_add():
    """2026-07-02 12:15 ET: a third ADBE add was cap-rejected when a
    smaller one would have fit — the model needs the actual headroom."""
    from halal_trader.domain.models import Position
    from halal_trader.trading.strategy import _format_symbol_headroom

    positions = [
        Position(symbol="ADBE", qty=82, current_price=220.0),  # $18,040 held
        Position(symbol="INTU", qty=36, current_price=275.0),  # $9,900 held
    ]
    out = _format_symbol_headroom(positions, 100_000.0, 0.20)
    assert "20% of equity" in out
    assert "ADBE: $18,040.00 held (18.0%) — max add ≈ $1,960.00" in out
    assert "INTU: $9,900.00 held (9.9%) — max add ≈ $10,100.00" in out
    assert "WILL BE REJECTED" in out


def test_symbol_headroom_flags_at_cap():
    from halal_trader.domain.models import Position
    from halal_trader.trading.strategy import _format_symbol_headroom

    positions = [Position(symbol="AAPL", qty=100, current_price=210.0)]  # $21k > 20% cap
    out = _format_symbol_headroom(positions, 100_000.0, 0.20)
    assert "AAPL: $21,000.00 held (21.0%) — AT CAP, do not propose adds" in out


def test_symbol_headroom_empty_inputs_render_nothing():
    from halal_trader.trading.strategy import _format_symbol_headroom

    assert _format_symbol_headroom([], 100_000.0, 0.20) == ""
    from halal_trader.domain.models import Position

    pos = [Position(symbol="X", qty=1, current_price=1.0)]
    assert _format_symbol_headroom(pos, 0.0, 0.20) == ""
    assert _format_symbol_headroom(pos, 100_000.0, 0.0) == ""
