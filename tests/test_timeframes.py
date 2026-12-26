"""Multi-timeframe analyzer tests — alignment scoring and prompt formatting."""

from __future__ import annotations

import pytest

from halal_trader.signals.timeframes import TimeframeAnalyzer, format_timeframes_for_prompt


def _ind(
    *,
    rsi=None,
    macd_hist=None,
    ema9=None,
    ema21=None,
    ema50=None,
    price=None,
    bb_upper=None,
    bb_lower=None,
    vwap=None,
):
    out: dict = {}
    if rsi is not None:
        out["rsi_14"] = rsi
    if macd_hist is not None:
        out["macd_histogram"] = macd_hist
    if ema9 is not None:
        out["ema_9"] = ema9
    if ema21 is not None:
        out["ema_21"] = ema21
    if ema50 is not None:
        out["ema_50"] = ema50
    if price is not None:
        out["current_price"] = price
    if bb_upper is not None:
        out["bb_upper"] = bb_upper
    if bb_lower is not None:
        out["bb_lower"] = bb_lower
    if vwap is not None:
        out["vwap"] = vwap
    return out


@pytest.fixture
def analyzer() -> TimeframeAnalyzer:
    """An analyzer with a None broker — we exercise the pure-logic methods only."""
    return TimeframeAnalyzer(broker=None)  # type: ignore[arg-type]


def test_alignment_all_bullish_returns_positive(analyzer):
    tf_data = {
        "5m": _ind(macd_hist=0.5, ema9=110, ema21=100, ema50=95, price=115),
        "1h": _ind(macd_hist=0.3, ema9=108, ema21=105, ema50=100, price=110),
        "4h": _ind(macd_hist=0.2, ema9=107, ema21=104, ema50=100, price=109),
    }
    score = analyzer._compute_alignment(tf_data)
    assert score == pytest.approx(1.0)


def test_alignment_all_bearish_returns_negative(analyzer):
    tf_data = {
        "5m": _ind(macd_hist=-0.5, ema9=90, ema21=100, ema50=110, price=85),
        "1h": _ind(macd_hist=-0.3, ema9=95, ema21=100, ema50=105, price=90),
    }
    score = analyzer._compute_alignment(tf_data)
    assert score == pytest.approx(-1.0)


def test_alignment_mixed_signals_returns_near_zero(analyzer):
    """When the two TFs disagree the alignment cancels."""
    tf_data = {
        "5m": _ind(macd_hist=1, ema9=110, ema21=100, ema50=95, price=115),
        "1h": _ind(macd_hist=-1, ema9=95, ema21=105, ema50=110, price=90),
    }
    score = analyzer._compute_alignment(tf_data)
    assert abs(score) < 0.1


def test_alignment_empty_data_returns_zero(analyzer):
    assert analyzer._compute_alignment({}) == 0.0


def test_alignment_skips_error_indicators(analyzer):
    tf_data = {
        "5m": {"error": "no data"},
        "1h": _ind(macd_hist=0.5, ema9=110, ema21=100, ema50=95, price=115),
    }
    # Only the 1h TF contributes — full bullish.
    assert analyzer._compute_alignment(tf_data) == pytest.approx(1.0)


def test_support_resistance_extracts_bb_vwap_ema50(analyzer):
    tf_data = {
        "1h": _ind(bb_upper=110, bb_lower=90, vwap=100, ema50=95),
    }
    levels = analyzer._compute_support_resistance(tf_data)
    types = {lv["type"] for lv in levels}
    assert {"resistance", "support", "pivot", "dynamic"}.issubset(types)
    # Sorted by level value.
    vals = [lv["level"] for lv in levels]
    assert vals == sorted(vals)


def test_summarize_tf_combines_signals(analyzer):
    text = analyzer._summarize_tf(_ind(rsi=42, macd_hist=0.4, ema9=105, ema21=100))
    assert "RSI=42" in text
    assert "MACD above its signal" in text
    assert "EMA9 above EMA21" in text


def test_summarize_tf_handles_error_payload(analyzer):
    assert analyzer._summarize_tf({"error": "x"}) == "insufficient data"


def test_format_for_prompt_labels_alignment_buckets():
    results = {
        "AAPL": {"alignment_score": 0.5, "per_tf": {"1h": "RSI=55"}, "support_resistance": []},
        "MSFT": {"alignment_score": -0.5, "per_tf": {}, "support_resistance": []},
        "NVDA": {"alignment_score": 0.0, "per_tf": {}, "support_resistance": []},
    }
    text = format_timeframes_for_prompt(results)
    assert "BULLISH" in text
    assert "BEARISH" in text
    assert "MIXED" in text
    # Sorted alphabetically by symbol so output is deterministic for caching.
    assert text.find("AAPL") < text.find("MSFT") < text.find("NVDA")


def test_format_for_prompt_handles_empty():
    assert "No multi-timeframe data" in format_timeframes_for_prompt({})


def test_the_levels_shown_are_the_nearest_to_the_price():
    """It showed the three lowest: for AAPL at 345.67, levels 9 to 13% below."""
    levels = [301.55, 309.94, 314.55, 341.0, 344.0, 346.26, 351.0, 360.0]
    results = {
        "AAPL": {
            "alignment_score": 0.0,
            "per_tf": {},
            "support_resistance": [{"level": v, "source": "s"} for v in levels],
        }
    }
    text = format_timeframes_for_prompt(results, {"AAPL": 345.67})
    for near in ("$341.00 (-1.4%", "$344.00 (-0.5%", "$346.26 (+0.2%", "$351.00 (+1.5%"):
        assert near in text
    assert "301.55" not in text and "360" not in text
    # Without a price nobody can say which are near.
    assert "levels" not in format_timeframes_for_prompt(results)


def test_an_average_price_says_the_span_it_covers():
    from halal_trader.trading.timeframes import StockTimeframeAnalyzer

    analyzer = StockTimeframeAnalyzer(broker=None)  # type: ignore[arg-type]
    [level] = analyzer._compute_support_resistance({"1Hour": _ind(vwap=100)})
    assert level["source"] == "average price of 7 days"
