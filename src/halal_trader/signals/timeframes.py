"""Multi-timeframe analysis — fetches higher-TF klines and computes trend alignment."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Any

from halal_trader.signals.indicators import compute_all

logger = logging.getLogger(__name__)


class TimeframeAnalyzer:
    """Fetches and analyzes multiple timeframes for trend alignment.

    Subclasses supply the broker-specific pieces — :attr:`_timeframes`
    and :meth:`_fetch_klines` (``trading.timeframes.StockTimeframeAnalyzer``
    pulls Alpaca bars) — while the alignment / support-resistance math
    here stays broker-agnostic.
    """

    # Per-timeframe (interval, cache_ttl_seconds) pairs. Subclasses
    # set a broker-appropriate list.
    _timeframes: list[tuple[str, int]] = []
    # The span each timeframe's bars cover: its VWAP is the average over all of
    # it, not the day's.
    _spans: dict[str, str] = {}

    def __init__(self, broker: Any) -> None:
        self._broker = broker
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    async def analyze(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        """Compute multi-timeframe indicators for every symbol.

        Returns dict[symbol, {alignment_score, per_tf_summary, support_resistance}].
        """
        results: dict[str, dict[str, Any]] = {}

        for symbol in symbols:
            try:
                tf_data = await self._fetch_all_timeframes(symbol)
                alignment = self._compute_alignment(tf_data)
                sr_levels = self._compute_support_resistance(tf_data)

                results[symbol] = {
                    "alignment_score": alignment,
                    "per_tf": {tf: self._summarize_tf(ind) for tf, ind in tf_data.items()},
                    "support_resistance": sr_levels,
                }
            except Exception as e:  # noqa: BLE001 — one symbol's data gap leaves the rest
                logger.debug("Multi-timeframe analysis failed for %s: %r", symbol, e)

        return results

    async def _fetch_all_timeframes(self, symbol: str) -> dict[str, dict[str, Any]]:
        """Fetch klines and compute indicators for each higher timeframe."""
        tf_indicators: dict[str, dict[str, Any]] = {}

        for interval, ttl in self._timeframes:
            cache_key = f"{symbol}:{interval}"
            now = time.monotonic()

            cached = self._cache.get(cache_key)
            if cached and (now - cached[0]) < ttl:
                tf_indicators[interval] = cached[1]
                continue

            try:
                klines = await self._fetch_klines(symbol, interval, limit=100)
                if len(klines) >= 20:
                    indicators = compute_all(klines)
                    tf_indicators[interval] = indicators
                    self._cache[cache_key] = (now, indicators)
            except Exception as e:  # noqa: BLE001 — one symbol's data gap leaves the rest
                logger.debug("Failed to get %s klines for %s: %r", interval, symbol, e)

        return tf_indicators

    async def _fetch_klines(self, symbol: str, interval: str, *, limit: int) -> list[Any]:
        """Hook — return ``Kline``-shaped objects for the given timeframe."""
        raise NotImplementedError

    def _compute_alignment(self, tf_data: dict[str, dict[str, Any]]) -> float:
        """Compute trend alignment score from -1 (all bearish) to +1 (all bullish)."""
        if not tf_data:
            return 0.0

        scores = []
        for ind in tf_data.values():
            if "error" in ind:
                continue
            tf_score = 0.0
            count = 0

            # EMA alignment: EMA9 > EMA21 = bullish
            ema9 = ind.get("ema_9")
            ema21 = ind.get("ema_21")
            if ema9 is not None and ema21 is not None:
                tf_score += 1.0 if ema9 > ema21 else -1.0
                count += 1

            # MACD: positive histogram = bullish
            macd_hist = ind.get("macd_histogram")
            if macd_hist is not None:
                tf_score += 1.0 if macd_hist > 0 else -1.0
                count += 1

            # Price vs EMA50: above = bullish
            price = ind.get("current_price")
            ema50 = ind.get("ema_50")
            if price is not None and ema50 is not None:
                tf_score += 1.0 if price > ema50 else -1.0
                count += 1

            if count > 0:
                scores.append(tf_score / count)

        if not scores:
            return 0.0
        return sum(scores) / len(scores)

    def _compute_support_resistance(
        self, tf_data: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Extract key support/resistance levels from higher timeframes."""
        levels: list[dict[str, Any]] = []

        for tf, ind in tf_data.items():
            if "error" in ind:
                continue

            if "bb_upper" in ind:
                levels.append(
                    {
                        "level": ind["bb_upper"],
                        "type": "resistance",
                        "source": f"BB upper ({tf})",
                    }
                )
                levels.append(
                    {
                        "level": ind["bb_lower"],
                        "type": "support",
                        "source": f"BB lower ({tf})",
                    }
                )

            if "vwap" in ind:
                span = self._spans.get(tf, tf)
                levels.append(
                    {"level": ind["vwap"], "type": "pivot", "source": f"average price of {span}"}
                )

            if "ema_50" in ind:
                levels.append(
                    {
                        "level": ind["ema_50"],
                        "type": "dynamic",
                        "source": f"EMA50 ({tf})",
                    }
                )

        levels.sort(key=lambda x: x["level"])
        return levels

    def _summarize_tf(self, indicators: dict[str, Any]) -> str:
        """One-line summary of a timeframe's indicators."""
        if "error" in indicators:
            return "insufficient data"

        parts = []
        rsi = indicators.get("rsi_14")
        if rsi is not None:
            parts.append(f"RSI={rsi:.0f}")

        macd_hist = indicators.get("macd_histogram")
        if macd_hist is not None:
            parts.append("MACD " + ("above" if macd_hist > 0 else "below") + " its signal")

        ema9 = indicators.get("ema_9")
        ema21 = indicators.get("ema_21")
        if ema9 is not None and ema21 is not None:
            parts.append("EMA9 " + ("above" if ema9 > ema21 else "below") + " EMA21")

        return ", ".join(parts) if parts else "N/A"


async def build_timeframe_text(
    analyzer: TimeframeAnalyzer | None,
    symbols: list[str],
    prices: Mapping[str, float | None] | None = None,
) -> str:
    """Run the analyzer and render its block for the prompt.

    Called by the stock cycle's ``BuildTimeframeStage``. Returns
    ``""`` when no analyzer is wired or the symbol list is empty;
    swallows analyzer errors and returns ``""`` so the cycle never
    aborts on a transient broker hiccup.
    """
    if analyzer is None or not symbols:
        return ""
    try:
        tf_results = await analyzer.analyze(symbols)
        if tf_results:
            return format_timeframes_for_prompt(tf_results, prices)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Multi-timeframe analysis unavailable: %r", exc)
    return ""


def nearest_levels(
    levels: list[dict[str, Any]], price: float, *, each_side: int = 2
) -> list[dict[str, Any]]:
    """The levels closest to ``price``, up to ``each_side`` below and above, low to high."""
    below = sorted((lv for lv in levels if lv["level"] <= price), key=lambda lv: lv["level"])
    above = sorted((lv for lv in levels if lv["level"] > price), key=lambda lv: lv["level"])
    return below[-each_side:] + above[:each_side]


def format_timeframes_for_prompt(
    tf_results: dict[str, dict[str, Any]], prices: Mapping[str, float | None] | None = None
) -> str:
    """Format multi-timeframe analysis into a text block for the LLM prompt.

    ``prices`` are the last trades the levels are measured from; without one a
    name's levels are left out, since which of them matter is not known.
    """
    if not tf_results:
        return "No multi-timeframe data available."

    lines = []
    for symbol, data in sorted(tf_results.items()):
        alignment = data.get("alignment_score", 0)
        direction = "BULLISH" if alignment > 0.3 else ("BEARISH" if alignment < -0.3 else "MIXED")
        lines.append(f"  {symbol}: {direction} ({alignment:+.2f})")

        per_tf = data.get("per_tf", {})
        for tf, summary in per_tf.items():
            lines.append(f"    {tf}: {summary}")

        price = (prices or {}).get(symbol)
        if price and (near := nearest_levels(data.get("support_resistance", []), price)):
            lines.append(
                "    Nearest levels: "
                + ", ".join(
                    f"${lv['level']:,.2f} ({lv['level'] / price - 1:+.1%}, {lv['source']})"
                    for lv in near
                )
            )

    return "\n".join(lines)
