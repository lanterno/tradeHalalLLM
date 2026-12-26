"""Forward-return + price-path labeling and scorecard for the daily pick.

This is the "build-once" outcome-labeling foundation (Phase 0 of
``docs/QUANT_PREDICTION_ROADMAP.md``): given a recommendation and the
symbol's daily bars, it computes leakage-safe N-trading-day forward returns
from the close on/after the recommendation date, the realized price *path*
over the 5-day anchor window (max high / min low, MFE/MAE), whether the
LLM's suggested_target/suggested_stop were actually touched (and which
first), plus a halal-benchmark (SPUS) comparison — and aggregates an honest
track record. Advisory only — measurement, never trading.

Labeling honesty rules:

- A pick whose rec date predates the fetched bar window is **unlabelable**
  with that window: anchoring on the window's first bar would silently score
  it against the wrong entry (the pre-fix behavior). Such picks are marked
  ``skipped`` — never guessed.
- Nothing is scored from a price older than the pick. The daily pick is written
  before the open, and its plan buys at that day's open. One written during the
  session is planned from the next session's open, and one written after the
  close is anchored on the next session altogether (``_anchors``).
- Path stats use bars strictly AFTER the entry bar (the plan is "buy at the
  entry close"; the forward path starts the next session).
- Daily bars cannot sequence target-vs-stop touches within one session:
  when both levels are touched first on the same bar, ``first_hit`` is
  ``both_same_bar`` — honest ignorance, never a coin flip.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from typing import Any

from halal_trader.core.repair import Repair, repair
from halal_trader.core.sample_guard import SampleGate
from halal_trader.core.signal_eval import information_coefficient
from halal_trader.market_hours import (
    MARKET_OPEN,
    MARKET_TZ,
    effective_close_time,
    is_trading_day,
    next_trading_day,
    today_eastern,
)
from halal_trader.quant.diagnostics import SPLIT_GAP_THRESHOLD
from halal_trader.trading.bars import bar_field, extract_bar_dicts

logger = logging.getLogger(__name__)

# Halal benchmark: SP Funds S&P 500 Sharia Industry Exclusions ETF.
DEFAULT_BENCHMARK = "SPUS"
HORIZONS = (1, 5, 20)  # trading days
PATH_HORIZON = 5  # anchor window for realized high/low, MFE/MAE, level hits
# Enough lookback to cover the oldest pending pick (~40 trading days) plus its
# 20-day forward window, in calendar days.
_BARS_LOOKBACK_DAYS = 90
# The audit refuses absurd per-row fetches (rows older than ~2 years are
# marked skipped rather than re-labeled).
_AUDIT_MAX_LOOKBACK_DAYS = 730


def _ohlc_by_date(bars: Any) -> list[tuple[str, float, float, float, float]]:
    """Extract ascending ``(YYYY-MM-DD, open, high, low, close)`` per bar.

    Any ``get_stock_bars`` envelope (``extract_bar_dicts``). Unlike
    ``bars_to_klines`` (which synthesises monotonic timestamps and so
    loses real dates), this preserves the real session date — required to
    align forward outcomes to the recommendation date. Missing open/high/low
    fall back to the close (degraded but defined); bad prints are sanitized
    so ``low <= open/close <= high`` always holds.
    """
    out: list[tuple[str, float, float, float, float]] = []
    for bar in extract_bar_dicts(bars):
        t = bar.get("t") or bar.get("timestamp") or bar.get("time")
        c = bar.get("c", bar.get("close"))
        if t is None or c is None:
            continue
        try:
            close = float(c)
            open_ = bar_field(bar, "o", "open", close)
            high = bar_field(bar, "h", "high", close)
            low = bar_field(bar, "l", "low", close)
        except TypeError, ValueError:
            continue
        if close <= 0 or open_ <= 0:
            continue
        high = max(high, low, open_, close)
        low = min(high, low, open_, close)
        out.append((str(t)[:10], open_, high, low, close))
    out.sort(key=lambda x: x[0])
    return out


def _anchors(rec: dict[str, Any]) -> tuple[str, bool]:
    """(the day whose close the pick is measured from, whether its plan can only buy
    at the open after that day), from when the pick was written."""
    day = str(rec["date"])
    written = rec.get("created_at")
    if isinstance(written, str):
        written = datetime.fromisoformat(written)
    if not isinstance(written, datetime):
        return day, False
    at = (written if written.tzinfo else written.replace(tzinfo=UTC)).astimezone(MARKET_TZ)
    if at.date().isoformat() != day or not is_trading_day(at.date()) or at.time() < MARKET_OPEN:
        return day, False
    if at.time() < effective_close_time(at.date()):
        return day, True
    return next_trading_day(at.date()).isoformat(), False


def _forward_outcomes(
    ohlc_by_date: list[tuple[str, float, float, float, float]],
    rec_date: str,
    horizons: tuple[int, ...] = HORIZONS,
    *,
    target: float | None = None,
    stop: float | None = None,
    plan_next_open: bool = False,
) -> dict[Any, Any] | None:
    """Forward returns + realized 5d path from the close on/after ``rec_date``.

    ``plan_next_open``: the plan buys at the open after that day, not at its own.

    Returns one of:

    - ``None`` — no bar at/after the recommendation date exists yet (pending).
    - ``{"window_missed": True}`` — the bar window starts AFTER the rec date,
      so the true entry bar may lie outside it; labeling would be a guess.
    - ``{"entry_close": float, 1: pct|None, ..., "realized_high_5d": ...}``.
    """
    if not ohlc_by_date:
        return None
    dates = [d for d, _, _, _, _ in ohlc_by_date]
    opens = [o for _, o, _, _, _ in ohlc_by_date]
    highs = [h for _, _, h, _, _ in ohlc_by_date]
    lows = [lo for _, _, _, lo, _ in ohlc_by_date]
    closes = [c for _, _, _, _, c in ohlc_by_date]
    entry_idx = next((i for i, d in enumerate(dates) if d >= rec_date), None)
    if entry_idx is None:
        return None
    # Mislabeling guard: if the window's first bar is already past the rec
    # date, we cannot verify it is the true first session on/after the pick —
    # earlier bars may simply have fallen outside the fetch.
    if dates[0] > rec_date:
        return {"window_missed": True}
    entry_close = closes[entry_idx]
    if entry_close <= 0:
        return None
    # Raw-bars split guard: the Alpaca MCP bars carry no adjustment, so a
    # corporate action inside the outcome window would label a fake ±50 %
    # move (see quant/diagnostics). Refuse to label across such a gap.
    last_needed = min(entry_idx + max(horizons), len(closes) - 1)
    for j in range(entry_idx + 1, last_needed + 1):
        if abs(opens[j] / closes[j - 1] - 1.0) > SPLIT_GAP_THRESHOLD:
            return {"suspect_gap": True}
    # Mixed keys by design: str metadata + integer horizons.
    plan_idx = entry_idx + 1 if plan_next_open else entry_idx
    entry_open = opens[plan_idx] if plan_idx < len(opens) else None
    res: dict[Any, Any] = {
        "entry_close": entry_close,
        "entry_open": None if entry_open is None else round(entry_open, 4),
        "window_missed": False,
    }
    for h in horizons:
        j = entry_idx + h
        res[h] = round((closes[j] / entry_close - 1) * 100, 4) if j < len(closes) else None
    # Realized path over the anchor window: bars AFTER the entry bar.
    path_end = entry_idx + PATH_HORIZON
    if path_end < len(closes):
        p_highs = highs[entry_idx + 1 : path_end + 1]
        p_lows = lows[entry_idx + 1 : path_end + 1]
        realized_high = max(p_highs)
        realized_low = min(p_lows)
        res["realized_high_5d"] = round(realized_high, 4)
        res["realized_low_5d"] = round(realized_low, 4)
        res["mfe_pct"] = round((realized_high / entry_close - 1) * 100, 4)
        res["mae_pct"] = round((realized_low / entry_close - 1) * 100, 4)
        t_bar = (
            next((i for i, h in enumerate(p_highs) if h >= target), None)
            if target is not None
            else None
        )
        s_bar = (
            next((i for i, lo in enumerate(p_lows) if lo <= stop), None)
            if stop is not None
            else None
        )
        res["target_hit"] = (t_bar is not None) if target is not None else None
        res["stop_hit"] = (s_bar is not None) if stop is not None else None
        if target is None and stop is None:
            res["first_hit"] = None
        elif t_bar is None and s_bar is None:
            res["first_hit"] = "none"
        elif s_bar is None or (t_bar is not None and t_bar < s_bar):
            res["first_hit"] = "target"
        elif t_bar is None or s_bar < t_bar:
            res["first_hit"] = "stop"
        else:  # same bar — daily data can't order intraday touches
            res["first_hit"] = "both_same_bar"
        # Plan-anchored bracket outcome: the actionable plan buys at the
        # first open after the pick was written (the ENTRY BAR's for a
        # pre-market one), so its 5-session window INCLUDES the day it buys —
        # unlike the close-anchored path stats above, which start the next
        # session.
        plan_ret, plan_exit = _plan_bracket(
            opens, highs, lows, closes, plan_idx, target=target, stop=stop
        )
        res["plan_return_5d"] = plan_ret
        res["plan_exit"] = plan_exit
    return res


def _plan_bracket(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    entry_idx: int,
    *,
    target: float | None,
    stop: float | None,
) -> tuple[float, str]:
    """Simulate the stated plan: buy at the entry bar's open, bracket-exit.

    Sessions ``entry_idx .. entry_idx + PATH_HORIZON - 1``. Per session, a
    gap through a level exits at the OPEN price (gaps don't fill at the
    level), then intrabar touches exit at the level itself. When one bar
    touches both levels, the stop wins — daily bars can't sequence
    intraday, and pessimism is the honest tie-break for a long plan. No
    touch by the window's end exits at its close (``time``).
    """
    entry_open = opens[entry_idx]
    last = entry_idx + PATH_HORIZON - 1
    for j in range(entry_idx, last + 1):
        o = opens[j]
        if stop is not None and o <= stop:
            return round((o / entry_open - 1) * 100, 4), "stop"
        if target is not None and o >= target:
            return round((o / entry_open - 1) * 100, 4), "target"
        if stop is not None and lows[j] <= stop:  # same-bar tie → stop
            return round((stop / entry_open - 1) * 100, 4), "stop"
        if target is not None and highs[j] >= target:
            return round((target / entry_open - 1) * 100, 4), "target"
    return round((closes[last] / entry_open - 1) * 100, 4), "time"


def _outcome_fields(fr: dict[Any, Any]) -> dict[str, Any]:
    """Map a ``_forward_outcomes`` result onto DailyRecommendation columns."""
    fields: dict[str, Any] = {
        "entry_close": round(fr["entry_close"], 4),
        "fwd_return_1d": fr.get(1),
        "fwd_return_5d": fr.get(5),
        "fwd_return_20d": fr.get(20),
    }
    fields["entry_open"] = fr.get("entry_open")
    for key in (
        "realized_high_5d",
        "realized_low_5d",
        "mfe_pct",
        "mae_pct",
        "target_hit",
        "stop_hit",
        "first_hit",
        "plan_return_5d",
        "plan_exit",
    ):
        if key in fr:
            fields[key] = fr[key]
    return fields


async def _fetch_ohlc_cached(
    broker: Any,
    symbol: str,
    cache: dict[str, list[tuple[str, float, float, float, float]]],
) -> list[tuple[str, float, float, float, float]]:
    """Fetch + parse a symbol's daily bars at most once per backfill run."""
    if symbol in cache:
        return cache[symbol]
    try:
        bars = await broker.get_stock_bars(symbol, days=_BARS_LOOKBACK_DAYS, timeframe="1Day")
        cache[symbol] = _ohlc_by_date(bars)
    except Exception as exc:  # noqa: BLE001 — skip a flaky symbol
        logger.debug("scorecard: bars for %s failed: %r", symbol, exc)
        cache[symbol] = []
    return cache[symbol]


async def _label_candidates(
    broker: Any,
    rec: dict[str, Any],
    ohlc_cache: dict[str, list[tuple[str, float, float, float, float]]],
) -> dict[str, Any] | None:
    """Outcome-label the whole candidate universe of one rec (in JSONB).

    Every candidate — not just the pick — gets 5d forward return, realized
    high/low and per-candidate band coverage written into its
    ``candidates[sym]["outcome"]`` sub-dict once matured. This is the
    counterfactual sample ("did the LLM pick the best candidate?"), a ~20×
    larger band-coverage feed than pick-only scoring, and the pooled
    training panel Phase 2's quantile models need. Idempotent: already
    labeled candidates are never recomputed (their band was frozen at
    generation time; recomputing would leak). Returns the mutated dict or
    ``None`` when nothing new matured.
    """
    cands = rec.get("candidates")
    if not isinstance(cands, dict) or not cands:
        return None
    changed = False
    for sym, data in cands.items():
        if not isinstance(data, dict):
            continue
        if (data.get("outcome") or {}).get("fwd_return_5d") is not None:
            continue  # already labeled — frozen
        ohlc = await _fetch_ohlc_cached(broker, sym, ohlc_cache)
        if not ohlc:
            continue
        fr = _forward_outcomes(ohlc, _anchors(rec)[0], horizons=(5,))
        if fr is None or fr.get("window_missed") or fr.get("suspect_gap") or fr.get(5) is None:
            continue  # not matured (or unlabelable) yet
        b5 = (data.get("quant_bands") or {}).get("5")
        covered: bool | None = None
        if (
            isinstance(b5, dict)
            and fr.get("realized_high_5d") is not None
            and fr.get("realized_low_5d") is not None
        ):
            try:
                covered = bool(
                    fr["realized_low_5d"] >= float(b5["low"])
                    and fr["realized_high_5d"] <= float(b5["high"])
                )
            except KeyError, TypeError, ValueError:
                covered = None
        data["outcome"] = {
            "entry_close": fr["entry_close"],
            "entry_open": fr.get("entry_open"),
            "fwd_return_5d": fr.get(5),
            "realized_high_5d": fr.get("realized_high_5d"),
            "realized_low_5d": fr.get("realized_low_5d"),
            "band_covered_5d": covered,
        }
        changed = True
    return cands if changed else None


async def backfill_outcomes(
    broker: Any, repo: Any, *, benchmark: str = DEFAULT_BENCHMARK
) -> dict[str, int]:
    """Label every not-yet-fully-scored pick with forward returns + path stats.

    Idempotent + progressive: each run fills whatever horizons have matured
    and flips a pick to ``scored`` once its 20-day return is available. Picks
    whose rec date has fallen out of the bar window are marked ``skipped``
    (unlabelable — see module docstring) and never revisited.
    """
    pending = await repo.get_recommendations_to_score()
    if not pending:
        return {"updated": 0, "scored": 0, "skipped": 0}

    # Per-run bar cache: the pick, the benchmark and every candidate symbol
    # are fetched at most once per backfill regardless of how many pending
    # recs reference them.
    ohlc_cache: dict[str, list[tuple[str, float, float, float, float]]] = {}
    bench_ohlc = await _fetch_ohlc_cached(broker, benchmark, ohlc_cache)

    updated = 0
    scored = 0
    skipped = 0
    for rec in pending:
        ohlc = await _fetch_ohlc_cached(broker, rec["symbol"], ohlc_cache)
        if not ohlc:
            continue
        anchor, plan_next_open = _anchors(rec)
        fr = _forward_outcomes(
            ohlc,
            anchor,
            target=rec.get("suggested_target"),
            stop=rec.get("suggested_stop"),
            plan_next_open=plan_next_open,
        )
        if fr is None:
            continue
        if fr.get("window_missed") or fr.get("suspect_gap"):
            reason = (
                "predates the bar window"
                if fr.get("window_missed")
                else "corporate-action gap in the outcome window (raw bars)"
            )
            await repo.update_recommendation_outcome(
                rec["id"],
                outcome_status="skipped",
                scored_at=datetime.now(UTC),
            )
            skipped += 1
            logger.warning(
                "scorecard: pick %s (%s %s) %s — skipped",
                rec["id"],
                rec.get("symbol"),
                rec.get("date"),
                reason,
            )
            continue
        fields = _outcome_fields(fr)
        if bench_ohlc:
            bfr = _forward_outcomes(bench_ohlc, anchor, horizons=(5,))
            if bfr is not None and not bfr.get("window_missed"):
                fields["benchmark_return_5d"] = bfr.get(5)
        if fr.get(20) is not None:
            fields["outcome_status"] = "scored"
            fields["scored_at"] = datetime.now(UTC)
            scored += 1
        labeled_cands = await _label_candidates(broker, rec, ohlc_cache)
        if labeled_cands is not None:
            fields["candidates"] = labeled_cands
        await repo.update_recommendation_outcome(rec["id"], **fields)
        updated += 1

    logger.info(
        "scorecard backfill: %d updated, %d fully scored, %d skipped",
        updated,
        scored,
        skipped,
    )
    return {"updated": updated, "scored": scored, "skipped": skipped}


async def audit_scored_outcomes(broker: Any, repo: Any, *, limit: int = 500) -> dict[str, int]:
    """One-time re-label of already-``scored`` rows against a covering window.

    The pre-guard backfill could silently score a stale pick against the bar
    window's first bar (wrong entry baseline). This audit re-fetches bars
    with a window that actually covers each row's rec date, recomputes every
    outcome field, and repairs rows whose stored ``entry_close`` disagrees.
    Idempotent and non-destructive: values are recomputed from broker truth.
    """
    rows = await repo.get_recent_recommendations(limit=limit)
    scored_rows = [r for r in rows if r.get("outcome_status") == "scored"]
    audited = 0
    repaired = 0
    skipped = 0
    today = today_eastern()  # recommendation dates are New York trading days
    for rec in scored_rows:
        try:
            rec_day = datetime.strptime(rec["date"], "%Y-%m-%d").date()
        except KeyError, ValueError:
            continue
        # Cover the rec date plus the 20-trading-day forward window (+buffer).
        days_needed = (today - rec_day).days + 45
        if days_needed > _AUDIT_MAX_LOOKBACK_DAYS:
            await repo.update_recommendation_outcome(rec["id"], outcome_status="skipped")
            skipped += 1
            continue
        try:
            bars = await broker.get_stock_bars(
                rec["symbol"], days=max(days_needed, _BARS_LOOKBACK_DAYS), timeframe="1Day"
            )
        except Exception as exc:  # noqa: BLE001 — leave the row for a retry
            logger.debug("audit: bars for %s failed: %r", rec.get("symbol"), exc)
            continue
        anchor, plan_next_open = _anchors(rec)
        fr = _forward_outcomes(
            _ohlc_by_date(bars),
            anchor,
            target=rec.get("suggested_target"),
            stop=rec.get("suggested_stop"),
            plan_next_open=plan_next_open,
        )
        audited += 1
        if fr is None or fr.get("window_missed") or fr.get("suspect_gap"):
            await repo.update_recommendation_outcome(rec["id"], outcome_status="skipped")
            skipped += 1
            continue
        fields = _outcome_fields(fr)
        # A "scored" row whose 20d return no longer computes was mis-scored;
        # send it back through the normal progressive backfill.
        fields["outcome_status"] = "scored" if fr.get(20) is not None else "pending"
        old_entry = rec.get("entry_close")
        if old_entry is None or abs(float(old_entry) - fields["entry_close"]) > 1e-4:
            repaired += 1
            logger.warning(
                "audit: pick %s (%s %s) entry_close %s -> %s — repaired",
                rec["id"],
                rec.get("symbol"),
                rec.get("date"),
                old_entry,
                fields["entry_close"],
            )
        await repo.update_recommendation_outcome(rec["id"], **fields)

    logger.info(
        "scorecard audit: %d audited, %d repaired, %d skipped",
        audited,
        repaired,
        skipped,
    )
    return {"audited": audited, "repaired": repaired, "skipped": skipped}


def _band_covered_5d(rec: dict[str, Any]) -> bool | None:
    """Did the pick's stored 5d quant band contain the realized path?

    Reads the band the engine persisted in ``candidates`` JSONB at
    generation time (never recomputed — recomputing would leak today's
    calibration into yesterday's prediction). ``None`` when the pick has
    no stored band or its path outcomes haven't matured.
    """
    hi = rec.get("realized_high_5d")
    lo = rec.get("realized_low_5d")
    if hi is None or lo is None:
        return None
    cand = (rec.get("candidates") or {}).get(rec.get("symbol") or "") or {}
    b5 = (cand.get("quant_bands") or {}).get("5")
    if not isinstance(b5, dict):
        return None
    try:
        return bool(float(lo) >= float(b5["low"]) and float(hi) <= float(b5["high"]))
    except KeyError, TypeError, ValueError:
        return None


def _avg(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
    """Fraction of rows where boolean ``key`` is True, among rows where set."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(1 for v in vals if v) / len(vals), 4) if vals else None


def one_per_day(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The pick of each day: the newest generated for its date.

    A day re-generated (a manual regenerate, a retried pre-market run) has
    several rows, and counting each one scored that day's outcome two or three
    times: 2026-07-01 and 07-02 held five AMAT rows between them. The newest is
    what the dashboard showed as the day's pick by the end of the run.
    """
    newest: dict[Any, dict[str, Any]] = {}
    for r in rows:
        day = r.get("date")
        kept = newest.get(day)
        if kept is None or (r.get("id") or 0) > (kept.get("id") or 0):
            newest[day] = r
    return sorted(newest.values(), key=lambda r: -(r.get("id") or 0))


def verdict(*, sufficient: bool, conviction_ic: float | None, avg_excess_5d: float | None) -> str:
    """One word for the track record, so every surface says the same thing.

    ``negative`` when the picks lag the benchmark on average or the model's
    conviction ranks them backwards (IC < 0): the record argues against acting
    on the pick. ``unproven`` while the sample is too thin to say more.
    ``positive`` otherwise: beating the benchmark on a sufficient sample, which
    is still evidence, not proof.
    """
    if (avg_excess_5d is not None and avg_excess_5d < 0) or (
        conviction_ic is not None and conviction_ic < 0
    ):
        return "negative"
    if not sufficient:
        return "unproven"
    return "positive"


def _conviction_mode(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The most common conviction and its share: 0.72 on most days says the
    model's number carries little information."""
    values = [round(float(r["conviction"]), 2) for r in rows if r.get("conviction") is not None]
    if not values:
        return None
    mode = max(set(values), key=values.count)
    return {"value": mode, "n": values.count(mode), "of": len(values)}


def _side(labeled: list[dict[str, Any]]) -> dict[str, Any]:
    """The few figures shown for the picks on one side of the inputs' repair."""
    excess = [
        r["fwd_return_5d"] - r["benchmark_return_5d"]
        for r in labeled
        if r.get("benchmark_return_5d") is not None
    ]
    return {
        "n_scored": len(labeled),
        "hit_rate_5d": round(sum(r["fwd_return_5d"] > 0 for r in labeled) / len(labeled), 4)
        if labeled
        else None,
        "avg_excess_5d": round(sum(excess) / len(excess), 4) if excess else None,
        "avg_plan_return_5d": _avg(labeled, "plan_return_5d"),
    }


async def compute_scorecard(
    repo: Any, *, limit: int = 500, mark: Repair | None = None
) -> dict[str, Any]:
    """Aggregate track record over labeled picks (5-day horizon as the anchor),
    one pick per day (``one_per_day``); ``sides`` holds the picks before and after
    the repair of the inputs apart, once its day is set (core/repair.py)."""
    mark = mark or repair()
    generated = await repo.get_recent_recommendations(limit=limit)
    rows = one_per_day(generated)
    labeled = [r for r in rows if r.get("fwd_return_5d") is not None]
    n = len(labeled)
    if n == 0:
        return {
            "available": False,
            "n_total": len(rows),
            "n_scored": 0,
            "verdict": "unproven",
            "repair": mark.view("picks"),
        }

    fwd5 = [r["fwd_return_5d"] for r in labeled]
    hit = sum(1 for x in fwd5 if x > 0) / n
    excess = [
        r["fwd_return_5d"] - r["benchmark_return_5d"]
        for r in labeled
        if r.get("benchmark_return_5d") is not None
    ]
    best = max(labeled, key=lambda r: r["fwd_return_5d"])
    worst = min(labeled, key=lambda r: r["fwd_return_5d"])
    gate = SampleGate(n)  # is the track record long enough to trust the rates?
    # Does the model's conviction actually rank-correlate with outcomes? Only
    # report it once the sample is big enough to mean anything.
    conviction_ic: float | None = None
    if gate.sufficient:
        convictions = [r.get("conviction") or 0.0 for r in labeled]
        conviction_ic = round(information_coefficient(convictions, fwd5), 4)
    # Plan quality: did the LLM's own suggested levels survive the price path?
    # This is the baseline any quantitative level/band must beat.
    with_levels = [
        r for r in labeled if r.get("target_hit") is not None or r.get("stop_hit") is not None
    ]
    first_hits = [r["first_hit"] for r in labeled if r.get("first_hit")]
    first_hit_counts = {k: first_hits.count(k) for k in sorted(set(first_hits))}
    # Band coverage: did the pick's own stored 5d quant band (written into
    # candidates JSONB at generation time — leakage-safe by construction)
    # contain the realized path? The live coverage feed for quant/calibration.
    band_covered = [_band_covered_5d(r) for r in labeled]
    band_results = [b for b in band_covered if b is not None]
    plan_exits = [r["plan_exit"] for r in labeled if r.get("plan_exit")]
    plan_exit_counts = {k: plan_exits.count(k) for k in sorted(set(plan_exits))}
    # Candidate-universe outcomes: pooled band coverage (a ~20× larger
    # sample than pick-only) and the counterfactual pick percentile —
    # where the picked symbol's 5d return ranked among all labeled
    # candidates that day (1.0 = best possible pick, 0.5 = random).
    cand_covered: list[bool] = []
    pick_pcts: list[float] = []
    for r in labeled:
        cands = r.get("candidates") or {}
        if not isinstance(cands, dict):
            continue
        outs = {
            sym: d["outcome"]
            for sym, d in cands.items()
            if isinstance(d, dict) and isinstance(d.get("outcome"), dict)
        }
        cand_covered.extend(
            o["band_covered_5d"] for o in outs.values() if o.get("band_covered_5d") is not None
        )
        rets = {
            sym: o["fwd_return_5d"] for sym, o in outs.items() if o.get("fwd_return_5d") is not None
        }
        pick_ret = rets.get(r.get("symbol"))
        if pick_ret is not None and len(rets) >= 5:
            worse = sum(1 for v in rets.values() if v < pick_ret)
            pick_pcts.append(worse / (len(rets) - 1))
    avg_excess = round(sum(excess) / len(excess), 4) if excess else None
    return {
        "available": True,
        "n_total": len(rows),
        "n_scored": n,
        # Extra rows for days generated more than once, left out of every figure.
        "n_duplicates": len(generated) - len(rows),
        "verdict": verdict(
            sufficient=gate.sufficient, conviction_ic=conviction_ic, avg_excess_5d=avg_excess
        ),
        "conviction_mode": _conviction_mode(rows),
        # Honest caveat: below ~20 scored picks the hit-rate/averages are noise.
        "sufficient": gate.sufficient,
        "min_samples": gate.min_n,
        "conviction_ic": conviction_ic,
        "hit_rate_5d": round(hit, 4),
        "avg_fwd_1d": _avg(labeled, "fwd_return_1d"),
        "avg_fwd_5d": _avg(labeled, "fwd_return_5d"),
        "avg_fwd_20d": _avg(labeled, "fwd_return_20d"),
        "avg_excess_5d": avg_excess,
        "benchmark": DEFAULT_BENCHMARK,
        # ── Plan quality (LLM suggested_target/stop vs the realized path) ──
        "n_with_levels": len(with_levels),
        "levels_sufficient": SampleGate(len(with_levels)).sufficient,
        "target_hit_rate": _rate(labeled, "target_hit"),
        "stop_hit_rate": _rate(labeled, "stop_hit"),
        "first_hit_counts": first_hit_counts,
        "avg_mfe_5d": _avg(labeled, "mfe_pct"),
        "avg_mae_5d": _avg(labeled, "mae_pct"),
        # ── Quant band coverage (stored band vs realized 5d path) ──
        "band_n": len(band_results),
        "band_coverage_5d": (
            round(sum(1 for b in band_results if b) / len(band_results), 4)
            if band_results
            else None
        ),
        # ── Plan-anchored outcome (entry@open, bracket exits) ──
        "avg_plan_return_5d": _avg(labeled, "plan_return_5d"),
        "plan_exit_counts": plan_exit_counts,
        # ── Candidate-universe outcomes (counterfactual + pooled bands) ──
        "candidate_band_n": len(cand_covered),
        "candidate_band_coverage_5d": (
            round(sum(1 for b in cand_covered if b) / len(cand_covered), 4)
            if cand_covered
            else None
        ),
        "pick_percentile_n": len(pick_pcts),
        "avg_pick_percentile_5d": (
            round(sum(pick_pcts) / len(pick_pcts), 4) if pick_pcts else None
        ),
        "best": {
            "symbol": best["symbol"],
            "date": best["date"],
            "fwd_5d": best["fwd_return_5d"],
        },
        "worst": {
            "symbol": worst["symbol"],
            "date": worst["date"],
            "fwd_5d": worst["fwd_return_5d"],
        },
        "repair": mark.view("picks"),
        "sides": {
            side: _side(rows_)
            for side, rows_ in mark.split(
                labeled, lambda r: date.fromisoformat(str(r["date"])[:10])
            ).items()
        },
    }


async def whatif_equity_curve(
    repo: Any, *, limit: int = 500, start: float = 100.0
) -> dict[str, Any]:
    """Equity curve of *taking every scored stock-of-the-day pick*.

    Honest "would this have made money?" — compounds each scored pick's 5-day
    forward return in date order (buy the pick, hold 5 trading days, repeat),
    against the same-pick SPUS benchmark. Sequential/non-overlapping is an
    approximation (real picks overlap), but it's a fair directional read.
    One pick per day (``one_per_day``): a re-generated day is one trade, not two.
    """
    rows = one_per_day(await repo.get_recent_recommendations(limit=limit))
    scored = sorted(
        (r for r in rows if r.get("fwd_return_5d") is not None),
        key=lambda r: (r.get("date", ""), r.get("id", 0)),
    )
    if not scored:
        return {"available": False, "n": 0, "points": []}

    equity = start
    bench_equity = start
    plan_equity = start
    plan_n = 0
    points: list[dict[str, Any]] = []
    for r in scored:
        equity *= 1.0 + r["fwd_return_5d"] / 100.0
        b = r.get("benchmark_return_5d")
        if b is not None:
            bench_equity *= 1.0 + b / 100.0
        p = r.get("plan_return_5d")
        if p is not None:
            plan_equity *= 1.0 + p / 100.0
            plan_n += 1
        points.append(
            {
                "date": r["date"],
                "symbol": r["symbol"],
                "equity": round(equity, 2),
                "benchmark": round(bench_equity, 2),
            }
        )
    return {
        "available": True,
        "n": len(scored),
        "start": start,
        "final_equity": round(equity, 2),
        "total_return_pct": round((equity / start - 1.0) * 100, 2),
        "benchmark_return_pct": round((bench_equity / start - 1.0) * 100, 2),
        "benchmark": DEFAULT_BENCHMARK,
        # The stated plan (buy at the open, bracket at target/stop, time-exit
        # at 5 sessions) — vs the buy-close-hold-5d curve above.
        "plan_n": plan_n,
        "plan_return_pct": (round((plan_equity / start - 1.0) * 100, 2) if plan_n else None),
        "points": points,
    }
