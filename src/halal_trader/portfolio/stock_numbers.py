"""The numbers investors read off a company's filings, for the stock page.

Read from the SEC's company facts (the XBRL every 10-K and 10-Q carries) and
kept in ``stock_numbers``, one row per symbol, so a page opens without asking
the SEC and a sector's median can be taken over the rows already there.

Flows (revenue, earnings, cash from operations, capital spending) are trailing
twelve months: the last annual figure, plus this fiscal year's year-to-date,
minus the same span a year before. Balances (equity, current assets and
liabilities) are the newest on file. A figure that cannot be made that way is
missing, never estimated. Ratios that need a price are made at read time
(``ratios``), from the shares and debt the halal screen already read.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from statistics import median
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.sectors import company_sector

logger = logging.getLogger(__name__)

FLOWS: Final[dict[str, tuple[str, ...]]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
}
BALANCES: Final[dict[str, tuple[str, ...]]] = {
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "current_assets": ("AssetsCurrent",),
    "current_liabilities": ("LiabilitiesCurrent",),
}

YEAR = (350, 380)  # days an annual span may cover (52/53-week years included)
BEHIND = timedelta(days=366)  # how far a figure may end before the company's newest
STALE = timedelta(days=7)  # a row older than this is read again at night
A_NIGHT = 60  # rows refreshed a night: the whole halal list within a week
MIN_PEERS = 5  # a sector median of fewer companies says little


def _span(item: dict[str, Any]) -> int | None:
    if not item.get("start") or not item.get("end"):
        return None
    return (date.fromisoformat(item["end"]) - date.fromisoformat(item["start"])).days


# The reports that carry a company's accounts. A proxy statement or a
# registration repeats figures, sometimes as a placeholder (a 0 for the year).
PERIODIC: Final = ("10-K", "10-Q", "10-KT", "20-F", "40-F")


def _periodic(form: str | None) -> bool:
    return form is None or form.removesuffix("/A") in PERIODIC


def _items(facts: dict[str, Any], concepts: tuple[str, ...]) -> list[dict[str, Any]]:
    """The concept with the newest USD figures: companies tag one line one way,
    and some change tags over the years (an old tag's last figure is stale)."""
    best: list[dict[str, Any]] = []
    for concept in concepts:
        units = (facts.get(concept) or {}).get("units") or {}
        rows = [
            i
            for i in units.get("USD") or []
            if "val" in i and i.get("end") and _periodic(i.get("form"))
        ]
        if rows and (not best or max(i["end"] for i in rows) > max(i["end"] for i in best)):
            best = rows
    return best


def _latest_per_span(items: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    """(start, end) -> value as last restated: a later filing may correct an earlier one."""
    best: dict[tuple[str, str], tuple[str, float]] = {}
    for i in items:
        if not i.get("start"):
            continue
        key = (i["start"], i["end"])
        filed = i.get("filed") or ""
        if key not in best or filed >= best[key][0]:
            best[key] = (filed, float(i["val"]))
    return {k: v for k, (_, v) in best.items()}


def ttm(items: list[dict[str, Any]], *, at: date | None = None) -> tuple[float, date] | None:
    """Twelve months to the newest period end (or to ``at``): annual + YTD - YTD a year before."""
    spans = _latest_per_span(items)
    years = sorted(
        (
            (date.fromisoformat(s), date.fromisoformat(e), v)
            for (s, e), v in spans.items()
            if YEAR[0] <= (date.fromisoformat(e) - date.fromisoformat(s)).days <= YEAR[1]
        ),
        key=lambda t: t[1],
    )
    if at is not None:
        years = [y for y in years if y[1] <= at]
    if not years:
        return None
    fy_start, fy_end, fy = years[-1]
    # this fiscal year's year-to-date: starts the day after the annual period ends
    ytds = sorted(
        (
            (date.fromisoformat(e), v)
            for (s, e), v in spans.items()
            if abs((date.fromisoformat(s) - fy_end).days - 1) <= 7
            and 80 <= (date.fromisoformat(e) - date.fromisoformat(s)).days < YEAR[0]
            and (at is None or date.fromisoformat(e) <= at)
        ),
    )
    if not ytds:
        return fy, fy_end
    ytd_end, ytd = ytds[-1]
    length = (ytd_end - fy_end).days
    before = [
        v
        for (s, e), v in spans.items()
        if abs((date.fromisoformat(s) - fy_start).days) <= 7
        and abs((date.fromisoformat(e) - date.fromisoformat(s)).days + 1 - length) <= 7
    ]
    if not before:
        return fy, fy_end
    return fy + ytd - before[0], ytd_end


def newest(items: list[dict[str, Any]]) -> tuple[float, date] | None:
    """The newest balance on file (an instant: no start)."""
    points = [
        (date.fromisoformat(i["end"]), i.get("filed") or "", float(i["val"]))
        for i in items
        if not i.get("start")
    ]
    if not points:
        return None
    end, _, value = max(points)
    return value, end


def compute(facts: dict[str, Any]) -> dict[str, Any]:
    """The raw figures a stock page needs, from one company's facts (``us-gaap``).

    A figure ending more than ``BEHIND`` before the company's newest is dropped:
    it comes from a tag the company stopped using, not from this year.
    """
    got: dict[str, tuple[float, date]] = {}
    for name, concepts in FLOWS.items():
        items = _items(facts, concepts)
        flow = ttm(items)
        if flow is None:
            continue
        got[name] = flow
        if name == "revenue":
            prior = ttm(items, at=flow[1] - timedelta(days=330))
            # the twelve months before must end about a year earlier, or growth is not over a year
            if prior is not None and 350 <= (flow[1] - prior[1]).days <= 380:
                got["revenue_prior"] = (prior[0], flow[1])
    for name, concepts in BALANCES.items():
        balance = newest(_items(facts, concepts))
        if balance is not None:
            got[name] = balance
    if not got:
        return {}
    last = max(end for _, end in got.values())
    out: dict[str, Any] = {k: v for k, (v, end) in got.items() if last - end <= BEHIND}
    out["period_end"] = last.isoformat()
    filed = [
        i.get("filed") or ""
        for c in (*FLOWS.values(), *BALANCES.values())
        for i in _items(facts, c)
    ]
    if filed:
        out["filed"] = max(filed)
    return out


def _div(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0:
        return None
    return a / b


def ratios(
    raw: dict[str, Any], *, price: float | None, shares: float | None, debt: float | None
) -> dict[str, float | None]:
    """The ratios, from the raw figures, a price, the shares out and interest-bearing debt."""
    cap = price * shares if price and shares else None
    earnings = raw.get("net_income")
    fcf = (
        raw["operating_cash_flow"] - raw.get("capex", 0.0)
        if raw.get("operating_cash_flow") is not None
        else None
    )
    equity = raw.get("equity")
    growth = _div(raw.get("revenue"), raw.get("revenue_prior"))
    return {
        "market_cap": cap,
        # a loss has no meaningful P/E: shown as "loss-making", not a negative multiple
        "pe": _div(cap, earnings) if earnings and earnings > 0 else None,
        "ps": _div(cap, raw.get("revenue")),
        "pb": _div(cap, equity) if equity and equity > 0 else None,
        "fcf_yield": _div(fcf, cap),
        "roe": _div(earnings, equity) if equity and equity > 0 else None,
        "gross_margin": _div(raw.get("gross_profit"), raw.get("revenue")),
        "operating_margin": _div(raw.get("operating_income"), raw.get("revenue")),
        "net_margin": _div(earnings, raw.get("revenue")),
        "revenue_growth": None if growth is None else growth - 1,
        "debt_to_equity": _div(debt, equity) if equity and equity > 0 else None,
        "current_ratio": _div(raw.get("current_assets"), raw.get("current_liabilities")),
    }


# What the page shows, in its groups. ``kind``: "x" a multiple, "pct" a share.
# ``better``: which way is better, for the sentence beside the median; None when neither.
GROUPS: Final[list[tuple[str, list[tuple[str, str, str, str | None]]]]] = [
    (
        "Valuation",
        [
            ("pe", "Price to earnings", "x", "low"),
            ("ps", "Price to sales", "x", "low"),
            ("pb", "Price to book", "x", "low"),
            ("fcf_yield", "Free cash flow yield", "pct", "high"),
        ],
    ),
    (
        "Quality",
        [
            ("roe", "Return on equity", "pct", "high"),
            ("gross_margin", "Gross margin", "pct", "high"),
            ("operating_margin", "Operating margin", "pct", "high"),
            ("net_margin", "Net margin", "pct", "high"),
        ],
    ),
    (
        "Growth",
        [
            ("revenue_growth", "Revenue growth, a year", "pct", "high"),
        ],
    ),
    (
        "Balance sheet",
        [
            ("debt_to_equity", "Debt to equity", "x", "low"),
            ("current_ratio", "Current ratio", "x", "high"),
        ],
    ),
]


def view(
    mine: dict[str, float | None], peers: list[dict[str, float | None]]
) -> list[dict[str, Any]]:
    """The groups as the page shows them: each figure beside its sector's halal median."""
    out = []
    for title, items in GROUPS:
        rows = []
        for key, label, kind, better in items:
            values = [v for p in peers if (v := p.get(key)) is not None]
            mid = median(values) if len(values) >= MIN_PEERS else None
            rows.append(
                {
                    "key": key,
                    "label": label,
                    "kind": kind,
                    "better": better,
                    "value": mine.get(key),
                    "sector_median": mid,
                    "peers": len(values),
                }
            )
        out.append({"title": title, "items": rows})
    return out


# ── storage ───────────────────────────────────────────────────────────


async def stored(engine: AsyncEngine, symbol: str) -> dict[str, Any] | None:
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                text("SELECT raw, computed_at FROM stock_numbers WHERE symbol = :s"), {"s": symbol}
            )
        ).first()
    return None if row is None else {"raw": row.raw, "computed_at": row.computed_at}


async def store(engine: AsyncEngine, symbol: str, cik: int, raw: dict[str, Any]) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO stock_numbers (symbol, cik, raw, computed_at) "
                "VALUES (:s, :c, CAST(:r AS JSONB), :t) "
                "ON CONFLICT (symbol) DO UPDATE "
                "SET cik = :c, raw = CAST(:r AS JSONB), computed_at = :t"
            ),
            {"s": symbol, "c": cik, "r": json.dumps(raw), "t": datetime.now(UTC)},
        )


async def peers(
    engine: AsyncEngine, as_of: date, sector: str, symbol: str
) -> list[dict[str, float | None]]:
    """Every other halal company in ``sector`` with numbers on file, its ratios
    at the screen's price."""
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT h.symbol, h.sic_description, h.metrics, n.raw "
                    "FROM halal_screen_current h JOIN stock_numbers n USING (symbol) "
                    "WHERE h.as_of = :d AND h.verdict = 'halal' AND h.symbol <> :s"
                ),
                {"d": as_of, "s": symbol},
            )
        ).all()
    out = []
    for r in rows:
        if company_sector(r.symbol, r.sic_description) != sector:
            continue
        m = r.metrics or {}
        out.append(
            ratios(
                r.raw,
                price=m.get("price"),
                shares=m.get("shares_outstanding"),
                debt=m.get("interest_bearing_debt"),
            )
        )
    return out


async def refresh(
    engine: AsyncEngine, sec: Any, *, most: int = A_NIGHT, now: datetime | None = None
) -> int:
    """Read again the halal companies whose numbers are missing or older than ``STALE``,
    oldest first, at most ``most``. Returns how many were stored."""
    from halal_trader.halal import strict
    from halal_trader.market_hours import today_eastern

    as_of = await strict.newest_screen(engine, on_or_before=today_eastern())
    if as_of is None:
        return 0
    cutoff = (now or datetime.now(UTC)) - STALE
    async with engine.connect() as conn:
        due = (
            await conn.execute(
                text(
                    "SELECT h.symbol, h.cik FROM halal_screen_current h "
                    "LEFT JOIN stock_numbers n USING (symbol) "
                    "WHERE h.as_of = :d AND h.verdict = 'halal' AND h.cik IS NOT NULL "
                    "AND (n.computed_at IS NULL OR n.computed_at < :c) "
                    "ORDER BY n.computed_at NULLS FIRST, h.symbol LIMIT :m"
                ),
                {"d": as_of, "c": cutoff, "m": most},
            )
        ).all()
    done = 0
    for r in due:
        try:
            facts = (await sec.company_facts(int(r.cik))).get("us-gaap") or {}
        except Exception as exc:  # noqa: BLE001 -- one company's failure is not the night's
            logger.warning("stock numbers: %s not read: %r", r.symbol, exc)
            continue
        await store(engine, r.symbol, int(r.cik), compute(facts))
        done += 1
    return done
