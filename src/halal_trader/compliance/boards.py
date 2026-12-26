"""Whose word the screen takes on a day, and which companies each could speak of.

Two halal funds of US companies hold every company their Shariah board passes:
SPUS and HLAL (``index_veto.views_at``, from the table their lists are kept in).
What they leave out counts only if they could have held it, so the screen also
reads three lists that say nothing of a US company's business and have no place in
that table:

* the S&P 500, which SPUS chooses from, as State Street's fund of it (SPYM)
  holds it. HLAL chooses from FTSE USA, whose companies nobody publishes for
  free: there the size range stands (``index_veto.SIZE_PERCENTILE``);
* the halal funds of the world outside the United States, SPWO and UMMA. The
  index houses count a company they hold as foreign, so neither US fund could
  hold it, and it passed a Shariah board of its own.

A screen of today reads the lists the funds' houses published (``lists``,
fund_lists.py). Where one could not be taken the last one that could stands in
(``kept``), and for a past day, or with none kept, the fund's newest SEC filing
by then: two to five months old, and without tickers for SPYM, whose companies
are then matched by CUSIP and by name (493 of 503 on 2026-12-22, the rest banks,
media and brewers our own rules exclude, and CRH). A missing list makes the
screen stricter, not blind: beside an old S&P 500 SPUS is held to its size range
too (``index_veto.PARENT_AGE``), and a foreign company no world fund is known to
hold is held to HLAL's silence like any other.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Final
from xml.etree import ElementTree as ET

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.etf_holdings import (
    CUSIP,
    HALAL_ETFS,
    MAX_AGE,
    FundSeries,
    nport_filings,
    parse_nport,
    sync_holdings,
)
from halal_trader.compliance.fund_lists import (
    DailyList,
    FundHouses,
    Kept,
    read_lists,
    store_lists,
)
from halal_trader.compliance.index_veto import (
    LEAVES_OUT,
    Exclusion,
    IndexView,
    cusip_symbols,
    view_of,
    views_at,
)
from halal_trader.compliance.sec import SecClient, SecUnavailable
from halal_trader.compliance.successors import lineage
from halal_trader.events.renames import ticker_history

logger = logging.getLogger(__name__)

# From sec.gov/files/company_tickers_mf.json (2026-12-22).
PARENTS: Final = {"SPUS": FundSeries("SPYM", 1064642, "S000006983")}
WORLD: Final = (
    FundSeries("SPWO", 1989916, "S000083496"),
    FundSeries("UMMA", 1683471, "S000074340"),
)


@dataclass(frozen=True, slots=True)
class Boards:
    funds: tuple[IndexView, ...] = ()
    parents: Mapping[str, IndexView] = field(default_factory=dict)  # fund -> what it chooses from
    abroad: tuple[IndexView, ...] = ()
    as_of: date | None = None


async def _filed(
    sec: SecClient, fund: FundSeries, as_of: date, cusips: Mapping[str, str]
) -> IndexView | None:
    """The fund's holdings of the newest day that its SEC filings had shown by ``as_of``,
    if one of them is recent enough: an old quarter's can be corrected after a newer one."""
    views = []
    try:
        for filed, url in await nport_filings(sec, fund):
            if not as_of - MAX_AGE < filed <= as_of or not (body := await sec.text(url)):
                continue
            series, period_end, holdings = parse_nport(body)
            if series == fund.series_id and period_end is not None:
                if fund in WORLD:
                    # Its filings give the ticker of the share's own exchange. In those of
                    # late 2026 thirteen were another company's in New York: NXT is Next, the
                    # shop, and here Nextpower. So its companies go by name.
                    holdings = [replace(h, ticker=None) for h in holdings]
                views.append(view_of(fund.symbol, filed, period_end, holdings, cusips))
    except (SecUnavailable, httpx.HTTPError, ET.ParseError, ValueError) as exc:
        logger.warning("halal screen: %s's filings not read: %r", fund.symbol, exc)
    return _newest(views)


def _newest(views: Iterable[IndexView]) -> IndexView | None:
    return max(views, key=lambda v: (v.period_end or date.min, v.filed), default=None)


async def boards_at(
    sec: SecClient,
    engine: AsyncEngine,
    as_of: date,
    *,
    lists: Mapping[str, DailyList] | None = None,
    kept: Kept | None = None,
) -> Boards:
    """The lists that stand on ``as_of``. ``lists``: today's, for a screen of today
    (``fund_lists.read_lists``), whether or not they are on file; ``kept``: where the
    earlier ones of the funds not in ``etf_holdings`` are."""
    cusips = await cusip_symbols(engine)

    def view(got: DailyList) -> IndexView:
        return view_of(got.fund, got.day, got.day, got.holdings, cusips)

    today = {fund: view(got) for fund, got in (lists or {}).items()}
    stored = {v.etf: v for v in await views_at(engine, as_of)}
    funds = {**stored, **{f.symbol: today[f.symbol] for f in HALAL_ETFS if f.symbol in today}}
    if not funds:
        return Boards(as_of=as_of)  # no halal fund on file: nothing for the others to explain

    async def known(series: FundSeries) -> IndexView | None:
        if series.symbol in today:
            return today[series.symbol]
        last = kept.newest(series.symbol, as_of) if kept is not None else None
        found = [await _filed(sec, series, as_of, cusips)]
        if last is not None and last.day > as_of - MAX_AGE:
            found.append(view(last))
        return _newest(v for v in found if v is not None)

    parents = {
        fund: listed
        for fund, series in PARENTS.items()
        if fund in funds and (listed := await known(series)) is not None
    }
    abroad = [listed for series in WORLD if (listed := await known(series)) is not None]
    return Boards(tuple(funds[f] for f in sorted(funds)), parents, tuple(abroad), as_of)


async def boards_today(
    sec: SecClient, houses: FundHouses, engine: AsyncEngine, today: date, kept: Kept
) -> tuple[Boards, list[str]]:
    """The boards for a screen of today, every list taken kept for the days one is not;
    and, in words, each daily list that could not be taken."""
    behind = []
    try:
        await sync_holdings(sec, engine)
    except Exception as exc:  # noqa: BLE001 -- the filings only stand in for the daily lists
        logger.error("halal screen: the funds' SEC filings not read: %r", exc)
        behind.append(f"the funds' SEC filings could not be read: {exc!r}"[:300])
    lists, problems = await read_lists(houses, engine, today, kept)
    problems = behind + problems
    try:
        await store_lists(engine, lists, kept)
    except Exception as exc:  # noqa: BLE001 -- this screen has them; only a later one would not
        logger.error("halal screen: today's fund lists not kept: %r", exc)
        problems.append(f"today's fund lists could not be kept: {exc!r}"[:300])
    return await boards_at(sec, engine, today, lists=lists, kept=kept), problems


async def last_exclusions(
    engine: AsyncEngine, as_of: date, ciks: Mapping[str, int]
) -> dict[str, Exclusion]:
    """Symbol -> the last screen before ``as_of`` where a fund that could hold the
    company left it out, for the companies no fund has held since.

    What each fund said is on every row from v16 on (``funds``), also of a company
    that failed one of our own numbers that day: a betting company too much in debt
    is no less refused for it. Before, only HLAL's word on a company that passed
    counts: SPUS's was read into its silence on companies it cannot hold.
    """
    if not ciks:
        return {}
    filers = {s: lineage(cik) for s, cik in ciks.items()}  # a refusal outlives a new registrant
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT DISTINCT ON (cik) cik, as_of, etf FROM ("
                "SELECT h.cik, h.as_of, f.key AS etf FROM halal_screen_current h, "
                "jsonb_each_text(coalesce(h.metrics->'funds', '{}'::jsonb)) f "
                "WHERE h.cik = ANY(:c) AND h.as_of < :d AND f.value = :no "
                "UNION ALL "
                "SELECT h.cik, h.as_of, 'HLAL' FROM halal_screen_current h, "
                "jsonb_array_elements_text(h.reasons) r "
                "WHERE h.cik = ANY(:c) AND h.as_of < :d AND r LIKE 'excluded by HLAL%'"
                ") x ORDER BY cik, as_of DESC, etf"
            ),
            {"c": sorted({c for f in filers.values() for c in f}), "d": as_of, "no": LEAVES_OUT},
        )
        last = {int(r.cik): Exclusion(str(r.etf), r.as_of) for r in rows}
    refused = {
        s: max((last[c] for c in f if c in last), key=lambda no: no.as_of)
        for s, f in filers.items()
        if any(c in last for c in f)
    }
    held = await _last_held(engine, as_of, refused)
    return {s: no for s, no in refused.items() if s not in held or held[s] <= no.as_of}


async def _last_held(engine: AsyncEngine, as_of: date, symbols: Collection[str]) -> dict[str, date]:
    """Symbol -> the newest day a halal fund's list held it, by ticker or by its CUSIP;
    a ticker counts from the day the company took it (IR was another company before)."""
    since = ticker_history().since
    asked = sorted(symbols)
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "WITH asked AS (SELECT unnest(CAST(:s AS TEXT[])) AS ticker, "
                "unnest(CAST(:since AS DATE[])) AS since), "
                "named AS (SELECT DISTINCT a.ticker, a.since, h.cusip FROM etf_holdings h "
                "JOIN asked a ON h.ticker = a.ticker AND h.period_end >= a.since) "
                "SELECT n.ticker, max(h.period_end) AS day FROM named n JOIN etf_holdings h "
                "ON (h.ticker = n.ticker AND h.period_end >= n.since) "
                "OR (h.cusip = n.cusip AND h.cusip ~ :cusip) "
                "WHERE h.filed <= :d GROUP BY n.ticker"
            ),
            {
                "s": asked,
                "since": [since.get(s, date(1970, 1, 1)) for s in asked],
                "d": as_of,
                "cusip": CUSIP,
            },
        )
        return {r.ticker: r.day for r in rows}
