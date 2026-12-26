"""The index veto: an index Shariah board's exclusion fails our screen too.

The operator chose the strict option (2026-10-02). SPUS (S&P 500 Shariah)
and HLAL (FTSE USA Shariah) hold every company their Shariah board passes
within their parent index. A company our screen passes, and the ETF could
hold and does not, was excluded by that board, often for an activity a SIC
code cannot see (Meta's advertising, Mastercard's payments, a retailer's
alcohol sales). Strict means the exclusion stands here as well.

* **Could hold** is known for SPUS: the companies of the S&P 500, whatever
  their size (``parents``, compliance/boards.py). For HLAL it is the ETF's own
  size range: at or above the 20th percentile market cap of the names it holds
  that this screen run also priced. Outside it the ETF has no opinion, and none
  is taken. Until v16 SPUS had only the size range too: it said nothing of the
  smaller members it leaves out (NVR, Dollar Tree, FactSet), and "no" to large
  companies it cannot hold.
* **An old list of the S&P 500** (over ``PARENT_AGE``: a filing always is) says who
  was in it, not who has joined since. Then SPUS's size range counts as well, as
  it does where the list is not known at all: a company SPUS leaves out must not
  pass because a file could not be read. Such a "no" is a guess, so it fails the
  company that day and is not noted as the fund's word (``ScreenResult.funds``).
* **Not a US company:** one that a halal fund of the world outside the United
  States holds (``abroad``: SPWO, UMMA; ``held_exactly``), or that files as a
  foreign issuer (``foreign``), is in neither parent index, however large
  (Shopify, Waste Connections, Toyota). Its absence says nothing, and that fund's
  own Shariah board passed it. A company on the S&P 500's own list is a US one
  whatever else holds it: both funds' silence counts.
* **Point in time:** holdings count from the day they became public (a
  filing's date, or the day of a list the fund's house published itself) and
  lapse after ``MAX_AGE``. Of the lists public by then the newest day's counts,
  so a filing that comes out in January for October does not displace December's
  daily list. There are none before mid-2020, so earlier screens carry no veto;
  backtests before then are correspondingly less strict.
* **Matching** is by ticker, else by company name: an N-PORT line without
  a ticker must not get a held company vetoed. A missing ticker is first
  recovered from the same CUSIP in any other filing (CUSIPs identify the
  security; SPUS's older filings omit most tickers, HLAL's carry them).
  Names are compared after stripping fund-administrator styling that
  SEC's company names do not use ("Cisco Systems Inc/Delaware",
  "salesforce.com Inc", "TJX Cos Inc/The"); without that, SPUS's 2021
  holdings of Cisco, Salesforce, Lowe's, TJX and Estee Lauder read as
  exclusions.
* **Renamed companies** are screened under today's ticker, which a holding
  from before the change does not carry, and their SEC name has usually
  changed too: SPUS held Meta as FB and HLAL held Corpay as FLT, and both
  read as exclusions. A view also holds a company under an old ticker
  (``events.renames.TICKER_RENAMES``) when its holdings are dated within
  the days that ticker named the company (``renames.news_window``: up to
  the last session under it, plus the grace sessions, never past its
  handover). A reused ticker therefore never counts for its former owner
  after the switch: IR in a 2020 holding is Gardner Denver, not Trane.
* **Today's ticker**, as a filing reports it, counts for the company
  trading under it today only from the day that company took it
  (``renames.held_since``): IR in a 2019 holding is Ingersoll-Rand plc
  (Trane today), not Gardner Denver. An undated view is dated by its
  filing, which its holdings precede.
* **A ticker recovered from a CUSIP** comes from the newest filing that
  reports one for the security, and names the company of that filing's
  day (``renames.owner``), by its symbol today: Fortune Brands' CUSIP,
  last reported as FBHS in 2022, is FBIN's; Gap's, last reported as GPS
  in 2020, is GAP's. A CUSIP is one security for life, so that symbol
  counts at any date, but never as an old ticker (``held_as``): Gardner
  Denver's CUSIP, recovered as IR, is never Trane's IR. SPUS's ticker-less
  filings of 2021-22 hold Meta and Revvity only through their CUSIPs.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Final, NamedTuple

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance import businesses_read
from halal_trader.compliance.aaoifi import ScreenResult, mixed_activity
from halal_trader.compliance.etf_holdings import CUSIP, MAX_AGE, Holding
from halal_trader.events.renames import ticker_history

PARENT_AGE = timedelta(days=14)  # an older list of the S&P 500 may miss who has joined since
SIZE_PERCENTILE = 20.0
MIN_PRICED = 30  # held names this run must price before the size range means anything

# What a fund says of a company (ScreenResult.funds); one we cannot tell of is not there.
HOLDS: Final = "holds"
LEAVES_OUT: Final = "leaves out"  # it could hold it and does not
SILENT: Final = "silent"  # it could not hold it: nothing follows

PARENT_NAMES: Final = {"SPUS": "S&P 500"}  # the index a fund chooses from, where its list is known
RECALLED: Final = "once excluded: "  # how ``recall``'s reason starts
_SINCE: Final = "and no fund has held it since; it is now outside every fund's range"
UNVERIFIED: Final = "business activity unverified: "  # how ``require_board``'s starts
UNREAD: Final = "nobody has read what it does"


def name_key(name: str) -> str:
    """A company name in a form N-PORT holdings and SEC company names share."""
    from halal_trader.compliance.delisted import normalize

    return re.sub(r"\bcos\b", "companies", normalize(_base(name)))


def _base(name: str) -> str:
    base = name.split("/")[0]  # "Cisco Systems Inc/Delaware", "TJX COMPANIES INC /DE/"
    return re.sub(r"\.com\b", "", base, flags=re.IGNORECASE).replace("'", "").replace("’", "")


_FORMS: Final = {"incorporated": "inc", "corporation": "corp", "company": "co", "limited": "ltd"}


def full_name_key(name: str) -> str:
    """``name_key`` with the legal form and words like "Group" kept: "Compass Group PLC",
    the caterer, is not "Compass, Inc.", the estate agent."""
    words = re.sub(r"[^a-z0-9]+", " ", _base(name).lower().replace("&", " and ").replace(".", ""))
    return " ".join(_FORMS.get(w, w) for w in words.split())


@dataclass(frozen=True, slots=True)
class IndexView:
    etf: str
    filed: date
    tickers: frozenset[str]  # as the filing reports them
    names: frozenset[str]
    # The day the holdings are as of (N-PORT's period end). Without it an
    # old ticker cannot be dated, and none counts.
    period_end: date | None = None
    # Today's symbols of the holdings the filing gives no ticker for,
    # recovered from their CUSIP.
    recovered: frozenset[str] = frozenset()
    full_names: frozenset[str] = frozenset()  # ``full_name_key`` of each


def held_by_ticker(view: IndexView, symbol: str) -> bool:
    """Whether the view holds the company trading as ``symbol`` today by that ticker.

    A reported ticker counts from the day that company took it
    (``renames.held_since``), the view dated by its holdings, else by its
    filing; a recovered one at any date.
    """
    if symbol in view.recovered:
        return True
    if symbol not in view.tickers:
        return False
    since = ticker_history().since.get(symbol)
    return since is None or (view.period_end or view.filed) >= since


def held_as(view: IndexView, symbol: str) -> str | None:
    """The old ticker the view holds ``symbol``'s company under, if any.

    One of the company's former tickers is among those the filing reports
    (never a recovered one), and the holdings are dated within the days it
    named the company.
    """
    if view.period_end is None:
        return None
    history = ticker_history()
    for old in history.olds.get(symbol, ()):
        _, first, last = history.windows[old]
        if old in view.tickers and first <= view.period_end <= last:
            return old
    return None


def held(view: IndexView, symbol: str, title: str) -> bool:
    """Whether the view holds the company trading as ``symbol``, SEC name ``title``:
    by today's ticker (``held_by_ticker``), by an old ticker of its own day
    (``held_as``), or by name."""
    if held_by_ticker(view, symbol) or held_as(view, symbol) is not None:
        return True
    key = name_key(title)
    return bool(key) and key in view.names


# A company's name on its filings -> its name on a fund's list, where the two differ by more
# than the way they are written (each as ``full_name_key``; read on the lists of 2026-12-28).
LISTED_AS: Final[Mapping[str, str]] = {
    "alcon inc": "alcon ag",
    "canadian natural resources ltd": "canadian nat res ltd",
    "novo nordisk a s": "novo nordisk a",  # "A/S": the slash ends the name
    "sanofi": "sanofi sa",
}


def held_exactly(view: IndexView, symbol: str, title: str) -> bool:
    """``held``, where a likeness of names proves too little.

    So for a halal fund of the world outside the United States: most of its lines carry
    no US ticker, and the match lifts both US funds' word. And for a foreign company on
    any list: a fund's word is what lets it pass. The whole name must agree, or be the
    one ``LISTED_AS`` gives.
    """
    if held_by_ticker(view, symbol) or held_as(view, symbol) is not None:
        return True
    key = full_name_key(title)
    return bool(key) and (key in view.full_names or LISTED_AS.get(key) in view.full_names)


async def cusip_symbols(engine: AsyncEngine) -> dict[str, str]:
    """CUSIP -> today's symbol of the security: the company the newest filing
    reporting a ticker for it names on its day.

    A CUSIP names one security for life; only reuse after a delisting could
    mislead, and then towards "held", which a veto treats as no exclusion. Only
    a real one (``etf_holdings.CUSIP``): both ETFs' filings since 2022 write "N/A"
    for some foreign-registered names, and that placeholder would give every such
    line without a ticker one arbitrary ticker of the others.
    """
    history = ticker_history()
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT DISTINCT ON (cusip) cusip, ticker, period_end FROM etf_holdings "
                "WHERE ticker IS NOT NULL AND cusip ~ :cusip "
                "ORDER BY cusip, filed DESC, period_end DESC, ticker"
            ),
            {"cusip": CUSIP},
        )
        return {
            r.cusip: symbol
            for r in rows
            if (symbol := history.owner(str(r.ticker).upper(), r.period_end, None)) is not None
        }


def view_of(
    fund: str,
    filed: date,
    period_end: date | None,
    holdings: Iterable[Holding],
    cusips: Mapping[str, str],
) -> IndexView:
    """A fund's list as the screen reads it; ``cusips``: ``cusip_symbols``."""
    tickers: set[str] = set()
    recovered: set[str] = set()
    names: set[str] = set()
    full_names: set[str] = set()
    for h in holdings:
        if h.ticker:
            tickers.add(h.ticker.upper())
        elif found := cusips.get(h.cusip):
            recovered.add(found)
        if key := name_key(h.name):
            names.add(key)
            full_names.add(full_name_key(h.name))
    return IndexView(
        fund,
        filed,
        frozenset(tickers),
        frozenset(names),
        period_end,
        frozenset(recovered),
        frozenset(full_names),
    )


async def views_at(engine: AsyncEngine, as_of: date) -> list[IndexView]:
    """Each ETF's newest holdings public on or before ``as_of`` and not older than MAX_AGE."""
    cusips = await cusip_symbols(engine)
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT h.etf, h.filed, h.period_end, h.ticker, h.name, h.cusip, h.weight_pct "
                "FROM etf_holdings h "
                "JOIN (SELECT DISTINCT ON (etf) etf, filed FROM etf_holdings "
                "WHERE filed <= :d AND filed > :oldest GROUP BY etf, filed "
                "ORDER BY etf, max(period_end) DESC, filed DESC) l "
                "ON l.etf = h.etf AND l.filed = h.filed"
            ),
            {"d": as_of, "oldest": as_of - MAX_AGE},
        )
        lists: dict[tuple[str, date], dict[date, list[Holding]]] = {}
        for r in rows:
            lists.setdefault((r.etf, r.filed), {}).setdefault(r.period_end, []).append(
                Holding(r.ticker, str(r.name), str(r.cusip), float(r.weight_pct))
            )
    views = []
    for (etf, filed), periods in sorted(lists.items()):
        if filed in periods:  # a house's own list, whatever filing came out that day
            periods = {filed: periods[filed]}
        # One filing reports one period (true of every stored filing on 2026-10-11).
        # One that reports several cannot say which period a holding is of, so it
        # counts no old ticker rather than date every holding by the latest (IAC
        # would then count for PPLI in holdings of before 2020-07-01).
        period_end = next(iter(periods)) if len(periods) == 1 else None
        views.append(
            view_of(etf, filed, period_end, (h for x in periods.values() for h in x), cusips)
        )
    return views


class Peer(NamedTuple):
    """A name screened on the same date but outside this run (its stored row)."""

    market_cap: float | None  # 0 for a foreign company whose size we do not know
    title: str  # SEC company name


def apply_veto(
    results: Sequence[ScreenResult],
    titles: Mapping[str, str],
    views: Sequence[IndexView],
    peers: Mapping[str, Peer] | None = None,
    *,
    parents: Mapping[str, IndexView] | None = None,
    abroad: Sequence[IndexView] = (),
    foreign: Collection[str] = (),
    as_of: date | None = None,
) -> list[ScreenResult]:
    """Fail every pass an index could hold and left out; note what each fund says of each name.

    ``peers`` serve a re-screen of a few names: the date's other screened
    names, which size each index's range as the full run did. Without them
    a handful of names prices too few held ones (MIN_PRICED) and nothing is
    vetoed on size. They are never vetoed themselves.

    ``parents``: fund -> the list it chooses from, where that is known: its
    members are what the fund could hold, whatever their size. By ``as_of``, the
    screen's day, a list may be too old to say who is not in it (``PARENT_AGE``;
    any list is, without ``as_of``). ``abroad``: the halal funds of the world
    outside the United States, and ``foreign`` the symbols that file as foreign
    issuers: neither index could hold those companies.
    """
    out = list(results)
    peers = peers or {}
    caps = {s: p.market_cap for s, p in peers.items()}
    caps.update({r.symbol: r.metrics.get("market_cap") for r in results})
    # A foreign company whose report nobody has opened has no size. One a fund holds stays
    # in its range, at the bottom: left out, it would move the range up, and the companies
    # at its edge (Hubbell, on 2026-12-23) out of the fund's "no".
    caps.update({s: 0.0 for s in foreign if s in caps and caps[s] is None})
    titles = {**{s: p.title for s, p in peers.items()}, **titles}
    funds = [
        {w.etf: HOLDS for w in abroad if held_exactly(w, r.symbol, titles.get(r.symbol, ""))}
        for r in results
    ]
    elsewhere = [
        (bool(f) or r.symbol in foreign)
        and not any(held(p, r.symbol, titles.get(r.symbol, "")) for p in (parents or {}).values())
        for r, f in zip(results, funds, strict=True)
    ]
    for view in views:
        parent = (parents or {}).get(view.etf)
        current = parent is not None and _current(parent, as_of)
        floor = None
        if not current:
            priced = [
                c
                for s, c in caps.items()
                if c is not None and c >= 0 and held(view, s, titles.get(s, ""))
            ]
            if len(priced) >= MIN_PRICED:
                floor = float(np.percentile(priced, SIZE_PERCENTILE))
        for i, r in enumerate(out):
            title, cap = titles.get(r.symbol, ""), caps.get(r.symbol)
            if (held_exactly if r.symbol in foreign else held)(view, r.symbol, title):
                funds[i][view.etf] = HOLDS
                continue
            why = None
            if parent is not None and held(parent, r.symbol, title):
                funds[i][view.etf] = LEAVES_OUT
                why = f"although in the {PARENT_NAMES[view.etf]}"
            elif current or elsewhere[i]:
                funds[i][view.etf] = SILENT
            else:
                if floor is not None and cap and cap >= floor:
                    why = f"although within its size range (market cap >= {floor / 1e9:.1f}B)"
                if view.etf not in PARENT_NAMES:  # else a guess: its parent index can be known
                    funds[i][view.etf] = SILENT if why is None else LEAVES_OUT
            if why is not None and r.verdict == "halal":
                reason = (
                    f"excluded by {view.etf}'s Shariah index (holdings filed {view.filed}) {why}"
                )
                out[i] = replace(r, verdict="not_halal", reasons=[*r.reasons, reason])
    return [replace(r, funds=f) for r, f in zip(out, funds, strict=True)]


def _current(parent: IndexView, as_of: date | None) -> bool:
    """Whether a parent index's list still says who is not in it."""
    return as_of is not None and as_of - (parent.period_end or parent.filed) <= PARENT_AGE


def require_board(
    results: Sequence[ScreenResult],
    sics: Mapping[str, int | None],
    titles: Mapping[str, str],
    views: Sequence[IndexView],
    *,
    ciks: Mapping[str, int | None] | None = None,
    foreign: Collection[str] = (),
    as_of: date | None = None,
) -> list[ScreenResult]:
    """A pass in a mixed-activity sector stands only if a Shariah index holds it.

    In those sectors (aaoifi.MIXED_ACTIVITY_SIC) impermissible revenue, such
    as a restaurant's alcohol, is not in SEC data, so the ratios cannot rule
    it out. An index Shariah board reviewed the company's revenue; without
    its inclusion (by any fund of ``views``, or one ``apply_veto`` noted, at any
    size) the verdict is doubtful. With no index holdings on file for the date,
    every such pass is doubtful. A company named in ``exclusions.NEEDS_A_BOARD``
    (``ciks``) is treated the same whatever its code, and so is one whose business
    nobody has read (``businesses_read``), from the day the others were (``as_of``). One
    that has been read is not doubted for its code. ``foreign`` as for ``apply_veto``.

    What the activity is stays on every result (``ScreenResult.activity``), whatever
    failed it: it is often why a fund left the company out.
    """

    out = []
    for r in results:
        cik = (ciks or {}).get(r.symbol)
        read = as_of is not None and businesses_read.cleared(cik, as_of)
        activity = None if read else mixed_activity(sics.get(r.symbol), cik)
        r = replace(r, activity=activity)
        title = titles.get(r.symbol, "")
        holds = held_exactly if r.symbol in foreign else held
        board = HOLDS in r.funds.values() or any(holds(v, r.symbol, title) for v in views)
        if r.verdict == "halal" and not board:
            if activity is None and as_of is not None and not businesses_read.known(cik, as_of):
                activity = UNREAD
            if activity is not None:
                reason = (
                    f"{UNVERIFIED}{activity}; impermissible revenue is not "
                    "in SEC data and no Shariah index (SPUS, HLAL) holds the company"
                )
                r = replace(r, verdict="doubtful", reasons=[*r.reasons, reason])
        out.append(r)
    return out


class Exclusion(NamedTuple):
    """The last time a fund that could hold a company left it out."""

    etf: str
    as_of: date


def recall(
    results: Sequence[ScreenResult], exclusions: Mapping[str, Exclusion]
) -> list[ScreenResult]:
    """A pass no fund can speak of any more, and one left out when it could, is doubtful.

    HLAL holds the large companies its board passes. One it left out does not
    become acceptable by shrinking below its range: Pinterest sells advertising
    at any size. ``exclusions``: symbol -> the last of them, for the companies no
    fund has held since (``boards.last_exclusions``). A fund holding the company
    again clears it.
    """
    out = []
    for r in results:
        known = HOLDS in r.funds.values() or LEAVES_OUT in r.funds.values()
        if r.verdict == "halal" and not known and (no := exclusions.get(r.symbol)) is not None:
            reason = f"{RECALLED}{no.etf}'s Shariah index left it out on {no.as_of}, {_SINCE}"
            r = replace(r, verdict="doubtful", reasons=[*r.reasons, reason])
        out.append(r)
    return out
