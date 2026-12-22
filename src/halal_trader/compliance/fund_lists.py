"""What the funds hold today, from the lists their houses publish every day.

The halal funds' SEC filings (etf_holdings.py) come out about two months after
the day they describe, and only every third one is public: between two of them
the index veto read holdings up to five months old. Their houses publish the
same list daily, and State Street does for its S&P 500 fund:

* SPUS and SPWO: SP Funds, a CSV file each;
* HLAL and UMMA: Wahed, a sheet each, published as CSV;
* SPYM: State Street, a spreadsheet: the companies SPUS can choose from.

None of them is a filing. A file can be cut short, stay behind for weeks or
move, and a list with half its companies missing would read as a hundred
exclusions. So a list counts only when it looks whole (``check``): recent, no
older than the last one, long enough, weights that add up, and most of the
companies the last one held. One that does not is left, and the last one that
did stands (compliance/boards.py).

``store_lists`` keeps every list taken. Those of SPUS and HLAL go beside their
filings in ``etf_holdings``, dated by their own day (``filed`` = ``period_end``,
which no filing has: ``index_veto.views_at`` reads the newest day). Every fund
in that table is read as a Shariah board's list, so the other three have no
place there: they are files in the data volume (``Kept``), one for each day.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import zipfile
from collections.abc import Collection, Iterable, Mapping
from dataclasses import astuple, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final
from xml.etree import ElementTree as ET

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.etf_holdings import CUSIP, HALAL_ETFS, MAX_AGE, Holding, store
from halal_trader.core import http
from halal_trader.core.files import write_json

logger = logging.getLogger(__name__)

MAX_LAG: Final = timedelta(days=10)  # a list older than this is no longer today's
# Percent a whole list adds up to, its cash included: the five added up to 99.93 to
# 100.06 on 2026-12-21. SPUS's is sorted by weight, and without its last 62 of 214
# companies it still adds up to 96.9.
WEIGHTS: Final = (99.5, 100.5)
# Share of the last list's companies a new one still holds. The least that stayed from one
# quarter's filing to the next since 2024 was 87%, over sixteen weeks (HLAL).
KEPT: Final = 0.80
_MOST_BYTES: Final = 20_000_000  # unpacked; the largest list is under half a megabyte
# SP Funds refuses a client that does not name itself and asks for ten seconds
# between requests; the name says what this is and nothing about whose.
_HEADERS: Final = {"User-Agent": "holdings-reader/1.0"}
_SPACING_S: Final = 10.0
_TICKER: Final = re.compile(r"[A-Z]{1,5}(?:[./][A-Z]{1,2})?")  # US style: "ASML NA" is not one


class BadList(RuntimeError):
    """A daily list that does not look like the fund's whole holdings of a recent day."""


@dataclass(frozen=True, slots=True)
class Source:
    url: str
    fewest: int  # a whole list has at least this many (SPUS 198 to 239 since 2023, HLAL 197 to 220)


SOURCES: Final[dict[str, Source]] = {
    "SPUS": Source(
        "https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv", 185
    ),
    "HLAL": Source(
        "https://docs.google.com/spreadsheets/d/1UC1Bk67bGuYsos_i8y_HQpNoHpVHAvqf71MbgrafJOQ"
        "/export?format=csv&gid=0",
        180,
    ),
    "SPWO": Source(
        "https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPWO.csv", 300
    ),
    "UMMA": Source(
        "https://docs.google.com/spreadsheets/d/1kACYezLTfiN5dWMrM02GL2uQWsYTj2nqVTejp6hJp2k"
        "/export?format=csv",
        75,
    ),
    "SPYM": Source(
        "https://www.ssga.com/library-content/products/fund-data/etfs/us/"
        "holdings-daily-us-en-spym.xlsx",
        498,
    ),
}


@dataclass(frozen=True, slots=True)
class DailyList:
    fund: str
    day: date
    holdings: list[Holding]  # companies only: no cash, no rights, nothing worth zero
    weights: float  # percent, everything the fund holds


# ── reading a file ────────────────────────────────────────────────────


def _number(value: str | None) -> float:
    try:
        return float((value or "").replace(",", "").strip().rstrip("%") or 0.0)
    except ValueError:
        return 0.0


def _cusip(value: str) -> str:
    """The CUSIP, its leading zeros put back (Wahed's sheet drops them), or "N/A"
    when what is left is not one ("2.82E+06")."""
    value = value.strip().upper()
    if value.isdigit() and 6 <= len(value) < 9:
        value = value.zfill(9)
    return value if re.match(CUSIP, value) else "N/A"


def _name(value: str) -> str:
    """A company's name without control characters: Postgres refuses a NUL."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", value).strip()


def _ticker(value: str) -> str | None:
    value = value.strip().upper()
    return value.replace("/", ".") if _TICKER.fullmatch(value) else None


def parse_csv(fund: str, body: str) -> DailyList:
    """A list as SP Funds and Wahed write it. The sheets keep lines of earlier days
    below the newest day's: only the newest day's are the list."""
    rows = [
        r
        for r in csv.DictReader(io.StringIO(body.lstrip("﻿")))
        if r.get("Date") and r.get("SecurityName")
    ]
    try:
        dated = [(datetime.strptime(r["Date"].strip(), "%m/%d/%Y").date(), r) for r in rows]
    except ValueError as exc:
        raise BadList(f"a date it does not write that way: {exc}") from None
    if not dated:
        raise BadList("no lines in it")
    day = max(d for d, _ in dated)
    holdings = []
    weights = 0.0
    for d, r in dated:
        if d != day:
            continue
        if (of := (r.get("Account") or "").strip()) != fund:
            raise BadList(f"lines of {of or 'no fund'}")  # one house writes its funds alike
        weight = _number(r.get("Weightings"))
        weights += weight
        ticker, cusip = (r.get("StockTicker") or "").strip(), (r.get("CUSIP") or "").strip()
        cash = r.get("MoneyMarketFlag") == "Y" or cusip.startswith("CASH") or "Cash" in ticker
        if cash:
            continue
        name = _name(r["SecurityName"])
        if _number(r.get("MarketValue")) <= 0:
            if weight > 0:
                raise BadList(f"{name} has a weight and no value")
            continue  # rights and written-off shares stay on the list at nothing
        holdings.append(Holding(_ticker(ticker), name, _cusip(cusip), weight))
    return DailyList(fund, day, holdings, weights)


_SHEET: Final = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _cells(content: bytes) -> list[dict[str, str]]:
    """The first sheet's rows as column letter -> text."""
    with zipfile.ZipFile(io.BytesIO(content)) as book:
        if sum(i.file_size for i in book.infolist()) > _MOST_BYTES:
            raise BadList("a spreadsheet far larger than a list of holdings")
        shared = [
            "".join(t.text or "" for t in si.iter(f"{_SHEET}t"))
            for si in ET.fromstring(book.read("xl/sharedStrings.xml")).iter(f"{_SHEET}si")
        ]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    out = []
    for row in sheet.iter(f"{_SHEET}row"):
        cells = {}
        for c in row.iter(f"{_SHEET}c"):
            value = c.findtext(f"{_SHEET}v")
            if value is not None:
                column = (c.get("r") or "").rstrip("0123456789")
                cells[column] = shared[int(value)] if c.get("t") == "s" else value
        out.append(cells)
    return out


def parse_spdr(fund: str, content: bytes) -> DailyList:
    """A list as State Street writes it: a spreadsheet with three lines about the
    fund, the column names, the holdings, and its small print."""
    try:
        rows = _cells(content)
    except (zipfile.BadZipFile, ET.ParseError, KeyError, IndexError, ValueError) as exc:
        raise BadList(f"not the spreadsheet it was: {exc!r}") from None
    about = {r["A"]: r.get("B", "") for r in rows if "A" in r}
    said = about.get("Holdings:", "")
    if (of := about.get("Ticker Symbol:", "")) != fund:
        raise BadList(f"lines of {of or 'no fund'}")
    try:
        day = datetime.strptime(said, "As of %d-%b-%Y").date()
    except ValueError:
        raise BadList(f"no date in it: {said!r}") from None
    head = next((i for i, r in enumerate(rows) if r.get("A") == "Name"), None)
    names = {v: k for k, v in rows[head].items()} if head is not None else {}
    if head is None or not {"Name", "Ticker", "Identifier", "Weight"} <= set(names):
        raise BadList("its columns have changed")
    holdings = []
    weights = 0.0
    for r in rows[head + 1 :]:
        given = {names["Ticker"], names["Weight"]} & r.keys()
        if not given:
            continue  # the small print, or an empty line
        if len(given) < 2:
            raise BadList(f"{r.get(names['Name'])} has no ticker or no weight")
        weight = _number(r[names["Weight"]])
        weights += weight
        # Futures, cash and rights carry no share's ticker.
        if (ticker := _ticker(r[names["Ticker"]])) is not None and weight > 0:
            cusip = _cusip(r.get(names["Identifier"], ""))
            holdings.append(Holding(ticker, _name(r.get(names["Name"], "")), cusip, weight))
    return DailyList(fund, day, holdings, weights)


# ── is it the whole list? ─────────────────────────────────────────────


def _companies(holdings: Iterable[Holding]) -> set[str]:
    """What two lists of one fund are compared by: tickers, and the names of those without."""
    return {h.ticker or h.name for h in holdings}


def check(
    got: DailyList, *, today: date, last: Collection[str] = (), newest: date | None = None
) -> None:
    """Raise ``BadList`` unless ``got`` looks like the fund's holdings of a recent day.

    ``last``: the companies (``_companies``) of the list it would replace, and
    ``newest`` its day: a house can put an older file back.
    """
    if got.day > today + timedelta(days=4):
        raise BadList(f"dated {got.day}, which is still to come")
    if got.day < today - MAX_LAG:
        raise BadList(f"no list since {got.day}")
    if newest is not None and got.day < newest:
        raise BadList(f"dated {got.day}, older than the last one")
    if len(got.holdings) < (fewest := SOURCES[got.fund].fewest):
        raise BadList(f"{len(got.holdings)} companies on {got.day}, under {fewest}")
    low, high = WEIGHTS
    if not low <= got.weights <= high:
        raise BadList(f"weights of {got.weights:.1f}% on {got.day}")
    if last:
        kept = len(_companies(got.holdings) & set(last)) / len(set(last))
        if kept < KEPT:
            raise BadList(f"only {kept:.0%} of the last list's companies are on {got.day}'s")


# ── fetching and storing ──────────────────────────────────────────────


class FundHouses:
    """The houses' daily files, over one HTTP client."""

    def __init__(
        self, *, client: httpx.AsyncClient | None = None, spacing_s: float = _SPACING_S
    ) -> None:
        self._client = client or httpx.AsyncClient(timeout=60.0, follow_redirects=True)
        self._owns_client = client is None
        self._paced = {"www.sp-funds.com": http.Pacer(spacing_s)}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def fetch(self, fund: str) -> DailyList:
        """The fund's newest list as its house publishes it, unchecked; BadList when
        nothing readable came."""
        url = SOURCES[fund].url
        try:
            response = await http.request(
                self._client,
                "GET",
                url,
                label=f"{fund}'s daily list",
                retries=2,
                backoff_s=2.0,
                pacer=self._paced.get(httpx.URL(url).host),
                headers=_HEADERS,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BadList(f"not served: {type(exc).__name__}") from None
        if url.endswith(".xlsx"):
            return parse_spdr(fund, response.content)
        return parse_csv(fund, response.text)


class Kept:
    """The lists with no place in ``etf_holdings`` (SPYM, SPWO, UMMA), as files: one for
    each day a list was taken, ``data_dir/fund_lists/SPYM-2026-12-21.json``."""

    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir / "fund_lists"

    def put(self, got: DailyList) -> None:
        write_json(
            self.root / f"{got.fund}-{got.day}.json",
            {"weights": got.weights, "holdings": [astuple(h) for h in got.holdings]},
        )

    def newest(self, fund: str, on_or_before: date) -> DailyList | None:
        """The fund's last list by then; one that cannot be read is passed over."""
        for path in sorted(self.root.glob(f"{fund}-*.json"), reverse=True):
            try:
                day = date.fromisoformat(path.stem.removeprefix(f"{fund}-"))
                if day <= on_or_before:
                    kept = json.loads(path.read_text())
                    holdings = [Holding(*h) for h in kept["holdings"]]
                    return DailyList(fund, day, holdings, float(kept["weights"]))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                logger.error("halal screen: %s cannot be read: %r", path.name, exc)
        return None


_ON_FILE: Final = frozenset(f.symbol for f in HALAL_ETFS)  # the funds etf_holdings holds


async def _last(
    engine: AsyncEngine, kept: Kept | None, fund: str, today: date
) -> tuple[date | None, set[str]]:
    """The day of ``fund``'s last list that still counts, daily or filed, and its companies."""
    if fund not in _ON_FILE:
        last = kept.newest(fund, today) if kept is not None else None
        day, companies = (last.day, _companies(last.holdings)) if last else (None, set())
    else:
        async with engine.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT period_end, coalesce(ticker, name) AS company FROM etf_holdings "
                        "WHERE etf = :e AND period_end = "
                        "(SELECT max(period_end) FROM etf_holdings WHERE etf = :e)"
                    ),
                    {"e": fund},
                )
            ).all()
        day, companies = (rows[0].period_end if rows else None), {r.company for r in rows}
    if day is None or day < today - MAX_AGE:
        return None, set()
    return day, companies


async def read_lists(
    houses: FundHouses, engine: AsyncEngine, today: date, kept: Kept | None = None
) -> tuple[dict[str, DailyList], list[str]]:
    """Fund -> its list of today, for each that looks whole; in words, each that does not.

    Nothing is stored (``store_lists``). A list dated by the session about to open
    is today's. ``kept``: where the last lists of the funds not in ``etf_holdings`` are.
    """
    lists: dict[str, DailyList] = {}
    problems = []
    for fund in SOURCES:
        newest, last = await _last(engine, kept, fund, today)
        try:
            got = await houses.fetch(fund)
            check(got, today=today, last=last, newest=newest)
        except Exception as exc:  # noqa: BLE001 -- a house's file may hold anything
            why = str(exc) if isinstance(exc, BadList) else repr(exc)
            stands = f"its list of {newest}" if newest else "its last SEC filing"
            problems.append(f"{fund}'s daily list was not taken ({why}): {stands} stands in")
            logger.warning("halal screen: %s", problems[-1])
            continue
        lists[fund] = replace(got, day=min(got.day, today))
    return lists, problems


async def store_lists(engine: AsyncEngine, lists: Mapping[str, DailyList], kept: Kept) -> int:
    """Keep each list that is newer than the last one of its fund; returns how many."""
    stored = 0
    for fund, got in lists.items():
        newest, _ = await _last(engine, kept, fund, got.day)
        if newest is not None and got.day <= newest:
            continue
        if fund in _ON_FILE:
            await store(engine, fund, got.day, got.day, got.holdings)
        else:
            kept.put(got)
        logger.info("%s: %d companies on its list of %s", fund, len(got.holdings), got.day)
        stored += 1
    return stored
