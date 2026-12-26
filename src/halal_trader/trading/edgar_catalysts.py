"""SEC EDGAR 8-K material-event catalyst source.

Public companies file an 8-K within 4 business days of any material event:
results, acquisitions, executive departures, profit warnings, and so on. The
filings reach EDGAR within minutes and are free.

This source reads each watched name's 8-Ks accepted since the last close and
emits one :class:`Catalyst` per filing.

* **The time is EDGAR's acceptance time**, from the filing's own header
  (``compliance/sec.py``: the submissions list is hours late for a third of
  them). Most companies report after the close; until 2026-12 the filing date,
  read as midnight UTC with a 24-hour limit, dropped every such filing before the
  next morning. When the header can't be read the list's time stands, and says so.
* **CIKs come from the halal screen** (``ciks``), which holds one for every name it
  passes; EDGAR's own ticker map is asked only for what is missing there.
* **Asked again at each look**: the submissions are kept ten minutes, a filing's
  acceptance time for good, the ticker map for a day. ``SecClient`` paces the
  requests under EDGAR's limit.
* **A look waits little for it**, since the prices beside it grow old meanwhile:
  each question is asked once, whatever Retry-After says, and the whole fetch ends
  after ``_FETCH_S`` with what it has. www.sec.gov (the headers, the ticker map)
  refuses more often than data.sec.gov (the filings): once it fails, it is left
  alone for ``_WWW_REST_S`` and the list's times stand.
* **A name EDGAR did not answer for is in ``unread``**, never shown as "no filing".
* An empty ``user_agent`` (SEC wants a contact) turns the source off.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, ClassVar

import httpx

from halal_trader.compliance.sec import SecClient, SecUnavailable, filed_at
from halal_trader.market_hours import MARKET_TZ, last_close, now_eastern
from halal_trader.trading.catalysts import Catalyst

logger = logging.getLogger(__name__)


_FILINGS_TTL_S = 10 * 60
_TICKER_MAP_TTL_S = 24 * 60 * 60
_FETCH_S = 20.0  # the whole fetch; twenty names take about 3 s when EDGAR is well
_FILINGS_S = 5.0  # one company's filings
_WWW_S = 5.0  # everything asked of www.sec.gov in one fetch
_WWW_REST_S = 40 * 60  # over two looks

# A small lookup that turns 8-K item numbers into a short label so the
# prompt can flag the most-actionable event types directly. The full
# 8-K item list runs longer but these are the high-impact ones we care
# about for a day-trading horizon.
ITEM_LABELS: dict[str, str] = {
    "1.01": "material agreement entered",
    "1.02": "material agreement terminated",
    "2.01": "completion of acquisition",
    "2.02": "results of operations (earnings)",
    "2.03": "material direct financial obligation",
    "2.04": "triggering events on debt",
    "2.05": "material costs (restructuring)",
    "2.06": "material impairments",
    "3.01": "delisting / failure to comply",
    "3.02": "unregistered equity sale",
    "4.01": "auditor changed",
    "4.02": "previous financials non-reliance",
    "5.02": "executive departure / appointment",
    "5.03": "amendments to charter / bylaws",
    "5.07": "shareholder vote results",
    "7.01": "regulation FD disclosure",
    "8.01": "other events",
}


@dataclass
class EDGAREightKSource:
    """A :class:`CatalystSource` over the SEC EDGAR 8-K feed."""

    label: ClassVar[str] = "SEC filings"

    user_agent: str
    ciks: Callable[[list[str]], Awaitable[dict[str, int]]] | None = None
    unread: list[str] = field(default_factory=list)
    _client: httpx.AsyncClient | None = None
    _sec: SecClient | None = None
    _ciks: dict[str, int] = field(default_factory=dict)  # symbol -> CIK
    _map_at: float | None = None  # when EDGAR's ticker map was read
    _filings: dict[int, tuple[float, dict[str, Any]]] = field(default_factory=dict)
    _accepted: dict[str, datetime] = field(default_factory=dict)  # accession -> when
    _www_left: float = 0.0  # seconds this fetch may still wait for www.sec.gov
    _www_rests_until: float = 0.0

    async def fetch(self, symbols: Sequence[str]) -> list[Catalyst]:
        self.unread = []
        if not symbols or not self.user_agent:
            return []
        self._www_left = _WWW_S
        wanted = list(dict.fromkeys(s.upper() for s in symbols))
        since = last_close(now_eastern())
        read: dict[str, list[Catalyst]] = {}
        try:
            async with asyncio.timeout(_FETCH_S):
                await self._ensure_ciks(wanted)
                for symbol in wanted:
                    try:
                        if (cik := self._ciks.get(symbol)) is None:
                            raise LookupError("no company number for this ticker")
                        read[symbol] = await self._filed_since(symbol, cik, since)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("EDGAR 8-K fetch failed for %s: %r", symbol, exc)
        except TimeoutError:
            logger.warning("EDGAR is slow: %d of %d names read", len(read), len(wanted))
        if missed := [s for s in wanted if s not in read]:
            self.unread = [f"{self.label} of {', '.join(missed)}" if read else self.label]
        return [c for filings in read.values() for c in filings]

    async def _ensure_ciks(self, symbols: list[str]) -> None:
        """Learn the company numbers it can; a name left without one is not read."""
        if self.ciks is not None and not all(s in self._ciks for s in symbols):
            try:
                self._ciks.update(await self.ciks(symbols))
            except Exception as exc:  # noqa: BLE001 -- EDGAR's own map may still answer
                logger.warning("Company numbers of the halal screen not read: %r", exc)
        if all(s in self._ciks for s in symbols):
            return
        if self._map_at is not None and time.monotonic() - self._map_at < _TICKER_MAP_TTL_S:
            return
        companies = await self._ask_www(lambda sec: sec.companies())
        if companies is not None:
            self._ciks = {ticker: c.cik for ticker, c in companies.items()} | self._ciks
            self._map_at = time.monotonic()

    async def _ask_www[T](self, ask: Callable[[SecClient], Awaitable[T]]) -> T | None:
        """An answer of www.sec.gov, or None: it failed, or did lately, or this
        fetch has waited long enough for it."""
        started = time.monotonic()
        if started < self._www_rests_until or self._www_left <= 0:
            return None
        try:
            async with asyncio.timeout(self._www_left):
                return await ask(self._get_sec())
        except (SecUnavailable, httpx.HTTPError, TimeoutError, ValueError) as exc:
            logger.warning("www.sec.gov left alone for %d min: %r", _WWW_REST_S // 60, exc)
            self._www_rests_until = time.monotonic() + _WWW_REST_S
            return None
        finally:
            self._www_left -= time.monotonic() - started

    async def _filed_since(self, symbol: str, cik: int, since: datetime) -> list[Catalyst]:
        cached = self._filings.get(cik)
        if cached and time.monotonic() - cached[0] < _FILINGS_TTL_S:
            recent = cached[1]
        else:
            async with asyncio.timeout(_FILINGS_S):
                payload = await self._get_sec().submissions(cik)
            if payload is None:
                raise LookupError("EDGAR has no filings under this company")
            recent = payload["filings"]["recent"]
            self._filings[cik] = (time.monotonic(), recent)

        def cell(name: str, i: int) -> str:
            column = recent.get(name) or []
            return str(column[i]) if i < len(column) else ""

        out = []
        for i, form in enumerate(recent.get("form") or []):
            if form != "8-K":
                continue
            try:
                filed = date.fromisoformat(cell("filingDate", i))
            except ValueError:
                continue
            # One accepted after 17:30 carries the next business day's date, never an
            # earlier one, so the day alone rules out everything older.
            if filed < since.astimezone(MARKET_TZ).date():
                continue
            accession = cell("accessionNumber", i)
            at, sure = await self._accepted_at(cik, accession, filed, cell("acceptanceDateTime", i))
            if at < since:
                continue
            items = [it.strip() for it in cell("items", i).split(",") if it.strip()]
            label = _summarize_items(items)
            document = cell("primaryDocument", i)
            out.append(
                Catalyst(
                    symbol=symbol,
                    kind=f"8-k:{items[0]}" if items else "8-k",
                    title=f"8-K: {label}" if label else "8-K",
                    timestamp=at,
                    source="edgar",
                    url=(
                        f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                        f"{accession.replace('-', '')}/{document}"
                        if accession and document
                        else ""
                    ),
                    extra={"items": items, "accession": accession}
                    | ({} if sure else {"about": "or up to 5 h earlier"}),
                )
            )
        return out

    async def _accepted_at(
        self, cik: int, accession: str, filed: date, listed: str
    ) -> tuple[datetime, bool]:
        """When it was accepted, and whether that is certain (the filing's header).

        Without a header it is the list's time, which for a third of filings is
        late by New York's offset from UTC. One still to come is certainly so.
        """
        if accession in self._accepted:
            return self._accepted[accession], True
        at = None
        if accession:
            at = await self._ask_www(lambda sec: sec.acceptance(cik, accession))
        if at is not None:
            self._accepted[accession] = at
            return at, True
        now = now_eastern()
        at = filed_at(filed, listed or None)
        if listed and at > now and (offset := now.utcoffset()) is not None:
            return at + offset, True
        return min(at, now), False

    def _get_sec(self) -> SecClient:
        if self._sec is None:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=10.0)
            # No retry: a look waits for this, and the next look asks again.
            self._sec = SecClient(self.user_agent, client=self._client, retries=0)
        return self._sec

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = self._sec = None


# ── Helpers ───────────────────────────────────────────────────────


def _summarize_items(items: list[str]) -> str:
    """Turn a list of 8-K item numbers into a short human label."""
    if not items:
        return ""
    parts: list[str] = []
    # EDGAR sometimes prefixes items as "Item 2.02"; strip that. 9.01 only says that
    # something is attached.
    numbers = [it.replace("Item", "").strip() for it in items]
    for number in [n for n in numbers if n != "9.01"][:3]:  # keep prompt-cheap
        label = ITEM_LABELS.get(number, f"item {number}")
        parts.append(label)
    return "; ".join(parts)
