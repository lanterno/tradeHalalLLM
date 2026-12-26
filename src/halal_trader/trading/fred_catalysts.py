"""The economy's dates: scheduled data releases and the Fed's decisions.

* **CPI** (FRED release 10), **the jobs report** (50) and **GDP** (53) come from
  the St. Louis Fed's release calendar, which gives a day and no hour; all three
  are published at 08:30 New York time.
* **The FOMC's decisions** are a fixed list (:data:`FOMC_DECISIONS`), extended
  each year like the market holidays. FRED has no calendar of the meetings: its
  release 326, used until 2026-12, is the Summary of Economic Projections, which
  comes with only four of the eight.

The dates become :class:`Catalyst` rows, one per symbol asked for (the shadow
engine keeps them per name); the prompt's formatter shows each once. A date stays
until its own day is over in New York. A release FRED did not answer for is named
in ``unread`` and asked for again at the next fetch. So is one whose next date FRED
does not list: all three come out every month, so ``_NEXT_WITHIN_DAYS`` without one
is a calendar not yet filled in, not a quiet month (in December 2026 January's CPI
and jobs report were missing, and nothing said so).
"""

from __future__ import annotations

import logging
import time as _time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, ClassVar

from halal_trader.core.http import redact
from halal_trader.market_hours import MARKET_TZ, today_eastern
from halal_trader.trading.catalysts import Catalyst

logger = logging.getLogger(__name__)


FRED_RELEASE_IDS: dict[str, int] = {"cpi": 10, "nfp": 50, "gdp": 53}

# The second day of each scheduled meeting, when the statement comes out.
# https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm (read 2026-12-26;
# the 2027 dates are tentative until the meeting before confirms each).
FOMC_DECISIONS: tuple[date, ...] = (
    date(2026, 1, 28),
    date(2026, 3, 18),
    date(2026, 4, 29),
    date(2026, 6, 17),
    date(2026, 7, 29),
    date(2026, 9, 16),
    date(2026, 10, 28),
    date(2026, 12, 9),
    date(2027, 1, 27),
    date(2027, 3, 17),
    date(2027, 4, 28),
    date(2027, 6, 9),
    date(2027, 7, 28),
    date(2027, 9, 15),
    date(2027, 10, 27),
    date(2027, 11, 17),
)

_TITLES = {
    "cpi": "CPI (consumer prices)",
    "nfp": "Jobs report (nonfarm payrolls)",
    "gdp": "GDP",
    "fomc": "Fed (FOMC) rate decision",
}
_RELEASED_AT = {"cpi": time(8, 30), "nfp": time(8, 30), "gdp": time(8, 30), "fomc": time(14)}

_CACHE_TTL_S = 6 * 60 * 60  # 6 hours
_NEXT_WITHIN_DAYS = 45
_HTTP_TIMEOUT_S = 5.0  # a look waits for this, once a release
_API_BASE = "https://api.stlouisfed.org/fred"


class _Unanswered(RuntimeError):
    """FRED did not give a release's dates."""


@dataclass
class FREDReleaseCalendarSource:
    """A :class:`CatalystSource` of scheduled releases, applied to every symbol asked for."""

    label: ClassVar[str] = "the calendar of economic releases"

    api_key: str
    look_ahead_days: int = 30
    enabled_releases: tuple[str, ...] = ("cpi", "nfp", "fomc", "gdp")
    unread: list[str] = field(default_factory=list)
    _client: Any | None = None
    _cache: dict[str, tuple[float, date, list[date]]] = field(default_factory=dict)

    async def fetch(self, symbols: Sequence[str]) -> list[Catalyst]:
        self.unread = []
        if not symbols or not self.api_key:
            return []
        today = today_eastern()
        last = today + timedelta(days=self.look_ahead_days)
        dated: list[tuple[str, date]] = []
        for release in self.enabled_releases:
            if release == "fomc":
                days = list(FOMC_DECISIONS)
                if last > FOMC_DECISIONS[-1]:
                    self.unread.append("the Fed's meetings after " + str(FOMC_DECISIONS[-1]))
            elif release in FRED_RELEASE_IDS:
                try:
                    days = await self._release_dates(release, today)
                except Exception as exc:  # noqa: BLE001
                    # FRED takes its key in the query string, so the error's URL carries it.
                    logger.warning(
                        "FRED fetch failed for %s: %s", release, redact(repr(exc), self.api_key)
                    )
                    self.unread.append(f"the dates of the {_TITLES[release]}")
                    continue
                if not any(d >= today for d in days):
                    self.unread.append(f"the next date of the {_TITLES[release]}")
            else:
                continue
            dated += [(release, d) for d in days if today <= d <= last]
        return [
            Catalyst(
                symbol=symbol.upper(),
                kind=release,
                title=_TITLES[release],
                timestamp=datetime.combine(d, _RELEASED_AT[release], MARKET_TZ),
                source="fomc" if release == "fomc" else "fred",
                extra={"release": release},
            )
            for symbol in symbols
            for release, d in dated
        ]

    async def _release_dates(self, release: str, today: date) -> list[date]:
        cached = self._cache.get(release)
        if cached and cached[1] == today and _time.monotonic() - cached[0] < _CACHE_TTL_S:
            return cached[2]
        client = await self._get_client()
        response = await client.get(
            f"{_API_BASE}/release/dates",
            params={
                "release_id": FRED_RELEASE_IDS[release],
                "api_key": self.api_key,
                "file_type": "json",
                "include_release_dates_with_no_data": "true",
                # FRED returns historical dates; we only want upcoming.
                "realtime_start": today.isoformat(),
                "realtime_end": (
                    today + timedelta(days=max(self.look_ahead_days, _NEXT_WITHIN_DAYS))
                ).isoformat(),
                "sort_order": "asc",
                "limit": 50,
            },
        )
        if response.status_code != 200:
            raise _Unanswered(f"HTTP {response.status_code}: {response.text[:200]}")
        days = []
        for row in response.json().get("release_dates") or []:
            try:
                days.append(date.fromisoformat(row["date"]))
            except KeyError, TypeError, ValueError:
                continue
        self._cache[release] = (_time.monotonic(), today, days)
        return days

    async def _get_client(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=_HTTP_TIMEOUT_S)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._client = None
