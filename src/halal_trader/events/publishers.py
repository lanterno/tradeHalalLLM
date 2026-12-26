"""Alpaca's news feed changed hands in autumn 2026, and what that means for a reader.

Until 16 November 2026 every article was Benzinga's: written for traders, tagged by
hand, out within a minute or two of the news. From 20 October fiscal.ai's stood beside
them, and since 17 November they are the only ones. They differ in two ways that a
reader has to be told:

* **They are late.** They arrive in batches on the hour and the half hour, stamped with
  the batch's time. Against the SEC's own clock their first headline on a company's
  results came about an hour and a half after the filing; Benzinga's came a minute
  before. An article can also be about something weeks old.
* **They are filed by bare ticker.** News of a foreign company sits under the US company
  that shares its letters: Roche under ROP (Roper), Tesco under TSCO (Tractor Supply).
  :class:`Names` tells whether an article names the company it is filed under.

Anything measured on Benzinga's articles says nothing about these.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.events.aliases import BUILDER_VERSION, AliasMatcher, name_aliases

BENZINGA: Final = "benzinga"
FISCAL: Final = "fiscal.ai"
FISCAL_FROM: Final = date(2026, 10, 20)
BENZINGA_TO: Final = date(2026, 11, 13)  # its last full day

# What the new feed calls companies that the stored names (events/aliases.py) lack.
# They are not added there: the news engine's pre-registration pins that table.
ALSO: Final[dict[str, tuple[str, ...]]] = {
    "ATR": ("Aptar",),
    "EXLS": ("EXL",),
    "HII": ("HII",),
    "JLL": ("JLL",),
    "JNJ": ("JNJ",),
    "MRK": ("MSD",),
    "ON": ("onsemi",),
    "UPS": ("UPS",),
}


@dataclass(frozen=True, slots=True)
class Names:
    """Does an article name the company whose ticker it is filed under?

    By name, never by ticker: the shared ticker is the very thing in doubt. A yes can still
    be wrong (Merck KGaA is a Merck too); a no is sometimes the right company under a
    product's name.
    """

    _aliases: Mapping[str, set[str]]
    _listed: Mapping[str, str]  # each symbol's name on the exchange
    # Made when first asked for: thousands are known and a few hundred ever needed.
    _made: dict[str, AliasMatcher] = field(default_factory=dict, repr=False)

    def _matcher(self, symbol: str) -> AliasMatcher:
        if symbol not in self._made:
            found = self._aliases.get(symbol) or set(name_aliases(self._listed.get(symbol, "")))
            plain = {_plain(a) for a in found | set(ALSO.get(symbol, ()))}
            # "Cooper Companies" is also written "CooperCompanies".
            joined = {re.sub(r"\s", "", a) for a in plain if len(a) > 8}
            self._made[symbol] = AliasMatcher(symbol, tuple(plain | joined))
        return self._made[symbol]

    def called(self, symbol: str) -> str:
        """The company's name as listed, or its ticker."""
        name = self._listed.get(symbol, "")
        return (
            re.sub(r"\s+(?:Class [A-C]\b.*|Common [Ss]tock.*|Ordinary Shares?.*)$", "", name)
            or symbol
        )

    def about(self, symbol: str, *texts: str | None) -> bool:
        matcher = self._matcher(symbol)
        if matcher.empty:
            return True  # nothing to check it by
        return any(matcher.matches(_plain(t)) for t in texts if t)

    def trusted(self, symbol: str, publisher: str | None, *texts: str | None) -> bool:
        """Whether to read it as news of ``symbol``. Only fiscal.ai's are doubted: half of
        Benzinga's right ones name a company by its product alone."""
        return publisher != FISCAL or self.about(symbol, *texts)


def _plain(raw: str) -> str:
    """Without accents, so "Estée Lauder" is "Estee Lauder"."""
    decomposed = unicodedata.normalize("NFKD", raw)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def names_from(aliases: Iterable[tuple[str, str]], listed: Mapping[str, str]) -> Names:
    """``aliases``: (symbol, name) as stored; ``listed``: each symbol's name on the exchange,
    for a company too new to have any."""
    known: dict[str, set[str]] = defaultdict(set)
    for symbol, alias in aliases:
        known[symbol].add(alias)
    return Names(known, dict(listed))


# Results this new are the ones a headline speaks of, whenever the filings were read.
RESULTS_NEW: Final = timedelta(days=5)
# The halal names' results filings since 2023: 92 of 100 came 60 days or more after the one
# before. From there on new ones may be out; sooner, a headline is likely of the old ones.
RESULTS_APART: Final = timedelta(days=60)
_RESULTS: Final = re.compile(
    r"\b(?:results?|earnings|quarter(?:ly)?|EPS|revenues?|profits?|Q[1-4]|fiscal)\b", re.I
)


class Background:
    """What a judge of one headline needs beside it: whose ticker it is filed under, whether it
    names that company, and, where it speaks of results, how old they are, if that is known."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._names: tuple[date, Names] | None = None
        # symbol -> its company's SEC number and tickers, today
        self._filers: dict[str, tuple[int | None, list[str]]] = {}

    async def of(self, symbol: str, publisher: str, headline: str, summary: str) -> str:
        today = datetime.now(UTC).date()
        if self._names is None or self._names[0] != today:
            self._names = (today, await load_names(self._engine))
            self._filers.clear()
        names = self._names[1]
        called = names.called(symbol)
        lines = [f"Company: {called}"]
        if not names.trusted(symbol, publisher, headline, summary):
            lines.append(
                f"The article does not name {called}: it may be about a foreign company with the "
                "same ticker."
            )
        if _RESULTS.search(headline):
            lines.append(await self._results(symbol))
        return "\n".join(lines)

    async def _results(self, symbol: str) -> str:
        """When the company filed the results a headline speaks of, or that this is not known.

        The filings are read three times a day and the feed can be quicker, so on the day of
        the results the store's newest are often last quarter's. Their date alone would make
        this morning's results look three months old."""
        from halal_trader.events.daily import read_times

        async with self._engine.connect() as conn:
            if symbol not in self._filers:
                rows = (
                    await conn.execute(
                        text(
                            "SELECT DISTINCT symbol, cik FROM halal_screen_current WHERE cik IN ("
                            "SELECT cik FROM halal_screen_current WHERE symbol = :s "
                            "AND cik IS NOT NULL ORDER BY as_of DESC LIMIT 1)"
                        ),
                        {"s": symbol},
                    )
                ).all()
                cik = int(rows[0].cik) if rows else None
                self._filers[symbol] = (cik, sorted({symbol, *(r.symbol for r in rows)}))
            cik, tickers = self._filers[symbol]
            filed: datetime | None = (
                await conn.execute(
                    text(
                        "SELECT max(published_at) FROM events WHERE kind = '8-k' "
                        "AND payload->'items' ? '2.02' AND symbol = ANY(:s)"
                    ),
                    {"s": tickers},
                )
            ).scalar()
        now = datetime.now(UTC)
        if filed is not None and now - filed <= RESULTS_NEW:
            return f"It filed results with the SEC {_ago(now - filed)} ago."
        read = (await read_times(self._engine)).get(cik) if cik is not None else None
        if read is not None and filed is not None:
            read = max(read, filed)
        if read is None:
            return "When it last filed results with the SEC is not known."
        newest = f"the newest results were {_ago(read - filed)} old" if filed else "none were found"
        said = f"Its SEC filings were last read {_ago(now - read)} ago, when {newest}."
        if filed is not None and now - filed < RESULTS_APART:
            return f"{said} New ones so soon are rare: news of its results is probably of those."
        return f"{said} New ones may be out since: whether it has filed any is not known."


def _ago(age: timedelta) -> str:
    hours = age.total_seconds() / 3600
    if hours < 2:
        return f"{hours * 60:.0f} minutes"
    return f"{hours:.0f} hours" if hours < 48 else f"{hours / 24:.0f} days"


async def load_names(engine: AsyncEngine) -> Names:
    async with engine.connect() as conn:
        aliases = [
            (r.symbol, r.alias)
            for r in await conn.execute(
                text(
                    "SELECT symbol, alias FROM story_aliases "
                    "WHERE source <> 'ticker' AND builder_version = :v"
                ),
                {"v": BUILDER_VERSION},
            )
        ]
        listed = {
            r.symbol: r.name
            for r in await conn.execute(
                text("SELECT symbol, name FROM market_assets WHERE name IS NOT NULL")
            )
        }
    return names_from(aliases, listed)
