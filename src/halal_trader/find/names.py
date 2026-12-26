"""Every name on the newest screen and where it stands: what the phone's search reads.

The table (table.py) lists the halal stocks, because a lens picks among them. A
person who asks about one stock has usually heard its name somewhere, and most
names do not pass: the answer is worth as much then, with the reason. So this
lists all of them, funds too, in the words of ``compliance/plain.py``, small
enough that the phone keeps the list and searches it as he types.

``also``: other names a person may type for the company, brands, former names and
former tickers. ``market_cap``: the screen's, an average over three years and to
three figures: it puts the larger company first and says nothing else; null where
we cannot tell it (a foreign company whose report nobody has opened). ``page``:
false for the two halal funds we measure against, which are on the list because he
asks about them, but not on the screen: they have no page.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.foreign import grade_shown
from halal_trader.compliance.plain import read
from halal_trader.compliance.sectors import company_sector
from halal_trader.compliance.securities import COMPANY, kind_of
from halal_trader.events.aliases import ALIAS_OVERRIDES, FORMER_NAME_OVERRIDES
from halal_trader.events.renames import ticker_history
from halal_trader.find.table import NoTable
from halal_trader.halal import strict
from halal_trader.portfolio.home import clean_name

# What a person says and no list of ours has (the headlines' own names are in events/aliases.py).
SPOKEN: Final[dict[str, tuple[str, ...]]] = {
    "KO": ("Coke",),
    "MCD": ("McDo",),
    "P": ("Pure Storage",),
    "RTX": ("Raytheon", "Pratt & Whitney"),
    "TSM": ("TSMC",),
    "XYZ": ("Square", "Cash App", "Afterpay"),
}


# The funds the screen itself reads (compliance/boards.py).
MEASURES: Final[dict[str, str]] = {
    "SPUS": "SP Funds S&P 500 Sharia ETF",
    "HLAL": "Wahed FTSE USA Shariah ETF",
}


_TRUST: Final = re.compile(
    r"^.*?\b(?:(?:ETF|Series|Funds?) Trust|Trust [IVX]+)(?: [IVX]+)? (?=\S+ \S)"
)


def fund_name(name: str) -> str:
    """A fund's own name: its house registers it behind the trust's ("GraniteShares ETF
    Trust GraniteShares 2x Long AMD Daily ETF")."""
    first = name.split()[0]
    if (at := name.rfind(f" {first} ")) > 0:
        return name[at + 1 :]
    return _TRUST.sub("", name)


def _also(symbol: str) -> list[str]:
    names = (
        *SPOKEN.get(symbol, ()),
        *ALIAS_OVERRIDES.get(symbol, ()),
        *FORMER_NAME_OVERRIDES.get(symbol, ()),
        *ticker_history().olds.get(symbol, ()),
    )
    return list(dict.fromkeys(names))


def _market_cap(row: Any) -> float | None:
    cap = (row.metrics or {}).get("market_cap")
    if not cap or cap <= 0:
        return None
    # A foreign company's shares are counted as US shares only from its own report.
    if not (row.metrics or {}).get("accounts") and (
        any("foreign issuer" in r for r in row.reasons or ()) or kind_of(row.name) != "common"
    ):
        return None
    return float(f"{cap:.3g}")


def entry(row: Any) -> dict[str, Any]:
    """One name of the list, from its row on the screen and its listed name."""
    said = read(row.verdict, row.reasons or [], row.metrics, row.name)
    fund = said.state == "fund"
    graded = grade_shown(row.verdict, row.reasons or [], row.metrics)
    # What the funds hold is the company's common stock.
    funds = (row.metrics or {}).get("funds") if kind_of(row.name) in COMPANY else None
    also = _also(row.symbol)
    return {
        "symbol": row.symbol,
        "name": (fund_name(row.name) if fund and row.name else clean_name(row.name)) or row.symbol,
        "sector": None if fund else company_sector(row.symbol, row.sic_description),
        "state": said.state,
        "grade": graded.letter if graded else None,
        "why": said.why,
        "market_cap": _market_cap(row),
        **({"funds": funds} if funds else {}),
        **({"also": also} if also else {}),
    }


async def build(engine: AsyncEngine, *, today: date) -> dict[str, Any]:
    as_of = await strict.newest_screen(engine, on_or_before=today)
    if as_of is None:
        raise NoTable("no halal screen is on file")
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT h.symbol, h.verdict, h.reasons, h.metrics, h.sic_description, a.name "
                    "FROM halal_screen_current h LEFT JOIN market_assets a USING (symbol) "
                    "WHERE h.as_of = :d ORDER BY h.symbol"
                ),
                {"d": as_of},
            )
        ).all()
    measures = [
        {
            "symbol": symbol,
            "name": name,
            "sector": None,
            "state": "fund",
            "grade": None,
            "why": "One of the two halal funds we compare with.",
            "page": False,
        }
        for symbol, name in MEASURES.items()
    ]
    return {"screen": as_of.isoformat(), "names": [*(entry(r) for r in rows), *measures]}
