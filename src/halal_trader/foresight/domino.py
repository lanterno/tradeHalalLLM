"""The domino map: what has just happened to the companies a stock lives from.

``links.py`` read who names whom. Here the names become tickers, and each day's
map is drawn from the reports filed by then. A shock is then followed along it:

* ``customers_n``: how a company's customers did over ``n`` sessions against the
  market, weighted by the share of its sales they are;
* ``chain_n``: the same for its customers' customers, and theirs: two and three
  steps away, where fewer people look;
* ``suppliers_n``: the other direction, for the companies it buys from.

The stock itself is never in its own chain. A report speaks for at most
``GOOD_FOR`` sessions, and a newer one of the same company replaces it.
"""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.panel import MARKET, Floats
from halal_trader.data.store import stored_symbols
from halal_trader.foresight.data import session_of

GOOD_FOR: Final = 290  # sessions: a year, and time for a late report
DEFAULT_SHARE: Final = 10.0  # a customer worth naming, its share not given
SPANS: Final = (5, 20)

FIELDS: Final[dict[str, str]] = {
    **{
        f"customers_{n}": f"how the customers its annual report names did over {n} sessions, "
        "less the market, %, weighted by their share of its sales"
        for n in SPANS
    },
    **{
        f"chain_{n}": f"the same for its customers' customers and theirs (2 and 3 steps), {n} "
        "sessions, %"
        for n in SPANS
    },
    **{
        f"suppliers_{n}": f"how the suppliers it depends on did over {n} sessions, less the "
        "market, %"
        for n in SPANS
    },
}


@dataclass(frozen=True, slots=True)
class Report:
    symbol: str
    at: datetime
    links: tuple[tuple[str, str, float | None], ...]  # company as written, role, share of sales


# Words that say what kind of company it is, not which one: "Nike Retail Services"
# is Nike, but "Duke University" is not Duke Energy.
_KIND: Final = frozenset(
    "ag and co companies company corp corporation de enterprises foods global group holding "
    "holdings inc incorporated industries international laboratories limited llc lp ltd motor "
    "motors na north america american nv operations pharma pharmaceutical pharmaceuticals plc "
    "products retail sa sales se semiconductor semiconductors services solutions stores supply "
    "systems technologies technology the usa worldwide".split()
)
# What a report calls a company that headlines call something else, or that two
# listed names share since a split.
_KNOWN: Final[dict[str, str]] = {
    "alphabet": "GOOGL",
    "amerisourcebergen": "COR",
    "cocacola": "KO",
    "dell": "DELL",
    "dell technologies": "DELL",
    "facebook": "META",
    "fedex": "FDX",
    "general electric": "GE",
    "google": "GOOGL",
    "hewlett packard": "HPQ",
    "office depot": "ODP",
    "sams club": "WMT",
}


class Names:
    """A company's name as a report writes it -> its ticker, or None when unsure."""

    def __init__(self, aliases: Iterable[tuple[str, str]]) -> None:
        owners: dict[str, set[str]] = defaultdict(set)
        for symbol, alias in aliases:
            owners[_flat(alias)].add(symbol)
        # A name two companies answer to is no answer.
        self._owner = {a: next(iter(s)) for a, s in owners.items() if len(s) == 1} | _KNOWN

    def ticker(self, company: str) -> str | None:
        words = _flat(re.sub(r"\(.*?\)", " ", company)).split()
        if words[:1] == ["the"]:
            words = words[1:]
        for n in range(len(words), 0, -1):
            found = self._owner.get(" ".join(words[:n]))
            if found and all(w in _KIND for w in words[n:]):
                return found
        return None


def _flat(name: str) -> str:
    plain = name.lower().replace("-", "").replace("'", "").replace("\u2019", "").replace(".", "")
    return re.sub(r"[^a-z0-9]+", " ", plain).strip()


def _followed(
    edges: Mapping[int, list[tuple[int, float]]], shock: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """(one step, the average of two and three steps) of ``shock`` along ``edges``."""
    one = np.full(size, np.nan)
    far = np.full(size, np.nan)

    def step(start: dict[int, float], origin: int) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for node, weight in start.items():
            onward = [(j, w) for j, w in edges.get(node, ()) if j != origin]
            total = sum(w for _, w in onward)
            for j, w in onward:
                out[j] += weight * w / total
        return out

    def felt(reach: dict[int, float]) -> float:
        known = [(w, shock[j]) for j, w in reach.items() if np.isfinite(shock[j])]
        total = sum(w for w, _ in known)
        return sum(w * x for w, x in known) / total if total > 0 else np.nan

    for i in edges:
        first = step({i: 1.0}, i)
        one[i] = felt(first)
        second = step(first, i)
        third = step(second, i)
        steps = [x for x in (felt(second), felt(third)) if np.isfinite(x)]
        if steps:
            far[i] = float(np.mean(steps))
    return one, far


def chains(
    reports: Iterable[Report],
    names: Names,
    symbols: list[str],
    close: Floats,
    days: list[date],
    wanted: list[str],
) -> dict[str, Floats]:
    """The ``FIELDS`` for ``wanted``, from the closes of every stored name."""
    place = {s: i for i, s in enumerate(symbols)}
    ordinals = np.array([d.toordinal() for d in days])
    starts: dict[int, list[tuple[int, list[tuple[int, int, float]]]]] = defaultdict(list)
    for r in reports:
        t = session_of(r.at, days, ordinals)
        if t is None or r.symbol not in place:
            continue
        me = place[r.symbol]
        sells: list[tuple[int, int, float]] = []  # (seller, buyer, share of the seller's sales)
        for company, role, share in r.links:
            other = names.ticker(company)
            if other is None or other not in place or place[other] == me:
                continue
            pair = (me, place[other]) if role == "customer" else (place[other], me)
            known = share if role == "customer" and share else DEFAULT_SHARE
            sells.append((*pair, known))
        starts[t].append((me, sells))

    moves = {}
    with np.errstate(all="ignore"):
        for n in SPANS:
            move = np.full_like(close, np.nan)
            move[:, n:] = (close[:, n:] / close[:, :-n] - 1) * 100
            moves[n] = move - move[place[MARKET]]

    out = {f: np.full((len(wanted), len(days)), np.nan, dtype=np.float32) for f in FIELDS}
    rows = np.array([place.get(s, -1) for s in wanted])
    speaking: dict[int, tuple[int, list[tuple[int, int, float]]]] = {}
    for t in range(len(days)):
        for me, sells in starts.get(t, ()):
            speaking[me] = (t, sells)
        buyers: dict[int, dict[int, float]] = defaultdict(dict)
        sellers: dict[int, dict[int, float]] = defaultdict(dict)
        for since, sells in speaking.values():
            if t - since > GOOD_FOR:
                continue
            for seller, buyer, share in sells:
                buyers[seller][buyer] = max(share, buyers[seller].get(buyer, 0.0))
                sellers[buyer][seller] = max(share, sellers[buyer].get(seller, 0.0))
        down = {i: list(e.items()) for i, e in buyers.items()}
        up = {i: list(e.items()) for i, e in sellers.items()}
        for n in SPANS:
            near, far = _followed(down, moves[n][:, t], len(symbols))
            behind, _ = _followed(up, moves[n][:, t], len(symbols))
            for field, values in (("customers", near), ("chain", far), ("suppliers", behind)):
                out[f"{field}_{n}"][:, t] = np.where(rows >= 0, values[rows], np.nan)
    return out


async def load_fields(
    engine: AsyncEngine, reports: Iterable[Report], days: list[date], wanted: list[str]
) -> dict[str, Floats]:
    """The map's fields from the database: every stored name's closes, not only halal ones,
    since a halal supplier's customer need not be."""
    async with engine.connect() as conn:
        aliases = [
            (r.symbol, r.alias)
            for r in await conn.execute(
                text("SELECT symbol, alias FROM story_aliases WHERE source <> 'ticker'")
            )
        ]
        symbols = await stored_symbols(engine, "all")
        column = {d: t for t, d in enumerate(days)}
        close = np.full((len(symbols), len(days)), np.nan, dtype=np.float32)
        place = {s: i for i, s in enumerate(symbols)}
        for at in range(0, len(symbols), 100):
            for r in await conn.execute(
                text(
                    "SELECT symbol, array_agg(day) AS days, array_agg(close::real) AS closes "
                    "FROM daily_bars WHERE adjustment = 'all' AND symbol = ANY(:s) GROUP BY symbol"
                ),
                {"s": symbols[at : at + 100]},
            ):
                for d, c in zip(r.days, r.closes, strict=True):
                    if (t := column.get(d)) is not None:
                        close[place[r.symbol], t] = c
    return await asyncio.to_thread(chains, reports, Names(aliases), symbols, close, days, wanted)
