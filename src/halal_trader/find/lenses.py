"""What a lens is: a few rules over figures already on file, and one figure to sort by.

A stock passes a lens when it passes every rule. A figure that is missing never
passes a rule on it. Two rules compare a stock with others: the ``_sector`` ones
with the median of its sector's halal stocks (a sector of fewer than
``MIN_PEERS`` figures has none, so its stocks do not pass), and ``year_beats``
with the median year of every halal stock.

The phone applies the same rules to the same rows while a rule is being changed
(mobile, ``market/Find.kt``), so ``passes`` works on the rounded figures the phone
is sent, and a sample of real answers is tested on both sides.

A lens sorts, it does not predict: what it is worth is its record's to say
(``find/record.py``).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any, Final

from halal_trader.compliance.sectors import SECTORS

MIN_PEERS: Final = 5
GRADES: Final = ("A+", "A", "B+", "B", "C+", "C")
SIZES: Final[dict[str, tuple[float, float]]] = {
    "small": (0.0, 2e9),
    "mid": (2e9, 1e10),
    "large": (1e10, float("inf")),
}
# What a lens may sort by, and whether the smallest comes first.
SORTS: Final[dict[str, bool]] = {
    "fcf_yield": False,
    "pe": True,
    "revenue_growth": False,
    "roe": False,
    "r1y": False,
    "r3m": False,
    "change": False,
    "from_high": True,
    "grade_use": True,
    "market_cap": False,
}
# The figures a sector's median is taken of.
COMPARED: Final = (
    "pe",
    "fcf_yield",
    "roe",
    "gross_margin",
    "operating_margin",
    "revenue_growth",
    "r1y",
    "r3m",
    "change",
    "from_high",
    "grade_use",
    "market_cap",
)
# Rules with a number: what the phone's rail offers (from, to, step).
RAILS: Final[dict[str, tuple[float, float, float]]] = {
    "pe_max": (4, 80, 1),
    "fcf_min": (-0.10, 0.20, 0.01),
    "growth_min": (-0.30, 1.0, 0.05),
    "roe_min": (-0.20, 0.80, 0.05),
    "r3m_min": (-0.50, 0.50, 0.05),
    "near_high": (0.05, 0.80, 0.05),
    "below_high": (0.0, 0.80, 0.05),
}
SWITCHES: Final = ("pe_sector", "gm_sector", "om_sector", "profitable", "year_beats")
CLOTHS: Final = ("rose", "teal", "lime", "undyed")
MAX_NAME: Final = 24
FIRST: Final = 10  # how many names of a lens are kept each evening

Row = Mapping[str, Any]


class LensError(ValueError):
    """A lens outside the shapes above."""


@dataclass(frozen=True)
class Medians:
    """What the comparing rules compare with, over one session's halal rows."""

    sector: Mapping[str, Mapping[str, float]]  # figure -> sector -> median
    year: float | None  # the median one-year return of every row

    def of(self, key: str, row: Row) -> float | None:
        return self.sector.get(key, {}).get(row["sector"])


def medians(rows: Sequence[Row]) -> Medians:
    by: dict[str, dict[str, list[float]]] = {k: {} for k in COMPARED}
    for r in rows:
        for k in COMPARED:
            if (v := r.get(k)) is not None:
                by[k].setdefault(r["sector"], []).append(v)
    years = [r["r1y"] for r in rows if r.get("r1y") is not None]
    return Medians(
        {k: {s: median(v) for s, v in d.items() if len(v) >= MIN_PEERS} for k, d in by.items()},
        median(years) if years else None,
    )


def _at_least(key: str) -> Callable[[Row, Any, Medians], bool]:
    return lambda r, v, m: r.get(key) is not None and r[key] >= v


def _above_zero_or(key: str) -> Callable[[Row, Any, Medians], bool]:
    """At 0 the rule says "positive", so zero itself does not pass."""
    return lambda r, v, m: r.get(key) is not None and (r[key] > 0 if v == 0 else r[key] >= v)


def _not_below_sector(key: str) -> Callable[[Row, Any, Medians], bool]:
    def test(r: Row, v: Any, m: Medians) -> bool:
        mid = m.of(key, r)
        return r.get(key) is not None and mid is not None and bool(r[key] >= mid)

    return test


def _pe_sector(r: Row, v: Any, m: Medians) -> bool:
    mid = m.of("pe", r)
    return r.get("pe") is not None and mid is not None and bool(r["pe"] < mid)


def _size(r: Row, v: Any, m: Medians) -> bool:
    cap = r.get("market_cap")
    return not v or (cap is not None and any(SIZES[k][0] <= cap < SIZES[k][1] for k in v))


TESTS: Final[dict[str, Callable[[Row, Any, Medians], bool]]] = {
    "grade": lambda r, v, m: (
        r.get("grade") in GRADES and GRADES.index(r["grade"]) <= GRADES.index(v)
    ),
    "sectors": lambda r, v, m: not v or r["sector"] in v,
    "size": _size,
    "pe_max": lambda r, v, m: r.get("pe") is not None and r["pe"] <= v,
    "pe_sector": _pe_sector,
    "fcf_min": _above_zero_or("fcf_yield"),
    "growth_min": _at_least("revenue_growth"),
    "gm_sector": _not_below_sector("gross_margin"),
    "om_sector": _not_below_sector("operating_margin"),
    "profitable": lambda r, v, m: (r.get("operating_margin") or 0) > 0,
    "roe_min": _at_least("roe"),
    "year_beats": lambda r, v, m: (
        r.get("r1y") is not None and m.year is not None and r["r1y"] > m.year
    ),
    "r3m_min": _above_zero_or("r3m"),
    "near_high": lambda r, v, m: r.get("from_high") is not None and r["from_high"] >= -v,
    "below_high": lambda r, v, m: r.get("from_high") is not None and r["from_high"] <= -v,
}


@dataclass(frozen=True)
class Lens:
    id: str
    name: str
    ar: str
    rules: Mapping[str, Any]
    sort: str
    why: str = ""
    cloth: str | None = None  # a lens of one's own: the colour chosen for it


LENSES: Final[tuple[Lens, ...]] = (
    Lens(
        "cheap",
        "Sound and cheap",
        "سليم ورخيص",
        {"grade": "B", "pe_sector": True, "fcf_min": 0, "growth_min": 0},
        "fcf_yield",
        "Pays its way, grows, and costs less than its neighbours.",
    ),
    Lens(
        "growing",
        "Growing fast",
        "نموّ سريع",
        {"growth_min": 0.2, "gm_sector": True, "profitable": True},
        "revenue_growth",
        "Sales climbing by a fifth or more, without giving up margin.",
    ),
    Lens(
        "trend",
        "Strong trend",
        "اتجاه قويّ",
        {"year_beats": True, "r3m_min": 0, "near_high": 0.1},
        "r1y",
        "Ahead over a year and still close to its high.",
    ),
    Lens(
        "dip",
        "Quality on a dip",
        "جودة في هبوط",
        {"roe_min": 0.15, "om_sector": True, "below_high": 0.2},
        "from_high",
        "A strong business whose price has fallen a fifth or more.",
    ),
    Lens(
        "wide",
        "Widest halal margin",
        "أوسع هامش حلال",
        {"grade": "A+"},
        "grade_use",
        "Furthest from every halal limit.",
    ),
)
BUILT_IN: Final = {lens.id: lens for lens in LENSES}


def passes(row: Row, rules: Mapping[str, Any], m: Medians) -> bool:
    return all(TESTS[k](row, v, m) for k, v in rules.items())


def run(rows: Sequence[Row], rules: Mapping[str, Any], sort: str, m: Medians) -> list[Row]:
    """The rows that pass, best of ``sort`` first; a missing figure last, a tie by symbol."""
    sign = 1 if SORTS[sort] else -1

    def key(r: Row) -> tuple[bool, float, str]:
        v = r.get(sort)
        return (v is None, sign * v if v is not None else 0.0, r["symbol"])

    return sorted((r for r in rows if passes(r, rules, m)), key=key)


# ── what a phone may ask to save ──────────────────────────────────────


def _number(value: Any) -> float | None:
    # bool is an int in Python: True must not pass for 1
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def _some_of(key: str, value: Any, allowed: Sequence[str]) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(v, str) or v not in allowed for v in value)
    ):
        raise LensError(f"{key} must be some of {', '.join(allowed)}")
    return [a for a in allowed if a in value]


def check_rules(raw: Any) -> dict[str, Any]:
    """The rules, each inside its rail or list, in the order given; at least one."""
    if not isinstance(raw, dict) or not raw:
        raise LensError("a lens needs at least one rule")
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "grade":
            if not isinstance(value, str) or value not in GRADES:
                raise LensError(f"grade must be one of {', '.join(GRADES)}")
            out[key] = value
        elif key == "sectors":
            out[key] = _some_of(key, value, SECTORS)
        elif key == "size":
            out[key] = _some_of(key, value, tuple(SIZES))
        elif key in SWITCHES:
            if value is not True:
                raise LensError(f"{key} is on or absent")
            out[key] = True
        elif key in RAILS:
            lo, hi, step = RAILS[key]
            n = _number(value)
            if n is None or not lo - 1e-9 <= n <= hi + 1e-9:
                raise LensError(f"{key} must be from {lo} to {hi}")
            if abs(n / step - round(n / step)) > 1e-6:
                raise LensError(f"{key} moves in steps of {step}")
            out[key] = int(round(n)) if step == 1 else round(n, 4)
        else:
            raise LensError(f"no rule is called {str(key)[:40]}")
    return out


def check_name(raw: Any) -> str:
    name = " ".join(unicodedata.normalize("NFC", str(raw or "")).split())
    if not name or len(name) > MAX_NAME:
        raise LensError(f"a name has 1 to {MAX_NAME} letters")
    # letters, marks, digits, punctuation, symbols and spaces; no control or direction marks
    if any(unicodedata.category(c)[0] in "C" for c in name):
        raise LensError("a name is plain text")
    return name


def check_sort(raw: Any) -> str:
    if not isinstance(raw, str) or raw not in SORTS:
        raise LensError(f"sort must be one of {', '.join(SORTS)}")
    return str(raw)


def check_cloth(raw: Any) -> str:
    if not isinstance(raw, str) or raw not in CLOTHS:
        raise LensError(f"cloth must be one of {', '.join(CLOTHS)}")
    return str(raw)
