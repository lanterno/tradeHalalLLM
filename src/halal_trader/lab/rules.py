"""The lab's rules: what one is, the few shapes it may take, and where each is kept.

A rule is a recipe a phone can build from fixed choices, never code: rank the
halal stocks by a measure at a buy time, keep the top few (after filters), sell
at a time or the close, with or without a stop below the buy. Or the fixed
opening-range breakout. Every value is checked against these lists here, so a
rule that reaches the engine is one of them (the phone's request passes the
same check on the way in).

A rule is written down with its time before it is tested (``registered_at``),
and kept with its results, good or bad: there is no delete.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

RANK_BY: Final = ("gain", "gap", "since_open", "volume")
BUY_AT: Final = ("09:35", "09:40", "09:45", "09:50", "10:00", "10:15", "10:30", "11:00")
SELL_AT: Final = ("10:30", "11:00", "12:00", "14:00", "close")
TOPS: Final = (1, 2, 3, 5, 10)
STOPS: Final = (0.0, 0.01, 0.02, 0.03, 0.05)
GRADES: Final = ("A+", "A", "B+", "B", "C+", "C")
FILTERS: Final = ("news", "tech", "floor")  # floor: $5 and $1M traded by the buy
KINDS: Final = ("rank", "breakout")
MAX_TITLE: Final = 60
MAX_RULES: Final = 300  # in all: each is tested, and put on every session after it
_ID: Final = re.compile(r"^[a-z0-9-]{3,40}$")


class RuleError(ValueError):
    """A rule outside the lab's shapes."""


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    kind: str = "rank"
    rank_by: str = "gain"
    buy_at: str = "09:50"
    top: int = 3
    sell_at: str = "12:00"
    stop: float = 0.0
    min_grade: str = "C"
    filters: tuple[str, ...] = ("floor",)
    registered_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    origin: str = "phone"  # or "research", for the two tested on 2026-12-20

    def describe(self) -> str:
        """One sentence a person reads: what the rule buys and when it sells."""
        if self.kind == "breakout":
            what = (
                "the 20 halal stocks with the most unusual first-5-minute volume; buy a break "
                "of that range, stop a tenth of the day's range below, out at the close"
            )
        else:
            by = {
                "gain": "up most since yesterday's close",
                "gap": "that opened highest over yesterday's close",
                "since_open": "up most since the open",
                "volume": "trading most above their usual volume",
            }[self.rank_by]
            sell = "at the close" if self.sell_at == "close" else f"at {self.sell_at}"
            stop = f", stop {self.stop:.0%} below" if self.stop else ""
            what = f"at {self.buy_at}, the {self.top} halal stocks {by}; sold {sell}{stop}"
        extra = []
        if "news" in self.filters:
            extra.append("with news since the close")
        if "tech" in self.filters:
            extra.append("tech only")
        if self.min_grade != "C":
            extra.append(f"grade {self.min_grade} or better")
        if "floor" in self.filters:
            extra.append("$5+, $1M traded")
        return what + ("; " + ", ".join(extra) if extra else "")


def check(raw: dict[str, Any]) -> Rule:
    """A rule from a request's fields, or RuleError naming the first one outside the lists."""

    def pick(key: str, allowed: tuple[Any, ...], default: Any) -> Any:
        value = raw.get(key, default)
        if isinstance(default, float) and type(value) is int:
            value = float(value)  # "stop": 0 is 0.0
        # the type too: 2.0 == 2 and True == 1 would pass `in`, and break a slice
        if type(value) is not type(default) or value not in allowed:
            raise RuleError(f"{key} must be one of {', '.join(map(str, allowed))}")
        return value

    kind = pick("kind", KINDS, "rank")
    filters = raw.get("filters", ["floor"])
    if not isinstance(filters, list) or any(f not in FILTERS for f in filters):
        raise RuleError(f"filters must be a list of {', '.join(FILTERS)}")
    title = str(raw.get("title") or "").strip()[:MAX_TITLE]
    rule = Rule(
        id="",
        title=title,
        kind=kind,
        rank_by=pick("rank_by", RANK_BY, "gain"),
        buy_at=pick("buy_at", BUY_AT, "09:50"),
        top=pick("top", TOPS, 3),
        sell_at=pick("sell_at", SELL_AT, "12:00"),
        stop=pick("stop", STOPS, 0.0),
        min_grade=pick("min_grade", GRADES, "C"),
        filters=tuple(sorted(set(filters))),
    )
    if kind == "rank" and _minutes(rule.sell_at) <= _minutes(rule.buy_at):
        raise RuleError("the rule must sell after it buys")
    return rule


def _minutes(at: str) -> int:
    if at == "close":
        return 16 * 60
    hh, mm = at.split(":")
    return int(hh) * 60 + int(mm)


# ── storage: data_dir/lab/rules/<id>.json, data_dir/lab/results/<id>.json ──


def _rules(data_dir: Path) -> Path:
    return data_dir / "lab" / "rules"


def _results(data_dir: Path) -> Path:
    return data_dir / "lab" / "results"


_RESULTS = threading.Lock()  # one writer of a results file at a time, in this process


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")))
    tmp.replace(path)


def save(data_dir: Path, rule: Rule) -> Rule:
    """Write ``rule`` down; one without an id gets the next free one."""
    if not rule.id:
        taken = {p.stem for p in _rules(data_dir).glob("*.json")}
        n = 1
        while f"rule-{n}" in taken:
            n += 1
        rule = Rule(**{**asdict(rule), "id": f"rule-{n}", "title": rule.title or f"Rule {n}"})
    if not _ID.match(rule.id):
        raise RuleError("a rule's id is lowercase letters, digits and dashes")
    _write(_rules(data_dir) / f"{rule.id}.json", asdict(rule))
    return rule


def load(data_dir: Path, rule_id: str) -> Rule | None:
    if not _ID.match(rule_id):
        return None
    path = _rules(data_dir) / f"{rule_id}.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    raw["filters"] = tuple(raw.get("filters", ()))
    return Rule(**raw)


def all_rules(data_dir: Path) -> list[Rule]:
    out = [load(data_dir, p.stem) for p in sorted(_rules(data_dir).glob("*.json"))]
    return sorted((r for r in out if r is not None), key=lambda r: r.registered_at)


def results(data_dir: Path, rule_id: str) -> dict[str, Any]:
    """A rule's sessions so far: ``backtest`` and ``paper``, each {day: result}."""
    path = _results(data_dir) / f"{rule_id}.json"
    if not path.exists():
        return {"backtest": {}, "paper": {}, "tested_at": None}
    return dict(json.loads(path.read_text()))


def save_results(data_dir: Path, rule_id: str, value: dict[str, Any]) -> None:
    with _RESULTS:
        _write(_results(data_dir) / f"{rule_id}.json", value)


def update_results(
    data_dir: Path, rule_id: str, change: Callable[[dict[str, Any]], None]
) -> dict[str, Any]:
    """Read a rule's results, ``change`` them and write them back, with no other write
    between (a test that takes minutes must not undo the night's paper)."""
    with _RESULTS:
        kept = results(data_dir, rule_id)
        change(kept)
        _write(_results(data_dir) / f"{rule_id}.json", kept)
        return kept


def results_mtime(data_dir: Path, rule_id: str) -> int:
    path = _results(data_dir) / f"{rule_id}.json"
    return path.stat().st_mtime_ns if path.exists() else 0
