"""A rule's record: its test on the stored years, its sessions on paper, and their sums.

A session before the day a rule was written down belongs to its test; a session
after it is paper. Both are the same engine on the same files, so the paper
record continues the test exactly. Summaries are the mean session (after
costs), its t, the share of sessions that made money and what $1,000 became.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Final

from halal_trader.lab import engine, rules, store
from halal_trader.market_hours import MARKET_TZ

logger = logging.getLogger(__name__)

WINDOWS: Final = (("5y", 5), ("3y", 3))
# Tests run one at a time, off the event loop: twenty written at once wait their turn
# rather than fill the default pool the web's other threads use.
TESTS: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lab-test")


def first_paper(rule: rules.Rule) -> date:
    """The first session that opened after the rule was written down (New York's 09:30):
    every session before it is its test, it and every one after are paper."""
    at = datetime.fromisoformat(rule.registered_at).astimezone(MARKET_TZ)
    return at.date() if at.time() < time(9, 30) else at.date() + timedelta(days=1)


def test(data_dir: Path, rule: rules.Rule) -> dict[str, Any]:
    """Run ``rule`` on every stored session before its first paper one, and keep it."""
    back: dict[str, Any] = {}
    for path in store.days(data_dir, end=first_paper(rule) - timedelta(days=1)):
        r = engine.evaluate(rule, store.load(path))
        if r is not None:
            back[r.day.isoformat()] = r.view()

    def put(kept: dict[str, Any]) -> None:
        kept["backtest"] = back
        kept["tested_at"] = datetime.now(UTC).isoformat()

    return rules.update_results(data_dir, rule.id, put)


def untested(data_dir: Path) -> list[rules.Rule]:
    """Rules whose test never finished (a restart in the middle of one)."""
    return [
        r for r in rules.all_rules(data_dir) if not rules.results(data_dir, r.id).get("tested_at")
    ]


def paper(data_dir: Path, day: date) -> int:
    """Every rule whose paper had begun by ``day``, on that stored session. Returns how
    many ran; one rule that fails is logged and the others still run."""
    path = store.folder(data_dir) / f"{day.isoformat()}.npz"
    if not path.exists():
        return 0
    d = store.load(path)
    ran = 0
    for rule in rules.all_rules(data_dir):
        if first_paper(rule) > day:
            continue
        try:
            r = engine.evaluate(rule, d)
            view = r.view() if r is not None else {"net": None, "picks": [], "why": "too few names"}
            rules.update_results(data_dir, rule.id, _put_paper(day, view))
            ran += 1
        except Exception as exc:  # noqa: BLE001 -- the next rule still gets its session
            logger.warning("lab: %s not put on %s: %r", rule.id, day, exc)
    return ran


def paper_again(data_dir: Path, since: date) -> int:
    """Put every rule's paper on the stored sessions from ``since`` on once more, after
    those files were corrected. The tests are left as they were run."""
    return sum(
        paper(data_dir, date.fromisoformat(p.name[:10])) for p in store.days(data_dir, start=since)
    )


def _put_paper(day: date, view: dict[str, Any]) -> Callable[[dict[str, Any]], None]:
    def put(kept: dict[str, Any]) -> None:
        kept.setdefault("paper", {})[day.isoformat()] = view

    return put


def summarise(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"sessions": 0, "mean": None, "t": None, "hit": None, "grown": None}
    mu = sum(values) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    grown = 1000.0
    for v in values:
        grown *= 1 + v
    return {
        "sessions": n,
        "mean": mu,
        "t": mu / (sd / math.sqrt(n)) if sd > 0 else None,
        "hit": sum(v > 0 for v in values) / n,
        "grown": grown,
    }


def _series(part: dict[str, Any], since: date | None = None) -> list[tuple[str, float]]:
    return [
        (day, float(r["net"]))
        for day, r in sorted(part.items())
        if r.get("net") is not None and (since is None or date.fromisoformat(day) >= since)
    ]


_cards: dict[str, tuple[int, dict[str, Any]]] = {}
_cards_lock = threading.Lock()


def card(data_dir: Path, rule: rules.Rule) -> dict[str, Any]:
    """What the lab's list shows of a rule; kept until its results file changes."""
    stamp = rules.results_mtime(data_dir, rule.id)
    key = f"{data_dir}/{rule.id}"
    with _cards_lock:
        hit = _cards.get(key)
    if hit is not None and hit[0] == stamp and stamp:
        return hit[1]
    value = _card(data_dir, rule)
    with _cards_lock:
        _cards[key] = (stamp, value)
    return value


def _card(data_dir: Path, rule: rules.Rule) -> dict[str, Any]:
    kept = rules.results(data_dir, rule.id)
    back = kept.get("backtest", {})
    last = max(back) if back else None
    windows = {}
    for label, years in WINDOWS:
        since = date.fromisoformat(last) - timedelta(days=365 * years) if last else None
        windows[label] = summarise([v for _, v in _series(back, since)])
    return {
        "id": rule.id,
        "title": rule.title,
        "describe": rule.describe(),
        "rule": rules_view(rule),
        "registered_at": rule.registered_at,
        "tested": kept.get("tested_at") is not None,
        "windows": windows,
        "paper": summarise([v for _, v in _series(kept.get("paper", {}))]),
    }


def page(data_dir: Path, rule: rules.Rule, *, last: int = 20) -> dict[str, Any]:
    """A rule's page: its card, its $1,000 through three years and paper, its recent picks."""
    kept = rules.results(data_dir, rule.id)
    back = kept.get("backtest", {})
    since = date.fromisoformat(max(back)) - timedelta(days=365 * 3) if back else None
    curve = []
    value = 1000.0
    for day, v in _series(back, since):
        value *= 1 + v
        curve.append({"day": day, "value": round(value, 2), "paper": False})
    for day, v in _series(kept.get("paper", {})):
        value *= 1 + v
        curve.append({"day": day, "value": round(value, 2), "paper": True})
    recent = sorted(
        [(d, r, False) for d, r in back.items()]
        + [(d, r, True) for d, r in kept.get("paper", {}).items()]
    )[-last:]
    return {
        **_card(data_dir, rule),
        "curve": curve,
        "recent": [
            {"day": d, "paper": p, "net": r.get("net"), "picks": r.get("picks", [])}
            for d, r, p in reversed(recent)
        ],
    }


def rules_view(rule: rules.Rule) -> dict[str, Any]:
    return {
        "kind": rule.kind,
        "rank_by": rule.rank_by,
        "buy_at": rule.buy_at,
        "top": rule.top,
        "sell_at": rule.sell_at,
        "stop": rule.stop,
        "min_grade": rule.min_grade,
        "filters": list(rule.filters),
    }
