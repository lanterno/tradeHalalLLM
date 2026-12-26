"""The day the bots' inputs were repaired: the line every score is cut at.

On 25 December 2026 what the bots are told was checked against its sources, and
some of it was wrong, late or missing. The repair is one deploy, and each bot's
prompt version changes once with it. A record made on the old inputs says little
about the new ones, so a score that crosses the line shows both sides apart.

The day is the operator's to set, once, as part of that deploy
(``INPUTS_REPAIRED_ON``): the first session whose decisions were all made on
the repaired inputs. Until then nothing is cut, and the scores say so. A day set
too late only makes "before" a little mixed; "after" must never be.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from statistics import mean, stdev
from typing import Any, Final

# What changed, by whose record it cuts. No rule for buying or selling did.
WHY: Final[dict[str, str]] = {
    "day-trader": "its market data and news are given with their age and source, and what it "
    "was told wrongly or not at all is repaired",
    "agent": "results dates and filings arrive the evening they are made, growth is taken from "
    "one filing's own columns, and news says when it is about another company",
    "foresight": "results dates and filings arrive the evening they are made, and another "
    "company's news is left out",
    "picks": "a pick made in the session is no longer shown that day's unfinished bar, nor "
    "live option prices beside the close before",
    "readings": "a price read in the session is no longer called the last close, growth is "
    "taken from one filing's own columns, and news says when it is about another company",
}


@dataclass(frozen=True, slots=True)
class Period:
    """A stretch of a record: all of it, or its part before or after the repair."""

    name: str  # all | before | after
    first: date | None = None  # inclusive; None: no bound
    last: date | None = None

    def holds(self, day: date) -> bool:
        return (self.first is None or day >= self.first) and (self.last is None or day <= self.last)


@dataclass(frozen=True, slots=True)
class Repair:
    on: date | None
    problem: str | None = None  # why the day could not be read

    def side(self, day: date) -> str | None:
        """ "before" or "after"; None while the day is not set."""
        return None if self.on is None else "after" if day >= self.on else "before"

    def periods(self) -> list[Period]:
        """All of a record, then its two sides once the day is set."""
        whole = Period("all")
        if self.on is None:
            return [whole]
        return [
            whole,
            Period("before", last=date.fromordinal(self.on.toordinal() - 1)),
            Period("after", first=self.on),
        ]

    def split[T](self, rows: Iterable[T], day: Callable[[T], date]) -> dict[str, list[T]]:
        """``rows`` by side; empty while the day is not set."""
        if self.on is None:
            return {}
        out: dict[str, list[T]] = {"before": [], "after": []}
        for row in rows:
            out["after" if day(row) >= self.on else "before"].append(row)
        return out

    def by_session(self, days: Iterable[tuple[date, float]]) -> dict[str, dict[str, Any]]:
        """The mean of each side's sessions and its t, from one figure a session."""
        out = {}
        for side, rows in self.split(days, lambda x: x[0]).items():
            values = [v for _, v in rows]
            t = None
            if len(values) > 1 and (sd := stdev(values)) > 0:
                t = round(mean(values) / (sd / math.sqrt(len(values))), 2)
            out[side] = {
                "sessions": len(values),
                "mean": round(mean(values), 6) if values else None,
                "t": t,
            }
        return out

    def line(self, whose: str) -> str:
        """One sentence for a reader of ``whose`` score (a key of ``WHY``)."""
        if self.problem:
            return f"{self.problem}: before and after the repair are not told apart."
        if self.on is None:
            return "The inputs' repair has no day set: every figure is on the inputs as they were."
        return f"Inputs repaired from the session of {self.on}: {WHY[whose]}."

    def view(self, whose: str) -> dict[str, Any]:
        """The same for the web."""
        return {"on": self.on.isoformat() if self.on else None, "line": self.line(whose)}


def repair(settings: Any | None = None) -> Repair:
    """The day as the operator set it. A day that cannot be read is said, never
    guessed, and never stops a bot from starting."""
    if settings is None:
        from halal_trader.config import get_settings

        settings = get_settings()
    said = str(getattr(settings, "inputs_repaired_on", "") or "").strip()
    if not said:
        return Repair(None)
    try:
        return Repair(date.fromisoformat(said))
    except ValueError:
        return Repair(None, f"INPUTS_REPAIRED_ON is {said!r}, not a day like 2027-01-04")
