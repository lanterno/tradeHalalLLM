"""What Find keeps: the starred stocks, the lenses made on the phone, and each
evening's lists. Files under ``data_dir/find``, beside the lab's and for the same
reason: no process but the web's reads them, so they need no place in the schema
every container checks. ``just backup`` copies them.

    find/stars.json          the starred symbols, oldest first
    find/lenses/own-3.json   one lens; ``removed`` once taken down, so an id is never
                             given twice and an old list still says what it was
    find/kept/2026-12-22.json  that session's lists; written once, never changed
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

from halal_trader.find import lenses
from halal_trader.find.lenses import Lens, LensError

logger = logging.getLogger(__name__)

MAX_STARS: Final = 200
MAX_LENSES: Final = 12  # at once: each is worked out at every table and every evening
MAX_EVER: Final = 500
OWN_ID: Final = re.compile(r"^own-[1-9][0-9]{0,3}$")
OWN_AR: Final = "عدستك"


class Full(LensError):
    """No room for another."""


class NoLens(LookupError):
    """No lens of one's own has that id."""


class Shelf:
    """One process writes here (the web's), one change at a time."""

    _lock = threading.RLock()

    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir / "find"

    def _write(self, path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with tmp.open("w") as f:
            f.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
            f.flush()
            os.fsync(f.fileno())  # or a power cut may leave the name on an empty file
        tmp.replace(path)

    @staticmethod
    def _read(path: Path, kind: type) -> Any:
        """A file's value, or None when it is not there or cannot be read: one bad file
        costs what it held, never the whole table."""
        try:
            value = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            logger.error("find: %s cannot be read: %r", path.name, exc)
            return None
        return value if isinstance(value, kind) else None

    # ── stars ─────────────────────────────────────────────────────────

    def stars(self) -> list[str]:
        return [str(s) for s in self._read(self.root / "stars.json", list) or ()]

    def star(self, symbol: str, on: bool) -> list[str]:
        path = self.root / "stars.json"
        with self._lock:
            if path.exists() and self._read(path, list) is None:
                path.replace(path.with_suffix(".unreadable"))  # not written over
            now = [s for s in self.stars() if s != symbol]
            if on:
                if len(now) >= MAX_STARS:
                    raise Full(f"at most {MAX_STARS} stars")
                now.append(symbol)
            self._write(path, now)
            return now

    # ── lenses of one's own ───────────────────────────────────────────

    def _files(self) -> list[Path]:
        found = [p for p in (self.root / "lenses").glob("own-*.json") if OWN_ID.match(p.stem)]
        return sorted(found, key=lambda p: int(p.stem.removeprefix("own-")))

    def own(self) -> list[Lens]:
        out = []
        for path in self._files():
            raw = self._read(path, dict)
            if raw is None or raw.get("removed"):
                continue
            try:  # checked again: a rule this version does not know must not break the table
                rules, sort = lenses.check_rules(raw["rules"]), lenses.check_sort(raw["sort"])
                out.append(Lens(path.stem, raw["name"], OWN_AR, rules, sort, "", raw["cloth"]))
            except (KeyError, LensError) as exc:
                logger.error("find: lens %s is left out: %r", path.stem, exc)
        return out

    def save(self, raw: dict[str, Any]) -> Lens:
        """A new lens, or the one of ``id`` with new rules, name, cloth or sort."""
        name = lenses.check_name(raw.get("name"))
        rules = lenses.check_rules(raw.get("rules"))
        sort = lenses.check_sort(raw.get("sort"))
        cloth = lenses.check_cloth(raw.get("cloth"))
        with self._lock:
            mine = {x.id: x for x in self.own()}
            lens_id = raw.get("id")
            if lens_id is not None and (not isinstance(lens_id, str) or lens_id not in mine):
                raise NoLens(str(lens_id)[:40])
            others = [x.name for x in (*lenses.LENSES, *mine.values()) if x.id != lens_id]
            if name.casefold() in {o.casefold() for o in others}:
                raise LensError("another lens has this name")
            files = self._files()
            if lens_id is None:
                if len(mine) >= MAX_LENSES:
                    raise Full(f"at most {MAX_LENSES} lenses of your own")
                if len(files) >= MAX_EVER:
                    raise Full("no more lenses can be written down")
                last = int(files[-1].stem.removeprefix("own-")) if files else 0
                lens_id = f"own-{last + 1}"
            self._write(
                self.root / "lenses" / f"{lens_id}.json",
                {
                    "name": name,
                    "rules": rules,
                    "sort": sort,
                    "cloth": cloth,
                    "saved_at": datetime.now(UTC).isoformat(),
                },
            )
            return Lens(lens_id, name, OWN_AR, rules, sort, "", cloth)

    def remove(self, lens_id: str) -> None:
        with self._lock:
            if lens_id not in {x.id for x in self.own()}:
                raise NoLens(lens_id)
            path = self.root / "lenses" / f"{lens_id}.json"
            self._write(path, {**json.loads(path.read_text()), "removed": True})

    # ── the evenings ──────────────────────────────────────────────────

    def kept_days(self) -> list[date]:
        return sorted(date.fromisoformat(p.stem) for p in (self.root / "kept").glob("2*.json"))

    def kept(self, day: date) -> dict[str, Any] | None:
        """That evening's lists; None when its file cannot be read."""
        value: dict[str, Any] | None = self._read(
            self.root / "kept" / f"{day.isoformat()}.json", dict
        )
        return value

    def keep(self, day: date, value: dict[str, Any]) -> bool:
        """Write ``day``'s lists; False, and nothing changed, when they are written already."""
        path = self.root / "kept" / f"{day.isoformat()}.json"
        with self._lock:
            if path.exists():
                return False
            self._write(path, value)
            return True

    def version(self) -> tuple[int, ...]:
        """Changes whenever the stars or the lenses do (a kept table is made again)."""
        paths = [self.root / "stars.json", *self._files()]
        return tuple(p.stat().st_mtime_ns for p in paths if p.exists())
