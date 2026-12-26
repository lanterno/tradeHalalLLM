"""Every prompt sent, kept beside its decision for ninety days.

``llm_decisions`` holds the model's answer and not what it was shown, so what a
past look was told could only be guessed at. Each prompt is one compressed JSON
file in the data volume, named by the decision's id: ``prompts/<book>/<New York
date>/<id>.json.gz``. Files, not a table, so no migration.

Bounded in age (:data:`KEEP_DAYS`) and in size (:data:`MAX_CHARS` a text). Every
configured secret is replaced before anything is written.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
from collections.abc import Collection, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from halal_trader.core.http import redact
from halal_trader.market_hours import MARKET_TZ

logger = logging.getLogger(__name__)

KEEP_DAYS = 400
MAX_CHARS = 400_000  # some twenty times a trading prompt
_SECRET_NAMES = ("key", "secret", "token", "password", "confirmation", "database_url", "chat_id")


def secrets_of(settings: BaseModel) -> list[str]:
    """Every non-empty secret in the settings, by the names of their fields."""
    found: list[str] = []
    for name in type(settings).model_fields:
        value = getattr(settings, name)
        if isinstance(value, BaseModel):
            found += secrets_of(value)
        elif value and any(part in name for part in _SECRET_NAMES):
            text = value.get_secret_value() if hasattr(value, "get_secret_value") else value
            if isinstance(text, str) and len(text) >= 6:
                found.append(text)
    return sorted(set(found), key=len, reverse=True)


class PromptLog:
    """One book's prompts. Never raises: a prompt not kept must not cost a decision."""

    def __init__(self, data_dir: Path, book: str, *, secrets: Collection[str] = ()) -> None:
        self._folder = data_dir / "prompts" / book
        self._secrets = tuple(secrets)

    def path(self, decision_id: int, day: date) -> Path:
        return self._folder / day.isoformat() / f"{decision_id}.json.gz"

    def keep(
        self, decision_id: int, sent: Mapping[str, Any], *, now: datetime | None = None
    ) -> None:
        """Write ``sent`` (its texts redacted and cut to size) for one decision."""
        now = now or datetime.now(UTC)
        day = now.astimezone(MARKET_TZ).date()
        path = self.path(decision_id, day)
        try:
            body = {"id": decision_id, "at": now.isoformat()} | {
                k: redact(v, *self._secrets)[:MAX_CHARS] if isinstance(v, str) else v
                for k, v in sent.items()
            }
            first_of_the_day = not path.parent.exists()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_bytes(gzip.compress(json.dumps(body, ensure_ascii=False).encode()))
            tmp.chmod(0o600)
            tmp.replace(path)
            if first_of_the_day:
                self._prune(day)
        except Exception as exc:  # noqa: BLE001 -- see the class
            logger.warning("Prompt of decision %s not kept: %r", decision_id, exc)

    def _prune(self, today: date) -> None:
        for folder in self._folder.iterdir():
            try:
                old = date.fromisoformat(folder.name) < today - timedelta(days=KEEP_DAYS)
            except ValueError:
                continue
            if old:
                shutil.rmtree(folder)


def read(path: Path) -> dict[str, Any]:
    """One kept prompt: ``id``, ``at``, ``version``, ``system``, ``user``, ..."""
    return dict(json.loads(gzip.decompress(path.read_bytes())))
