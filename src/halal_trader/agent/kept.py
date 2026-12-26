"""Every page a model was sent, kept as it was sent.

``agent_steps`` holds what a session looked up and said, not the page it started from,
and a forecast keeps only its scores. Without the page nobody can tell later whether a
bad decision came from the model or from what it was told. So each one is written here,
system text and all, as a compressed file in the data volume::

    prompts/agent/2026-12-28/session-123-agent.txt.gz
    prompts/foresight/2026-12-28/claude.txt.gz

Files and not a table: they are read by a person, seldom, and need no migration. They
hold a book's figures, so they stay in the volume and never go to the log. A page that
cannot be kept never stops the decision it belongs to.
"""

from __future__ import annotations

import gzip
import logging
import re
import shutil
from datetime import date, timedelta
from pathlib import Path
from typing import Final

logger = logging.getLogger(__name__)

KEEP_DAYS: Final = 400
MOST_BYTES: Final = 200_000_000  # for each kind; the oldest days go first
_DAY: Final = re.compile(r"\d{4}-\d{2}-\d{2}")


def keep(data_dir: Path, kind: str, name: str, day: date, *, system: str, page: str) -> Path | None:
    """Write one page; None, and a warning, when it could not be."""
    folder = data_dir / "prompts" / kind
    try:
        path = folder / day.isoformat() / f"{re.sub(r'[^A-Za-z0-9._-]', '-', name)}.txt.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            gzip.compress(f"=== system ===\n{system}\n\n=== page ===\n{page}\n".encode())
        )
        _forget_old(folder, day)
    except OSError as exc:
        logger.warning("the page %s/%s was not kept: %r", kind, name, exc)
        return None
    return path


def read(path: Path) -> str:
    return gzip.decompress(path.read_bytes()).decode()


def _forget_old(folder: Path, today: date) -> None:
    days = sorted(d for d in folder.iterdir() if d.is_dir() and _DAY.fullmatch(d.name))
    since = (today - timedelta(days=KEEP_DAYS)).isoformat()
    sizes = {d: sum(f.stat().st_size for f in d.iterdir()) for d in days}
    total = sum(sizes.values())
    for d in days[:-1]:  # never the newest
        if d.name >= since and total <= MOST_BYTES:
            break
        shutil.rmtree(d)
        total -= sizes[d]
