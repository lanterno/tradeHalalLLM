"""Small JSON files in the data volume, written so that a reader never sees half of one."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any


def write_json(path: Path, value: Any) -> None:
    """``value`` at ``path``, whole or not at all: written beside it, then renamed over it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        f.flush()
        os.fsync(f.fileno())  # or a power cut may leave the name on an empty file
    tmp.replace(path)
