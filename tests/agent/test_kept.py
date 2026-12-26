"""The pages are kept as sent, for ninety days, and never at the price of a decision."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from halal_trader.agent import kept


def _keep(folder: Path, day: date, page: str = "p") -> Path | None:
    return kept.keep(folder, "agent", "session-1-agent", day, system="who you are", page=page)


def test_a_page_reads_back_whole_and_old_days_go(tmp_path: Path) -> None:
    old = _keep(tmp_path, date(2025, 9, 1))
    path = _keep(tmp_path, date(2026, 12, 1), "Estée\nthe market")
    assert old is not None and path is not None and not old.exists()
    assert kept.read(path) == "=== system ===\nwho you are\n\n=== page ===\nEstée\nthe market\n"


def test_the_oldest_days_go_first_when_there_is_no_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kept, "MOST_BYTES", 150)
    for day in range(1, 5):
        _keep(tmp_path, date(2026, 12, day))
    left = sorted(d.name for d in (tmp_path / "prompts" / "agent").iterdir())
    assert left[-1] == "2026-12-04" and "2026-12-01" not in left


def test_a_full_disk_costs_the_copy_and_not_the_session(tmp_path: Path) -> None:
    (tmp_path / "prompts").write_text("in the way")
    assert _keep(tmp_path, date(2026, 12, 1)) is None
