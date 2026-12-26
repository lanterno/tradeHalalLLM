"""Each prompt sent is kept beside its decision: whole, redacted, for ninety days."""

from __future__ import annotations

import gzip
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from halal_trader.config import AlpacaSettings, Settings
from halal_trader.core.llm.tools import SUBMIT_DECISIONS_TOOL
from halal_trader.core.prompt_log import KEEP_DAYS, PromptLog, read, secrets_of
from halal_trader.core.strategy import BaseStrategy

NOW = datetime(2026, 12, 24, 1, 0, tzinfo=UTC)  # still the 23rd in New York


def test_a_prompt_is_read_back_by_its_decision(tmp_path: Path) -> None:
    log = PromptLog(tmp_path, "day-live")
    log.keep(1397, {"version": "v@1", "system": "s", "user": "Prix: 5 €"}, now=NOW)
    path = tmp_path / "prompts" / "day-live" / "2026-12-23" / "1397.json.gz"
    assert read(path) == {
        "id": 1397,
        "at": NOW.isoformat(),
        "version": "v@1",
        "system": "s",
        "user": "Prix: 5 €",
    }


def test_no_secret_reaches_the_file(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        alpaca=AlpacaSettings(_env_file=None, api_key="PUBLICID", secret_key="very-secret"),
    )
    secrets = secrets_of(settings)
    assert {"PUBLICID", "very-secret", settings.database_url} <= set(secrets)
    log = PromptLog(tmp_path, "b", secrets=secrets)
    log.keep(1, {"user": f"error at {settings.database_url}?k=very-secret"}, now=NOW)
    body = gzip.decompress(log.path(1, date(2026, 12, 23)).read_bytes()).decode()
    assert "very-secret" not in body and settings.database_url not in body


def test_old_days_go_and_nothing_else(tmp_path: Path) -> None:
    log = PromptLog(tmp_path, "b")
    for back in (KEEP_DAYS + 1, KEEP_DAYS, 1):
        log.keep(back, {}, now=NOW - timedelta(days=back))
    (tmp_path / "prompts" / "b" / "notes").mkdir()
    log.keep(5, {}, now=NOW)
    assert len(list((tmp_path / "prompts" / "b").iterdir())) == 4  # two days, today and notes


def test_a_full_disk_costs_no_decision(tmp_path: Path) -> None:
    (tmp_path / "prompts").write_text("a file where the folder should be")
    PromptLog(tmp_path, "b").keep(1, {"user": "x"})


async def _decide(tmp_path: Path, answer: Any) -> dict[str, Any]:
    llm = MagicMock(supports_tool_use=True, last_usage=None, last_thinking=None)
    llm.model = "m"
    llm.generate_tool_call = AsyncMock(side_effect=[answer])
    repo = MagicMock()
    repo.record_decision = AsyncMock(return_value=42)
    strategy = BaseStrategy(
        llm,
        repo,
        llm_provider_name="t",
        max_position_pct=0.2,
        daily_loss_limit=0.02,
        max_simultaneous_positions=5,
    )
    strategy.attach_prompt_log(PromptLog(tmp_path, "b"))
    await strategy._run_llm_analysis(
        "the system text",
        "the user text",
        prompt_summary="s",
        validate=lambda raw: raw,
        make_empty=lambda msg: {},
        extract_symbols=lambda p: [],
        count_actions=lambda p: {},
        prompt_version="v@1",
        tool=SUBMIT_DECISIONS_TOOL,
    )
    [path] = tmp_path.rglob("42.json.gz")
    return read(path)


async def test_the_strategy_keeps_what_it_sent(tmp_path: Path) -> None:
    call = MagicMock(args={"decisions": [], "market_outlook": "x"})
    call.name = SUBMIT_DECISIONS_TOOL.name
    kept = await _decide(tmp_path, [call])
    assert (kept["system"], kept["user"], kept["version"]) == (
        "the system text",
        "the user text",
        "v@1",
    )


async def test_a_failed_call_keeps_its_prompt_too(tmp_path: Path) -> None:
    assert (await _decide(tmp_path, TimeoutError()))["user"] == "the user text"
