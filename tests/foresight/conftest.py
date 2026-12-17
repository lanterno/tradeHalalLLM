"""The made-up days of these tests are long past, and a forecast is refused once its
session has opened: the ledger's clock stands before all of them unless a test sets it."""

from __future__ import annotations

from datetime import datetime

import pytest

from halal_trader.foresight import ledger
from halal_trader.market_hours import MARKET_TZ


@pytest.fixture(autouse=True)
def before_the_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger, "now_eastern", lambda: datetime(2000, 1, 3, 20, tzinfo=MARKET_TZ))
