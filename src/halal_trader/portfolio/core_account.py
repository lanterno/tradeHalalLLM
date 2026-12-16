"""The broker accounts, and their names in the ledger.

The day-trader's account is ``paper`` on paper (its original ledger name,
kept so its history stays where it is) and ``live`` on real money. The two
are different Alpaca accounts: read as one, a $10 live balance after a
$103,000 paper one is a 99.99% loss. ``trades`` and ``daily_pnl`` carry the
name too, and their repos read only the configured one.

The core portfolio's account name: one per Alpaca environment.

Every table that records the core (``broker_activities``, ``broker_equity``,
``account_snapshots``, ``purification_accruals``, ``zakat_assessments``,
``core_runs``, ``core_orders``) keys it by an account name. Paper and live
are different Alpaca accounts with different money, so they get different
names and their histories never mix: a month of paper rebalances must not
count as the live account's monthly run, and paper dividends are not money
to purify.

* ``core``: the paper account, as the core has always been recorded, so the
  existing paper history stays where it is;
* ``core-live``: the live account, once ``CORE_PAPER=false``.

The trading agent's books are ``agent`` (its own Alpaca paper account, the one
the day-trader used until it went live) and ``agent-twin`` (no account: the
same agent without the research tools, filled by agent/sim.py). Four more pairs
of them run on simulated money alone: one pair's gap can be one lucky pick.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DAY_TRADER = "paper"
DAY_TRADER_LIVE = "live"
DAY_TRADERS = (DAY_TRADER, DAY_TRADER_LIVE)
CORE_PAPER = "core"
CORE_LIVE = "core-live"
CORE_ACCOUNTS = (CORE_PAPER, CORE_LIVE)
AGENT = "agent"
AGENT_TWIN = "agent-twin"
# (with the tools, without them); the first pair is the one that matters most.
AGENT_PAIRS = (
    (AGENT, AGENT_TWIN),
    *((f"{AGENT}-{n}", f"{AGENT_TWIN}-{n}") for n in range(2, 6)),
)
AGENT_BOOKS = tuple(book for pair in AGENT_PAIRS for book in pair)
BROKER_ACCOUNTS = (*DAY_TRADERS, *CORE_ACCOUNTS, AGENT)


def day_trader_account(paper: bool) -> str:
    """The ledger name of the day-trader's account in the configured environment."""
    return DAY_TRADER if paper else DAY_TRADER_LIVE


def configured_day_trader() -> str:
    """:func:`day_trader_account` for this process's settings."""
    from halal_trader.config import get_settings

    return day_trader_account(get_settings().alpaca.paper_trade)


def core_account(paper: bool) -> str:
    """The ledger name of the core's account in the configured environment."""
    return CORE_PAPER if paper else CORE_LIVE


@dataclass(frozen=True, slots=True)
class BrokerAccount:
    name: str  # its ledger name
    label: str  # for people
    api_key: str
    secret_key: str
    paper: bool


def broker_accounts(settings: Any) -> list[BrokerAccount]:
    """The configured accounts: the day-trader's, then the core's and the agent's
    once their keys are set."""
    alpaca, core, agent = settings.alpaca, settings.core, settings.agent
    out = [
        BrokerAccount(
            day_trader_account(alpaca.paper_trade),
            "day-trader",
            alpaca.api_key,
            alpaca.secret_key,
            alpaca.paper_trade,
        )
    ]
    if core.enabled:
        out.append(
            BrokerAccount(
                core_account(core.paper),
                "core",
                core.alpaca_api_key,
                core.alpaca_secret_key,
                core.paper,
            )
        )
    if agent.enabled and agent.alpaca_api_key not in {a.api_key for a in out}:
        out.append(
            BrokerAccount(AGENT, "agent", agent.alpaca_api_key, agent.alpaca_secret_key, True)
        )
    return out
