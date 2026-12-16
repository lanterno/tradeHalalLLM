"""What became of a buy: one answer for the executor and for what it left behind.

A buy is written to ``trades`` before it is sent, as ``pending``, and sent under
an id made from that row (:func:`buy_order_id`). So whatever happens next -- a lost
reply, a deploy in the middle of the fill poll, a crash -- there is a row for the
monitor to protect, and a name to ask Alpaca about. The executor settles its own
buys; :func:`settle_buys`, on every monitor tick, settles those it could not.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from halal_trader.core.fills import FillResult, confirm_alpaca
from halal_trader.domain.ports import Broker
from halal_trader.domain.status import TradeStatus

logger = logging.getLogger(__name__)

# Longer than the executor takes to settle a buy itself (its fill poll is 90 s).
UNSETTLED_AFTER = timedelta(minutes=3)


def buy_order_id(trade_id: int, submitted_at: datetime) -> str:
    """Our own id for a buy. The time keeps it unique if a restored database
    hands out the same row number again."""
    return f"buy-{trade_id}-{int(submitted_at.timestamp())}"


def status_of(fill: FillResult) -> str:
    """The trade's status for a fill: any share bought is a position, however its
    order ended (``canceled`` and ``rejected`` are read as "never held a share")."""
    if fill.status in (TradeStatus.PENDING, TradeStatus.PARTIALLY_FILLED):
        return fill.status
    if fill.filled_quantity > 0:
        return TradeStatus.FILLED.value
    if fill.status in (TradeStatus.FILLED, "expired"):
        return TradeStatus.CANCELED.value
    return fill.status


async def settle_buys(broker: Broker, repo: Any, trades: Sequence[Any]) -> bool:
    """Ask Alpaca about every buy left without an outcome; True if any was settled.

    An order still working is cancelled (a market buy that has not filled by now
    is no longer the one that was decided) and settled on the next tick.
    """
    settled = False
    for trade in trades:
        if trade.status not in (TradeStatus.PENDING, TradeStatus.PARTIALLY_FILLED):
            continue
        if not trade.submitted_at or datetime.now(UTC) - trade.submitted_at < UNSETTLED_AFTER:
            continue
        try:
            settled |= await _settle(broker, repo, trade)
        except Exception as exc:  # noqa: BLE001 -- asked again on the next tick
            logger.warning("%s: its buy could not be settled yet: %r", trade.symbol, exc)
    return settled


async def _settle(broker: Broker, repo: Any, trade: Any) -> bool:
    if trade.order_id:
        found: dict[str, Any] | None = await broker.get_order_by_id(trade.order_id)
        if not (found and found.get("status")):
            raise RuntimeError(f"order {trade.order_id}: no answer")
    else:
        found = await broker.get_order_by_client_id(buy_order_id(trade.id, trade.submitted_at))
    if found is None:
        await repo.settle_trade(
            trade.id,
            status=TradeStatus.REJECTED.value,
            order_id="",
            filled_at=None,
            filled_price=None,
            filled_quantity=0.0,
        )
        logger.warning("%s: its buy never reached Alpaca", trade.symbol)
        return True
    order = found
    fill = await confirm_alpaca(
        lambda: order, order_id=str(order["id"]), submitted_at=trade.submitted_at, timeout=0.0
    )
    if fill.status in (TradeStatus.PENDING, TradeStatus.PARTIALLY_FILLED):
        await broker.cancel_order(trade.symbol, fill.order_id)
        return False
    await repo.settle_trade(
        trade.id,
        status=status_of(fill),
        order_id=fill.order_id,
        filled_at=fill.filled_at,
        filled_price=fill.filled_price,
        filled_quantity=fill.filled_quantity,
    )
    logger.warning("%s: settled a buy left open: %s", trade.symbol, fill.status)
    return True
