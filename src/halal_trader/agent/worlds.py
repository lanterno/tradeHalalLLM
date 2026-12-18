"""Which stocks each pair may buy.

The four copied pairs came out alike on their first day: every copied twin bought
what the first twin held, and most copied agents the same few names, so five pairs
were nearer one test than five. Each copied pair is therefore given its own fixed
two-thirds of the halal stocks, drawn by lot; both of its books see and buy only
those, so the agent and its twin still face the same market. The first pair keeps
them all.

A stock's place is a hash of the pair and its ticker: it never changes, a new listing
falls in or out on its own, and a holding stays where it is.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Final

import numpy as np

from halal_trader.agent.panel import Panel

LEFT_OUT: Final = 3  # one stock in three is not in a copied pair's share


def in_world(world: int, symbol: str) -> bool:
    """``world`` is the pair's place in ``AGENT_PAIRS``; 0 is the first pair."""
    if world == 0:
        return True
    digest = hashlib.sha256(f"agent-world-{world}:{symbol.upper()}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % LEFT_OUT != 0


def seen(panel: Panel, world: int) -> Panel:
    """The panel as ``world`` sees it: a stock outside it is never buyable. The prices
    and their features are shared, not copied."""
    if world == 0:
        return panel
    inside = np.array([in_world(world, s) for s in panel.symbols])
    view = replace(panel, halal=panel.halal & inside[:, None])
    view._cache = panel._cache  # features never read the halal flags
    return view
