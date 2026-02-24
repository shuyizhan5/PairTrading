"""
strategy/signal.py
------------------
State machine signal generator for the pair trading strategy.

Why a state machine instead of simple threshold logic
-----------------------------------------------------
The original code used vectorised comparisons with ffill(), which creates
several subtle bugs:

  1. Signal churn — a z-score oscillating just above/below the entry threshold
     generates spurious open/close cycles within a single "trade".

  2. No exit memory — ffill propagates the last signal, so the strategy never
     explicitly closes a position; it only changes direction.

  3. No risk controls — max holding period and stop-loss cannot be expressed
     cleanly with pure vectorised logic.

The explicit state machine below tracks four states and their allowed
transitions.  Each trading day is processed sequentially; the current state
plus today's z-score determine whether to exit, hold, or enter.

State transitions
-----------------
  FLAT ──────── z ≤ -entry ────────► LONG_SPREAD
  FLAT ──────── z ≥ +entry ────────► SHORT_SPREAD
  LONG_SPREAD ─ z ≥ -exit  ────────► FLAT   (mean-reversion exit)
  LONG_SPREAD ─ holding ≥ max_hold ► FLAT   (time-based exit)
  LONG_SPREAD ─ z ≤ -stop  ────────► FLAT   (stop-loss: further divergence)
  SHORT_SPREAD ─ z ≤ +exit ────────► FLAT
  SHORT_SPREAD ─ holding ≥ max_hold► FLAT
  SHORT_SPREAD ─ z ≥ +stop ────────► FLAT

Position encoding
-----------------
  +1  →  LONG_SPREAD  (long Y, short X)
  -1  →  SHORT_SPREAD (short Y, long X)
   0  →  FLAT
"""
import logging
from enum import IntEnum
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PositionState(IntEnum):
    SHORT_SPREAD = -1
    FLAT = 0
    LONG_SPREAD = 1


def generate_signals(
    zscore: pd.Series,
    entry_zscore: float = 2.0,
    exit_zscore: float = 0.5,
    stop_zscore: float = 3.5,
    max_holding_days: int = 60,
) -> pd.DataFrame:
    """
    Run the state machine over the z-score series and return a signal DataFrame.

    Parameters
    ----------
    zscore          : pd.Series  — rolling z-score of the spread
    entry_zscore    : float      — |z| threshold to open a position
    exit_zscore     : float      — |z| threshold to close via mean reversion
    stop_zscore     : float      — |z| threshold for stop-loss (further divergence)
    max_holding_days: int        — maximum calendar days to hold before forced exit

    Returns
    -------
    pd.DataFrame with columns:
        Position     : int     — +1 / -1 / 0
        HoldingDays  : int     — days the current position has been open
        ExitReason   : str     — "mean_reversion" | "max_holding" | "stop_loss" | ""
    """
    n = len(zscore)
    positions: List[int] = [0] * n
    holding_days: List[int] = [0] * n
    exit_reasons: List[str] = [""] * n

    state: PositionState = PositionState.FLAT
    current_holding: int = 0
    current_exit_reason: str = ""

    for i, (dt, z) in enumerate(zscore.items()):
        # NaN z-score: hold current state, no new entry
        if np.isnan(z):
            positions[i] = int(state)
            holding_days[i] = current_holding if state != PositionState.FLAT else 0
            exit_reasons[i] = ""
            if state != PositionState.FLAT:
                current_holding += 1
            continue

        current_exit_reason = ""

        # ---------------------------------------------------------------- #
        # Step 1: Check exit conditions for existing positions              #
        # ---------------------------------------------------------------- #
        if state == PositionState.LONG_SPREAD:
            current_holding += 1
            if z >= -exit_zscore:
                current_exit_reason = "mean_reversion"
                state = PositionState.FLAT
                current_holding = 0
            elif current_holding >= max_holding_days:
                current_exit_reason = "max_holding"
                state = PositionState.FLAT
                current_holding = 0
            elif z <= -stop_zscore:
                # Spread diverged further against us (even more negative)
                current_exit_reason = "stop_loss"
                state = PositionState.FLAT
                current_holding = 0

        elif state == PositionState.SHORT_SPREAD:
            current_holding += 1
            if z <= exit_zscore:
                current_exit_reason = "mean_reversion"
                state = PositionState.FLAT
                current_holding = 0
            elif current_holding >= max_holding_days:
                current_exit_reason = "max_holding"
                state = PositionState.FLAT
                current_holding = 0
            elif z >= stop_zscore:
                # Spread diverged further against us (even more positive)
                current_exit_reason = "stop_loss"
                state = PositionState.FLAT
                current_holding = 0

        # ---------------------------------------------------------------- #
        # Step 2: Check entry conditions (only from FLAT)                   #
        # ---------------------------------------------------------------- #
        if state == PositionState.FLAT:
            if z <= -entry_zscore:
                state = PositionState.LONG_SPREAD
                current_holding = 1
            elif z >= entry_zscore:
                state = PositionState.SHORT_SPREAD
                current_holding = 1

        positions[i] = int(state)
        holding_days[i] = current_holding if state != PositionState.FLAT else 0
        exit_reasons[i] = current_exit_reason

    signals = pd.DataFrame(
        {
            "Position": positions,
            "HoldingDays": holding_days,
            "ExitReason": exit_reasons,
        },
        index=zscore.index,
    )

    # Diagnostics
    n_long = (signals["Position"] == 1).sum()
    n_short = (signals["Position"] == -1).sum()
    n_flat = (signals["Position"] == 0).sum()
    mr_exits = (signals["ExitReason"] == "mean_reversion").sum()
    sl_exits = (signals["ExitReason"] == "stop_loss").sum()
    th_exits = (signals["ExitReason"] == "max_holding").sum()

    logger.info(
        "Signals | LONG=%d | SHORT=%d | FLAT=%d days | "
        "Exits: mean_rev=%d, stop_loss=%d, max_hold=%d",
        n_long, n_short, n_flat, mr_exits, sl_exits, th_exits,
    )

    return signals
