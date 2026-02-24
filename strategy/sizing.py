"""
strategy/sizing.py
------------------
Volatility-targeted position sizing.

Why vol-targeting matters
-------------------------
A fixed ±1 position (as in the original PoC) allocates more risk during
high-volatility regimes and less during calm periods — the opposite of what
you want.  Volatility targeting scales position size inversely with
realised spread volatility so the portfolio targets a consistent level of
daily risk regardless of market conditions.

Method
------
    raw_scalar_t = target_annual_vol / (rolling_vol_t * sqrt(252))

Where rolling_vol_t is the realised standard deviation of the spread return
over the last *vol_window* trading days.  The scalar is clamped to
[0, max_leverage] to prevent extreme sizing in low-vol regimes.

The scalar is then multiplied by the direction signal (+1 / 0 / -1) from
the state machine to produce the final sized position.

No look-ahead bias
------------------
The rolling vol at day t uses returns through day t.  The backtest engine
applies a further 1-day lag via position.shift(1), so today's PnL is always
computed using yesterday's sized position, which used vol through day t-1.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_vol_target_size(
    spread_returns: pd.Series,
    position_direction: pd.Series,
    target_annual_vol: float = 0.10,
    vol_window: int = 60,
    trading_days: int = 252,
    max_leverage: float = 3.0,
) -> pd.Series:
    """
    Scale position direction by a volatility-targeting scalar.

    Parameters
    ----------
    spread_returns     : pd.Series  — daily returns of the spread portfolio
                                      (ret_Y - beta * ret_X); no look-ahead
    position_direction : pd.Series  — raw signal (+1 / 0 / -1) from state machine
    target_annual_vol  : float      — desired annual vol of the sized position
    vol_window         : int        — rolling window for realised vol estimate
    trading_days       : int        — trading days per year (typically 252)
    max_leverage       : float      — cap on the position scalar

    Returns
    -------
    pd.Series  — sized position (continuous float, not just ±1)
    """
    # Realised daily vol (annualised)
    daily_vol = spread_returns.rolling(window=vol_window).std()
    annual_vol = daily_vol * np.sqrt(trading_days)
    annual_vol = annual_vol.replace(0.0, np.nan)   # Guard against zero vol

    # Target scalar: how many "units" to trade
    raw_scalar = target_annual_vol / annual_vol
    raw_scalar = raw_scalar.clip(lower=0.0, upper=max_leverage)
    raw_scalar = raw_scalar.fillna(1.0)   # Default 1x when vol history is insufficient

    # Apply direction
    sized = position_direction * raw_scalar

    # Align index (direction and spread_returns may have slightly different NaN patterns)
    sized = sized.reindex(position_direction.index)

    # Diagnostics (only for active positions)
    active_mask = position_direction != 0
    if active_mask.any():
        avg_scalar = raw_scalar[active_mask].mean()
        logger.info(
            "Vol-target sizing | target_vol=%.0f%% | avg_scalar=%.3fx | "
            "max_scalar=%.3fx | active_days=%d",
            target_annual_vol * 100,
            avg_scalar,
            raw_scalar[active_mask].max(),
            active_mask.sum(),
        )

    return sized
