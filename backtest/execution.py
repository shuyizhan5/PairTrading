"""
backtest/execution.py
---------------------
Transaction cost model for pair trading strategies.

Cost components
---------------
1. Commission   — broker fee, charged once per leg per trade (one-way).
2. Slippage     — execution slippage (market impact + bid-ask), one-way.
3. Borrow cost  — daily fee for maintaining a short position (the X leg when
                  position = -1, i.e. SHORT_SPREAD).

All costs are expressed in basis points (bps) and converted to decimal returns
before being subtracted from gross PnL.

Cost accounting
---------------
The model is applied to the *lagged* sized position series (the position that
was actually held at the start of each day).  A position change of Δ units
triggers:

    trading_cost = |Δ| * (commission_bps + slippage_bps) * 2 / 10_000

The factor of 2 reflects that both Y and X legs are traded simultaneously.

A short position (sized_position < 0) incurs a daily borrow cost:

    borrow_cost_daily = |position| * (borrow_annual_bps / 252) / 10_000

Note: in a dollar-neutral implementation the borrow would apply to the notional
value of the short leg.  Here positions are unit-normalised, so costs are
expressed as a fraction of the portfolio NAV.
"""
import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CostModel:
    """
    Immutable cost model.  Instantiate once and pass to the backtest engine.

    Parameters
    ----------
    commission_bps          : float  — one-way commission per leg (bps)
    slippage_bps            : float  — one-way slippage per leg (bps)
    borrow_cost_bps_annual  : float  — annual borrow cost for short leg (bps)
    trading_days            : int    — trading days per year
    """
    commission_bps: float = 5.0
    slippage_bps: float = 3.0
    borrow_cost_bps_annual: float = 50.0
    trading_days: int = 252

    # ------------------------------------------------------------------ #
    #  Derived properties                                                  #
    # ------------------------------------------------------------------ #

    @property
    def round_trip_cost_per_unit(self) -> float:
        """
        Total one-way cost per unit of position change (both legs).
        Expressed as a decimal (not bps).
        """
        one_way_per_leg = self.commission_bps + self.slippage_bps
        return one_way_per_leg * 2 / 10_000   # 2 legs

    @property
    def borrow_cost_daily(self) -> float:
        """Daily borrow cost per unit of short position (decimal)."""
        return self.borrow_cost_bps_annual / self.trading_days / 10_000

    # ------------------------------------------------------------------ #
    #  Main cost computation                                               #
    # ------------------------------------------------------------------ #

    def compute_costs(self, position: pd.Series) -> pd.DataFrame:
        """
        Compute daily trading and borrow costs for a given position series.

        Parameters
        ----------
        position : pd.Series
            The *lagged* sized position already applied in the backtest engine
            (i.e., the position held at the start of each day).

        Returns
        -------
        pd.DataFrame with columns:
            trading_cost : cost from changing the position (both legs)
            borrow_cost  : cost from holding a short position overnight
            total_cost   : trading_cost + borrow_cost
        """
        costs = pd.DataFrame(index=position.index)

        # Trading cost: proportional to absolute position change
        pos_change = position.diff().abs().fillna(0.0)
        costs["trading_cost"] = pos_change * self.round_trip_cost_per_unit

        # Borrow cost: charged on the magnitude of short positions
        short_exposure = position.clip(upper=0).abs()   # 0 when flat or long
        costs["borrow_cost"] = short_exposure * self.borrow_cost_daily

        costs["total_cost"] = costs["trading_cost"] + costs["borrow_cost"]

        # Summary logging
        total_tc = costs["trading_cost"].sum()
        total_bc = costs["borrow_cost"].sum()
        logger.info(
            "Cost model | trading_cost=%.6f | borrow_cost=%.6f | total=%.6f",
            total_tc, total_bc, total_tc + total_bc,
        )
        return costs
