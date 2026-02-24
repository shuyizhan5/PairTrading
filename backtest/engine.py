"""
backtest/engine.py
------------------
Vectorised backtest engine.

Design decisions
----------------
1. Return-based PnL (not mark-to-market dollar PnL).
   The engine works in "return space": spread_ret_t = ret_Y_t - beta_{t-1} * ret_X_t.
   This is the natural unit for a beta-hedged spread portfolio and avoids the
   need to track absolute notional values.

2. No look-ahead bias.
   - Rolling beta is pre-shifted in research/cointegration.py.
   - Position is lagged by 1 day inside the engine (position_{t-1} earns return_t).
   - Costs are applied to the lagged position.

3. Explicit cost deduction.
   The engine delegates cost computation to the CostModel in backtest/execution.py
   and subtracts it from gross PnL to produce net PnL.

4. Rich output.
   The returned DataFrame contains every column needed for analytics and
   tearsheet generation, enabling complete auditability of results.

Output columns
--------------
    ret_y, ret_x          — daily returns of each leg
    beta                  — rolling hedge ratio (already lag-shifted)
    zscore                — z-score of the spread
    spread_ret            — daily return of the spread portfolio
    raw_position          — direction signal from state machine (+1/0/-1)
    sized_position        — vol-scaled position
    position_lagged       — position used to earn today's return (1-day lag)
    gross_pnl             — position_lagged * spread_ret
    trading_cost          — transaction cost (commission + slippage)
    borrow_cost           — daily short borrow cost
    total_cost            — trading_cost + borrow_cost
    net_pnl               — gross_pnl - total_cost
    equity_gross          — cumulative gross return (starts at 1.0)
    equity_net            — cumulative net return (starts at 1.0)
    peak_gross, peak_net  — running maximum equity
    drawdown_gross        — (equity - peak) / peak
    drawdown_net          — (equity - peak) / peak
"""
import logging

import pandas as pd

from backtest.execution import CostModel

logger = logging.getLogger(__name__)


def execute_backtest(
    prices: pd.DataFrame,
    rolling_beta: pd.Series,
    zscore: pd.Series,
    raw_position: pd.Series,
    sized_position: pd.Series,
    cost_model: CostModel,
    stock_a: str,
    stock_b: str,
) -> pd.DataFrame:
    """
    Run the full vectorised backtest and return a rich results DataFrame.

    Parameters
    ----------
    prices         : pd.DataFrame  — adjusted close prices (columns: stock_a, stock_b)
    rolling_beta   : pd.Series     — hedge ratio, already lag-shifted (from cointegration.py)
    zscore         : pd.Series     — rolling z-score of the spread
    raw_position   : pd.Series     — direction signal (+1/0/-1) from signal.py
    sized_position : pd.Series     — vol-scaled position from sizing.py
    cost_model     : CostModel     — transaction cost model
    stock_a        : str           — ticker of the Y (dependent) leg
    stock_b        : str           — ticker of the X (independent) leg

    Returns
    -------
    pd.DataFrame  — results indexed by date; see module docstring for columns.
    """
    # ------------------------------------------------------------------ #
    #  Build aligned returns                                               #
    # ------------------------------------------------------------------ #
    returns = prices.pct_change()
    ret_y = returns[stock_a]
    ret_x = returns[stock_b]

    # Common valid index: all series must have non-NaN values
    valid_idx = (
        zscore.dropna().index
        .intersection(ret_y.dropna().index)
        .intersection(ret_x.dropna().index)
        .intersection(rolling_beta.dropna().index)
        .intersection(sized_position.dropna().index)
    )

    if valid_idx.empty:
        raise ValueError(
            "No overlapping valid observations after aligning all series. "
            "Check that beta_window + zscore_window < total data length."
        )

    df = pd.DataFrame(index=valid_idx)
    df["ret_y"] = ret_y.loc[valid_idx]
    df["ret_x"] = ret_x.loc[valid_idx]
    df["beta"] = rolling_beta.loc[valid_idx]
    df["zscore"] = zscore.loc[valid_idx]
    df["raw_position"] = raw_position.loc[valid_idx]
    df["sized_position"] = sized_position.loc[valid_idx]

    # ------------------------------------------------------------------ #
    #  Spread return: ret_Y - beta * ret_X                                #
    # beta is already lag-shifted, so this is look-ahead free.           #
    # ------------------------------------------------------------------ #
    df["spread_ret"] = df["ret_y"] - df["beta"] * df["ret_x"]

    # ------------------------------------------------------------------ #
    #  Lag position by 1 day                                              #
    # Today's return is earned by yesterday's position.                  #
    # ------------------------------------------------------------------ #
    df["position_lagged"] = df["sized_position"].shift(1).fillna(0.0)

    # ------------------------------------------------------------------ #
    #  PnL computation                                                     #
    # ------------------------------------------------------------------ #
    df["gross_pnl"] = df["position_lagged"] * df["spread_ret"]

    costs = cost_model.compute_costs(df["position_lagged"])
    df["trading_cost"] = costs["trading_cost"]
    df["borrow_cost"] = costs["borrow_cost"]
    df["total_cost"] = costs["total_cost"]

    df["net_pnl"] = df["gross_pnl"] - df["total_cost"]

    # ------------------------------------------------------------------ #
    #  Equity curves and drawdowns                                         #
    # ------------------------------------------------------------------ #
    df["equity_gross"] = (1.0 + df["gross_pnl"]).cumprod()
    df["equity_net"] = (1.0 + df["net_pnl"]).cumprod()

    df["peak_gross"] = df["equity_gross"].cummax()
    df["drawdown_gross"] = (df["equity_gross"] - df["peak_gross"]) / df["peak_gross"]

    df["peak_net"] = df["equity_net"].cummax()
    df["drawdown_net"] = (df["equity_net"] - df["peak_net"]) / df["peak_net"]

    logger.info(
        "Backtest complete | %d trading days | gross_final=%.4f | net_final=%.4f",
        len(df),
        df["equity_gross"].iloc[-1],
        df["equity_net"].iloc[-1],
    )
    return df
