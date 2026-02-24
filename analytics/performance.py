"""
analytics/performance.py
------------------------
Comprehensive performance metric computation.

Metrics reported
----------------
  Annual Return       — geometric annualisation of mean daily PnL
  Annual Volatility   — annualised standard deviation of daily PnL
  Sharpe Ratio        — (annual_return - rf) / annual_vol; excess over risk-free
  Sortino Ratio       — (annual_return - rf) / downside_vol; penalises only losses
  Calmar Ratio        — annual_return / |max_drawdown|; return per unit of tail risk
  Max Drawdown        — largest peak-to-trough decline in equity
  Max DD Duration     — longest consecutive run of days in drawdown
  Win Rate            — fraction of days with positive PnL
  Annual Turnover     — mean |Δposition| * 252; proxy for trading frequency
  Total Gross PnL     — sum of gross_pnl over the period
  Total Cost          — sum of all transaction and borrow costs
  Cost as % Gross PnL — cost drag relative to gross return generated

Design note: all metrics operate in "return space" (dimensionless daily PnL),
not dollar PnL, so they are directly comparable across different periods.
"""
import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_metrics(
    pnl: pd.Series,
    position: pd.Series,
    cost: pd.Series,
    gross_pnl: pd.Series,
    trading_days: int = 252,
    risk_free_rate: float = 0.02,
) -> Dict[str, Any]:
    """
    Compute a standard suite of strategy performance metrics.

    Parameters
    ----------
    pnl           : pd.Series  — daily net (or gross) PnL series
    position      : pd.Series  — sized position series (for turnover)
    cost          : pd.Series  — daily total cost (0 for gross metrics)
    gross_pnl     : pd.Series  — daily gross PnL (for cost attribution)
    trading_days  : int        — trading days per year
    risk_free_rate: float      — annual risk-free rate

    Returns
    -------
    Dict[str, Any]  — metric name → value
    """
    pnl = pnl.dropna()

    if len(pnl) == 0:
        logger.warning("PnL series is empty — returning NaN metrics.")
        return {k: np.nan for k in _METRIC_KEYS}

    # ------------------------------------------------------------------ #
    #  Return and volatility                                               #
    # ------------------------------------------------------------------ #
    daily_rf = risk_free_rate / trading_days
    mean_daily = pnl.mean()
    std_daily = pnl.std()

    annual_return = (1.0 + mean_daily) ** trading_days - 1.0
    annual_vol = std_daily * np.sqrt(trading_days)

    # ------------------------------------------------------------------ #
    #  Sharpe (excess over risk-free)                                      #
    # ------------------------------------------------------------------ #
    excess_daily = mean_daily - daily_rf
    sharpe = (
        (excess_daily / std_daily) * np.sqrt(trading_days)
        if std_daily > 0 else np.nan
    )

    # ------------------------------------------------------------------ #
    #  Sortino (downside deviation)                                        #
    # ------------------------------------------------------------------ #
    downside = pnl[pnl < daily_rf] - daily_rf   # Excess below risk-free
    downside_std = downside.std()
    sortino = (
        (annual_return - risk_free_rate) / (downside_std * np.sqrt(trading_days))
        if downside_std > 0 else np.nan
    )

    # ------------------------------------------------------------------ #
    #  Drawdown                                                            #
    # ------------------------------------------------------------------ #
    equity = (1.0 + pnl).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_drawdown = drawdown.min()

    # Drawdown duration: longest consecutive run of negative drawdown
    in_dd = (drawdown < 0).astype(int)
    dd_runs = in_dd.groupby((in_dd != in_dd.shift()).cumsum()).cumsum()
    max_dd_duration = int(dd_runs.max()) if len(dd_runs) > 0 else 0

    # ------------------------------------------------------------------ #
    #  Calmar                                                              #
    # ------------------------------------------------------------------ #
    calmar = (
        annual_return / abs(max_drawdown)
        if max_drawdown != 0.0 else np.nan
    )

    # ------------------------------------------------------------------ #
    #  Turnover                                                            #
    # ------------------------------------------------------------------ #
    daily_turnover = position.diff().abs().mean()
    annual_turnover = daily_turnover * trading_days

    # ------------------------------------------------------------------ #
    #  Win rate                                                            #
    # ------------------------------------------------------------------ #
    win_rate = float((pnl > 0).mean())

    # ------------------------------------------------------------------ #
    #  Cost attribution                                                    #
    # ------------------------------------------------------------------ #
    total_gross = float(gross_pnl.sum())
    total_cost = float(cost.sum())
    cost_pct_gross = (
        total_cost / abs(total_gross) if total_gross != 0.0 else np.nan
    )

    return {
        "annual_return": annual_return,
        "annual_vol": annual_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown": max_drawdown,
        "max_dd_duration_days": max_dd_duration,
        "win_rate": win_rate,
        "annual_turnover": annual_turnover,
        "total_gross_pnl": total_gross,
        "total_cost": total_cost,
        "cost_as_pct_gross": cost_pct_gross,
    }


_METRIC_KEYS = [
    "annual_return", "annual_vol", "sharpe_ratio", "sortino_ratio",
    "calmar_ratio", "max_drawdown", "max_dd_duration_days", "win_rate",
    "annual_turnover", "total_gross_pnl", "total_cost", "cost_as_pct_gross",
]


def print_metrics(metrics: Dict[str, Any], label: str = "Strategy") -> None:
    """Pretty-print a metrics dictionary to stdout."""
    _fmt_pct = lambda v: f"{v:>10.2%}" if isinstance(v, float) and not np.isnan(v) else f"{'N/A':>10}"
    _fmt_f2  = lambda v: f"{v:>10.2f}" if isinstance(v, float) and not np.isnan(v) else f"{'N/A':>10}"
    _fmt_i   = lambda v: f"{int(v):>10}" if not np.isnan(float(v)) else f"{'N/A':>10}"

    print(f"\n{'='*52}")
    print(f"  PERFORMANCE METRICS  ——  {label}")
    print(f"{'='*52}")
    print(f"  Annual Return       : {_fmt_pct(metrics['annual_return'])}")
    print(f"  Annual Volatility   : {_fmt_pct(metrics['annual_vol'])}")
    print(f"  Sharpe Ratio        : {_fmt_f2(metrics['sharpe_ratio'])}")
    print(f"  Sortino Ratio       : {_fmt_f2(metrics['sortino_ratio'])}")
    print(f"  Calmar Ratio        : {_fmt_f2(metrics['calmar_ratio'])}")
    print(f"  Max Drawdown        : {_fmt_pct(metrics['max_drawdown'])}")
    print(f"  Max DD Duration     : {_fmt_i(metrics['max_dd_duration_days'])} days")
    print(f"  Win Rate            : {_fmt_pct(metrics['win_rate'])}")
    print(f"  Annual Turnover     : {_fmt_f2(metrics['annual_turnover'])}x")
    print(f"  Total Gross PnL     : {metrics['total_gross_pnl']:>10.4f}")
    print(f"  Total Cost          : {metrics['total_cost']:>10.4f}")
    print(f"  Cost / Gross PnL    : {_fmt_pct(metrics['cost_as_pct_gross'])}")
    print(f"{'='*52}\n")
