"""
analytics/tearsheet.py
-----------------------
Multi-panel strategy tearsheet.

Panels
------
  Row 0 (full width)  — Equity curves (gross vs net) with train/test split line
  Row 1 (full width)  — Underwater drawdown chart
  Row 2 (full width)  — Z-score time series with position overlay
  Row 3 left          — Rolling hedge ratio (beta) evolution
  Row 3 right         — Daily net PnL distribution histogram
  Row 4 left          — Cumulative cost attribution (trading vs borrow)
  Row 4 right         — Rolling 60-day Sharpe ratio

The tearsheet is saved to results/tearsheet.png and also displayed interactively.
"""
import logging
from typing import Any, Dict, Optional

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Colour palette
_C_GROSS  = "#2196F3"   # Blue  — gross equity
_C_NET    = "#4CAF50"   # Green — net equity
_C_DD     = "#F44336"   # Red   — drawdown fill
_C_SIGNAL = "#FF9800"   # Amber — position overlay
_C_SPLIT  = "#9E9E9E"   # Grey  — train/test split


def plot_tearsheet(
    results: pd.DataFrame,
    metrics_gross: Dict[str, Any],
    metrics_net: Dict[str, Any],
    title: str = "Pair Trading Strategy",
    train_cutoff: Optional[pd.Timestamp] = None,
    save_path: str = "results/tearsheet.png",
) -> None:
    """
    Generate and save the strategy tearsheet.

    Parameters
    ----------
    results       : pd.DataFrame  — output from backtest/engine.py
    metrics_gross : dict          — full-period gross metrics
    metrics_net   : dict          — full-period net metrics
    title         : str
    train_cutoff  : pd.Timestamp or None — vertical line separating IS / OOS
    save_path     : str           — file path for PNG output
    """
    fig = plt.figure(figsize=(16, 22))
    gs = gridspec.GridSpec(5, 2, figure=fig, hspace=0.45, wspace=0.30)

    # ------------------------------------------------------------------ #
    #  Panel 0: Equity Curves                                              #
    # ------------------------------------------------------------------ #
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(results.index, results["equity_gross"], label="Gross", color=_C_GROSS, lw=1.5)
    ax0.plot(results.index, results["equity_net"],   label="Net (after costs)", color=_C_NET, lw=1.5)
    ax0.axhline(1.0, color="black", ls="--", lw=0.6, alpha=0.5)
    _add_split_line(ax0, train_cutoff)
    ax0.set_title("Equity Curves", fontsize=12, fontweight="bold")
    ax0.set_ylabel("Portfolio Value  (start = 1.00)")
    ax0.legend(loc="upper left")
    ax0.grid(True, alpha=0.25)

    # ------------------------------------------------------------------ #
    #  Panel 1: Underwater Drawdown                                        #
    # ------------------------------------------------------------------ #
    ax1 = fig.add_subplot(gs[1, :])
    ax1.fill_between(results.index, results["drawdown_gross"], 0,
                     color=_C_GROSS, alpha=0.35, label="Gross Drawdown")
    ax1.fill_between(results.index, results["drawdown_net"], 0,
                     color=_C_DD, alpha=0.55, label="Net Drawdown")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _add_split_line(ax1, train_cutoff)
    ax1.set_title("Underwater Drawdown", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Drawdown")
    ax1.legend(loc="lower left")
    ax1.grid(True, alpha=0.25)

    # ------------------------------------------------------------------ #
    #  Panel 2: Z-Score + Position Overlay                                 #
    # ------------------------------------------------------------------ #
    ax2 = fig.add_subplot(gs[2, :])
    ax2_r = ax2.twinx()
    ax2.plot(results.index, results["zscore"],
             color="purple", lw=0.9, alpha=0.85, label="Z-Score")
    ax2.axhline(0, color="black", lw=0.5)
    ax2_r.fill_between(results.index, results["raw_position"], 0,
                       color=_C_SIGNAL, alpha=0.35, label="Position Direction")
    _add_split_line(ax2, train_cutoff)
    ax2.set_title("Z-Score and Position", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Z-Score", color="purple")
    ax2_r.set_ylabel("Direction  (+1 / -1)", color=_C_SIGNAL)
    ax2_r.set_ylim(-2, 2)
    ax2.grid(True, alpha=0.25)

    # ------------------------------------------------------------------ #
    #  Panel 3L: Rolling Hedge Ratio                                       #
    # ------------------------------------------------------------------ #
    ax3 = fig.add_subplot(gs[3, 0])
    ax3.plot(results.index, results["beta"], color="teal", lw=1.0)
    _add_split_line(ax3, train_cutoff)
    ax3.set_title("Rolling Hedge Ratio (β)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("β  (OLS estimate)")
    ax3.grid(True, alpha=0.25)

    # ------------------------------------------------------------------ #
    #  Panel 3R: Daily PnL Distribution                                    #
    # ------------------------------------------------------------------ #
    ax4 = fig.add_subplot(gs[3, 1])
    net_pnl = results["net_pnl"].dropna()
    ax4.hist(net_pnl, bins=60, color=_C_NET, edgecolor="white", alpha=0.85)
    ax4.axvline(net_pnl.mean(), color="red", ls="--", lw=1.2,
                label=f"Mean = {net_pnl.mean():.4f}")
    ax4.axvline(0, color="black", ls="-", lw=0.6)
    ax4.set_title("Daily PnL Distribution (Net)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Daily Return")
    ax4.set_ylabel("Frequency")
    ax4.legend()
    ax4.grid(True, alpha=0.25)

    # ------------------------------------------------------------------ #
    #  Panel 4L: Cumulative Cost Attribution                               #
    # ------------------------------------------------------------------ #
    ax5 = fig.add_subplot(gs[4, 0])
    cum_tc = results["trading_cost"].cumsum()
    cum_bc = results["borrow_cost"].cumsum()
    ax5.plot(results.index, cum_tc, color="#E91E63", lw=1.2, label="Cumulative Trading Cost")
    ax5.plot(results.index, cum_bc, color="#FF5722", lw=1.2, label="Cumulative Borrow Cost")
    ax5.plot(results.index, cum_tc + cum_bc, color="black", lw=1.0,
             ls="--", alpha=0.7, label="Total Cost")
    _add_split_line(ax5, train_cutoff)
    ax5.set_title("Cumulative Cost Attribution", fontsize=11, fontweight="bold")
    ax5.set_ylabel("Cumulative Cost (return units)")
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.25)

    # ------------------------------------------------------------------ #
    #  Panel 4R: Rolling 60-Day Sharpe                                     #
    # ------------------------------------------------------------------ #
    ax6 = fig.add_subplot(gs[4, 1])
    W = 60
    roll_mean = results["net_pnl"].rolling(W).mean()
    roll_std  = results["net_pnl"].rolling(W).std().replace(0.0, np.nan)
    roll_sharpe = roll_mean / roll_std * np.sqrt(252)
    ax6.plot(results.index, roll_sharpe, color=_C_NET, lw=1.0)
    ax6.axhline(0.0, color="black", ls="-",  lw=0.6)
    ax6.axhline(1.0, color="gray",  ls=":",  lw=0.8, alpha=0.7, label="Sharpe = 1")
    _add_split_line(ax6, train_cutoff)
    ax6.set_title(f"Rolling {W}-Day Sharpe Ratio (Net)", fontsize=11, fontweight="bold")
    ax6.set_ylabel("Sharpe Ratio")
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.25)

    # ------------------------------------------------------------------ #
    #  Figure-level title with headline stats                              #
    # ------------------------------------------------------------------ #
    fig.suptitle(
        f"{title}\n"
        f"Gross Sharpe: {metrics_gross['sharpe_ratio']:.2f}  |  "
        f"Net Sharpe: {metrics_net['sharpe_ratio']:.2f}  |  "
        f"Net MaxDD: {metrics_net['max_drawdown']:.1%}  |  "
        f"Cost / Gross PnL: {metrics_net['cost_as_pct_gross']:.1%}",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info("Tearsheet saved to %s", save_path)
    plt.show()


# --------------------------------------------------------------------------- #
#  Internal helper                                                             #
# --------------------------------------------------------------------------- #

def _add_split_line(ax: plt.Axes, cutoff: Optional[pd.Timestamp]) -> None:
    """Draw a vertical dashed line marking the train/OOS boundary."""
    if cutoff is not None:
        ax.axvline(cutoff, color=_C_SPLIT, ls="--", lw=1.0, alpha=0.8,
                   label="Train / OOS split")
