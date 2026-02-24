"""
run_backtest.py
---------------
Main entry point for the pair trading strategy backtest.

Usage
-----
    python run_backtest.py                   # Default: PEP/KO, 2013-2019
    python run_backtest.py --stock_a MCD --stock_b YUM --start 2015-01-01 --end 2022-12-31
    python run_backtest.py --entry 1.5 --exit 0.3 --beta_window 126

Run from the project root directory (Project3_PairTrading/).

Pipeline
--------
  1.  Load adjusted closing prices via yfinance
  2.  Split into train (in-sample) / test (out-of-sample) by date
  3.  Run in-sample cointegration, ADF, and half-life diagnostics
  4.  Estimate rolling hedge ratio (no look-ahead bias)
  5.  Construct spread and rolling z-score
  6.  Generate entry/exit signals via state machine
  7.  Scale position size to target annual volatility
  8.  Compute gross PnL, subtract transaction costs → net PnL
  9.  Report full-period and OOS performance metrics
  10. Save tearsheet PNG and results CSV to results/
"""
import argparse
import logging
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ #
#  Logging setup                                                       #
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  Internal imports                                                    #
# ------------------------------------------------------------------ #
from config.strategy_config import StrategyConfig
from data.loader import load_prices
from research.cointegration import (
    compute_spread,
    estimate_half_life,
    estimate_rolling_beta,
    rolling_zscore,
    test_cointegration,
    test_stationarity,
)
from strategy.signal import generate_signals
from strategy.sizing import compute_vol_target_size
from backtest.engine import execute_backtest
from backtest.execution import CostModel
from analytics.performance import compute_metrics, print_metrics
from analytics.tearsheet import plot_tearsheet


# --------------------------------------------------------------------------- #
#  CLI argument parsing                                                        #
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pair Trading Strategy Backtest")
    p.add_argument("--stock_a",     default="PEP",        help="Ticker for leg Y (dependent)")
    p.add_argument("--stock_b",     default="KO",         help="Ticker for leg X (independent)")
    p.add_argument("--start",       default="2013-01-01", help="Start date (YYYY-MM-DD)")
    p.add_argument("--end",         default="2019-12-31", help="End date (YYYY-MM-DD)")
    p.add_argument("--train_ratio", default=0.60, type=float, help="In-sample fraction")
    p.add_argument("--beta_window", default=252,  type=int,   help="Rolling beta window (days)")
    p.add_argument("--zscore_win",  default=60,   type=int,   help="Rolling z-score window (days)")
    p.add_argument("--entry",       default=2.0,  type=float, help="Entry z-score threshold")
    p.add_argument("--exit",        default=0.5,  type=float, help="Exit z-score threshold")
    p.add_argument("--stop",        default=3.5,  type=float, help="Stop-loss z-score threshold")
    p.add_argument("--max_hold",    default=60,   type=int,   help="Max holding days")
    p.add_argument("--target_vol",  default=0.10, type=float, help="Target annual vol")
    p.add_argument("--commission",  default=5.0,  type=float, help="Commission (bps, one-way per leg)")
    p.add_argument("--slippage",    default=3.0,  type=float, help="Slippage (bps, one-way per leg)")
    p.add_argument("--borrow",      default=50.0, type=float, help="Annual borrow cost (bps)")
    return p.parse_args()


# --------------------------------------------------------------------------- #
#  Main pipeline                                                               #
# --------------------------------------------------------------------------- #

def main() -> None:
    args = parse_args()

    # Build config from CLI args
    cfg = StrategyConfig(
        stock_a=args.stock_a,
        stock_b=args.stock_b,
        start_date=args.start,
        end_date=args.end,
        train_ratio=args.train_ratio,
        beta_window=args.beta_window,
        zscore_window=args.zscore_win,
        entry_zscore=args.entry,
        exit_zscore=args.exit,
        stop_zscore=args.stop,
        max_holding_days=args.max_hold,
        target_annual_vol=args.target_vol,
        commission_bps=args.commission,
        slippage_bps=args.slippage,
        borrow_cost_bps_annual=args.borrow,
    )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(cfg.results_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Pair Trading Backtest  |  Run ID: %s", run_id)
    logger.info("Pair      : %s / %s", cfg.stock_a, cfg.stock_b)
    logger.info("Period    : %s → %s", cfg.start_date, cfg.end_date)
    logger.info("Costs     : commission=%.0fbps | slippage=%.0fbps | borrow=%.0fbps/yr",
                cfg.commission_bps, cfg.slippage_bps, cfg.borrow_cost_bps_annual)
    logger.info("=" * 60)

    # ------------------------------------------------------------------ #
    #  Step 1: Data                                                        #
    # ------------------------------------------------------------------ #
    prices = load_prices([cfg.stock_a, cfg.stock_b], cfg.start_date, cfg.end_date)

    Y = prices[cfg.stock_a]
    X = prices[cfg.stock_b]

    # ------------------------------------------------------------------ #
    #  Step 2: Train / Test Split                                          #
    # ------------------------------------------------------------------ #
    n = len(prices)
    split_idx = int(n * cfg.train_ratio)
    train_cutoff = prices.index[split_idx]

    Y_train = Y.iloc[:split_idx]
    X_train = X.iloc[:split_idx]

    logger.info(
        "Train: %s → %s  (%d days) | OOS: %s → %s  (%d days)",
        prices.index[0].date(), train_cutoff.date(), split_idx,
        train_cutoff.date(), prices.index[-1].date(), n - split_idx,
    )

    # ------------------------------------------------------------------ #
    #  Step 3: In-Sample Statistical Diagnostics                          #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print(f"  IN-SAMPLE DIAGNOSTICS  ({cfg.stock_a} / {cfg.stock_b})")
    print("=" * 60)

    coint_pval, is_coint = test_cointegration(
        Y_train, X_train, cfg.coint_pvalue_threshold
    )
    coint_flag = "PASS ✓" if is_coint else "FAIL ✗  (proceed with caution)"
    print(f"  Cointegration p-value : {coint_pval:.4f}  [{coint_flag}]")

    if not is_coint:
        logger.warning(
            "Cointegration test FAILED (p=%.4f). "
            "The pair may not be suitable for spread trading.", coint_pval
        )

    # ------------------------------------------------------------------ #
    #  Step 4: Rolling Hedge Ratio (no look-ahead bias)                   #
    # ------------------------------------------------------------------ #
    logger.info("Estimating rolling beta | window=%d days", cfg.beta_window)
    rolling_beta = estimate_rolling_beta(Y, X, window=cfg.beta_window)

    # ------------------------------------------------------------------ #
    #  Step 5: Spread and Z-Score                                          #
    # ------------------------------------------------------------------ #
    spread = compute_spread(Y, X, rolling_beta)
    zscore = rolling_zscore(spread, window=cfg.zscore_window)

    # Diagnostics on in-sample spread
    spread_train = spread.loc[Y_train.index].dropna()
    adf_pval, is_stationary = test_stationarity(spread_train, name="in-sample spread")
    half_life = estimate_half_life(spread_train)

    adf_flag = "stationary ✓" if is_stationary else "non-stationary ✗"
    print(f"  Spread ADF p-value    : {adf_pval:.4f}  [{adf_flag}]")
    print(f"  Mean-reversion HL     : {half_life:.1f} trading days")
    print("=" * 60 + "\n")

    if half_life > 120:
        logger.warning(
            "Half-life of %.1f days is long (>120). "
            "Mean reversion may be too slow to be profitable after costs.", half_life
        )

    # ------------------------------------------------------------------ #
    #  Step 6: State Machine Signal Generation                            #
    # ------------------------------------------------------------------ #
    logger.info("Generating signals via state machine ...")
    signals_df = generate_signals(
        zscore=zscore,
        entry_zscore=cfg.entry_zscore,
        exit_zscore=cfg.exit_zscore,
        stop_zscore=cfg.stop_zscore,
        max_holding_days=cfg.max_holding_days,
    )

    # ------------------------------------------------------------------ #
    #  Step 7: Volatility-Targeted Position Sizing                        #
    # ------------------------------------------------------------------ #
    logger.info("Sizing positions to %.0f%% annual vol target ...", cfg.target_annual_vol * 100)

    # Spread return: return of long-Y / short-beta*X portfolio
    # rolling_beta is already lag-shifted, so spread_ret is look-ahead free
    ret_y = Y.pct_change()
    ret_x = X.pct_change()
    spread_ret = ret_y - rolling_beta * ret_x

    sized_position = compute_vol_target_size(
        spread_returns=spread_ret,
        position_direction=signals_df["Position"],
        target_annual_vol=cfg.target_annual_vol,
        vol_window=cfg.vol_window,
        trading_days=cfg.trading_days_per_year,
        max_leverage=cfg.max_leverage,
    )

    # ------------------------------------------------------------------ #
    #  Step 8: Backtest Engine                                             #
    # ------------------------------------------------------------------ #
    cost_model = CostModel(
        commission_bps=cfg.commission_bps,
        slippage_bps=cfg.slippage_bps,
        borrow_cost_bps_annual=cfg.borrow_cost_bps_annual,
        trading_days=cfg.trading_days_per_year,
    )

    logger.info("Running backtest ...")
    results = execute_backtest(
        prices=prices,
        rolling_beta=rolling_beta,
        zscore=zscore,
        raw_position=signals_df["Position"],
        sized_position=sized_position,
        cost_model=cost_model,
        stock_a=cfg.stock_a,
        stock_b=cfg.stock_b,
    )

    # ------------------------------------------------------------------ #
    #  Step 9: Performance Metrics                                         #
    # ------------------------------------------------------------------ #
    _zero_cost = pd.Series(0.0, index=results.index)

    metrics_gross = compute_metrics(
        pnl=results["gross_pnl"],
        position=results["position_lagged"],
        cost=_zero_cost,
        gross_pnl=results["gross_pnl"],
        trading_days=cfg.trading_days_per_year,
        risk_free_rate=cfg.risk_free_rate,
    )

    metrics_net = compute_metrics(
        pnl=results["net_pnl"],
        position=results["position_lagged"],
        cost=results["total_cost"],
        gross_pnl=results["gross_pnl"],
        trading_days=cfg.trading_days_per_year,
        risk_free_rate=cfg.risk_free_rate,
    )

    # OOS-only metrics
    oos_results = results[results.index >= train_cutoff]
    metrics_oos = compute_metrics(
        pnl=oos_results["net_pnl"],
        position=oos_results["position_lagged"],
        cost=oos_results["total_cost"],
        gross_pnl=oos_results["gross_pnl"],
        trading_days=cfg.trading_days_per_year,
        risk_free_rate=cfg.risk_free_rate,
    )

    print_metrics(metrics_gross, label=f"FULL PERIOD — GROSS  ({cfg.stock_a}/{cfg.stock_b})")
    print_metrics(metrics_net,   label=f"FULL PERIOD — NET  (after costs)")
    print_metrics(metrics_oos,   label=f"OUT-OF-SAMPLE — NET  ({train_cutoff.date()} onward)")

    # Cost impact summary
    cost_drag_bps = (
        (metrics_gross["annual_return"] - metrics_net["annual_return"]) * 10_000
    )
    logger.info(
        "Cost drag: %.1f bps/year  |  Cost/Gross PnL: %.1f%%",
        cost_drag_bps,
        metrics_net["cost_as_pct_gross"] * 100,
    )

    # ------------------------------------------------------------------ #
    #  Step 10: Tearsheet and Results                                      #
    # ------------------------------------------------------------------ #
    save_path = os.path.join(cfg.results_dir, f"tearsheet_{run_id}.png")
    plot_tearsheet(
        results=results,
        metrics_gross=metrics_gross,
        metrics_net=metrics_net,
        title=f"Pair Trading: {cfg.stock_a} / {cfg.stock_b}  ({cfg.start_date} – {cfg.end_date})",
        train_cutoff=train_cutoff,
        save_path=save_path,
    )

    csv_path = os.path.join(cfg.results_dir, f"backtest_{run_id}.csv")
    results.to_csv(csv_path)
    logger.info("Results saved to %s", csv_path)

    logger.info("Run %s complete.", run_id)


if __name__ == "__main__":
    main()
