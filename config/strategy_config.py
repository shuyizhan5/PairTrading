"""
strategy_config.py
------------------
Central configuration dataclass for the pair trading strategy.
All parameters are defined here — no magic numbers scattered across the codebase.
Modify this file (or override via CLI args in run_backtest.py) to change strategy behavior.
"""
from dataclasses import dataclass


@dataclass
class StrategyConfig:
    # ------------------------------------------------------------------ #
    #  Universe                                                            #
    # ------------------------------------------------------------------ #
    stock_a: str = "PEP"   # Dependent variable (Y leg)
    stock_b: str = "KO"    # Independent variable (X leg)

    # ------------------------------------------------------------------ #
    #  Date Range & Train/Test Split                                       #
    # ------------------------------------------------------------------ #
    start_date: str = "2013-01-01"
    end_date: str = "2019-12-31"
    train_ratio: float = 0.60          # First 60% is in-sample; remainder is OOS

    # ------------------------------------------------------------------ #
    #  Statistical Model Windows                                           #
    # ------------------------------------------------------------------ #
    beta_window: int = 252             # Rolling OLS window for hedge ratio (1 year)
    zscore_window: int = 60            # Rolling window for z-score normalization

    # ------------------------------------------------------------------ #
    #  Signal Thresholds                                                   #
    # ------------------------------------------------------------------ #
    entry_zscore: float = 2.0          # Open position when |z| exceeds this
    exit_zscore: float = 0.5           # Close position when |z| falls below this
    stop_zscore: float = 3.5           # Stop-loss: exit if spread diverges further
    max_holding_days: int = 60         # Maximum days to hold any position

    # ------------------------------------------------------------------ #
    #  Position Sizing (Volatility Targeting)                              #
    # ------------------------------------------------------------------ #
    target_annual_vol: float = 0.10    # Target 10% annual portfolio volatility
    vol_window: int = 60               # Rolling window for realised vol estimate
    max_leverage: float = 3.0          # Cap on position scalar

    # ------------------------------------------------------------------ #
    #  Transaction Cost Model                                              #
    # ------------------------------------------------------------------ #
    commission_bps: float = 5.0        # One-way commission per leg (bps)
    slippage_bps: float = 3.0          # One-way slippage per leg (bps)
    borrow_cost_bps_annual: float = 50.0  # Annual borrow cost for short leg (bps)

    # ------------------------------------------------------------------ #
    #  Calendar & Risk-Free Rate                                           #
    # ------------------------------------------------------------------ #
    trading_days_per_year: int = 252
    risk_free_rate: float = 0.02       # Annual risk-free rate for Sharpe/Sortino

    # ------------------------------------------------------------------ #
    #  Statistical Thresholds                                              #
    # ------------------------------------------------------------------ #
    coint_pvalue_threshold: float = 0.05

    # ------------------------------------------------------------------ #
    #  Output                                                              #
    # ------------------------------------------------------------------ #
    results_dir: str = "results"
