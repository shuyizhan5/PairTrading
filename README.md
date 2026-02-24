# Pair Trading Strategy — Quantitative Research Prototype

A statistically grounded, production-oriented implementation of an equity pair trading strategy using cointegration, rolling hedge ratio estimation, state-machine signal generation, volatility-targeted sizing, and explicit transaction cost modelling.

---

## Table of Contents

1. [Overview](#overview)
2. [What Was Fixed from the Original PoC](#what-was-fixed-from-the-original-poc)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Quickstart](#quickstart)
6. [CLI Reference](#cli-reference)
7. [Methodology](#methodology)
8. [Performance Metrics](#performance-metrics)
9. [Known Limitations](#known-limitations)
10. [Upgrade Roadmap](#upgrade-roadmap)

---

## Overview

This project implements a **statistical arbitrage pair trading strategy** between two cointegrated equities (default: PEP / KO). The strategy exploits the mean-reverting nature of a beta-hedged spread:

```
spread_t  =  Y_t  −  β_t · X_t
```

When the spread deviates significantly from its rolling mean (measured in standard deviations), the strategy takes a position expecting reversion. It is **long the spread** when undervalued and **short the spread** when overvalued.

Key characteristics:
- **No look-ahead bias**: rolling hedge ratio estimated from past data only, shifted 1 day forward before use.
- **State machine signals**: explicit position states with stop-loss, time-based exit, and mean-reversion exit.
- **Volatility targeting**: position size scales with realised spread volatility to maintain consistent risk exposure.
- **Explicit cost model**: commission, slippage, and short borrow costs are deducted to produce net PnL.
- **Train / out-of-sample split**: in-sample diagnostics are separated from reported performance.

---

## What Was Fixed from the Original PoC

The original `code.py` was a correct conceptual demonstration but contained several issues that would render its backtest results unreliable for research or production use.

### P0 — Critical Fixes

| Problem in `code.py` | Fix in this version |
|---|---|
| **Look-ahead bias**: full-sample OLS beta used throughout entire backtest | Rolling OLS beta estimated from a trailing window; shifted 1 day forward (`research/cointegration.py`) |
| **No transaction costs**: PnL assumed zero-cost execution | Explicit model: commission + slippage (both legs) + daily short borrow cost (`backtest/execution.py`) |
| **Signal churn / no state machine**: `ffill()` logic with threshold comparisons | Explicit state machine with `FLAT / LONG_SPREAD / SHORT_SPREAD` transitions, stop-loss, and max holding period (`strategy/signal.py`) |
| **Fixed ±1 position**: identical risk regardless of market volatility | Volatility-targeted sizing: position scaled to target 10% annual portfolio vol (`strategy/sizing.py`) |

### P1 — Research Quality Fixes

| Problem | Fix |
|---|---|
| No train/test split: metrics reported on the same data used for model fitting | 60/40 in-sample / out-of-sample split; OOS metrics reported separately |
| Cointegration tested once and ignored | ADF test on spread, half-life estimation, and cointegration p-value logged with warnings |
| No Sortino, Calmar, or drawdown duration | Full metrics suite: Sharpe, Sortino, Calmar, max drawdown, max DD duration, turnover, cost attribution |
| Hard-coded parameters and tickers | All parameters in `StrategyConfig` dataclass; CLI overrides via `argparse` |

### Engineering Fixes

| Problem | Fix |
|---|---|
| Monolithic single-file script | Layered module architecture: `config → data → research → strategy → backtest → analytics` |
| No logging | `logging` with timestamps and levels throughout all modules |
| No run reproducibility | `run_id` timestamp stamped on all output files; parameters logged at run start |
| Results discarded after display | Results saved to `results/backtest_{run_id}.csv` and `results/tearsheet_{run_id}.png` |

---

## Project Structure

```
Project3_PairTrading/
│
├── run_backtest.py            # Main entry point (CLI)
│
├── config/
│   └── strategy_config.py    # Central parameter dataclass
│
├── data/
│   └── loader.py             # Price data loading and validation
│
├── research/
│   └── cointegration.py      # Rolling beta, spread, z-score, ADF, half-life
│
├── strategy/
│   ├── signal.py             # State machine signal generator
│   └── sizing.py             # Volatility-targeted position sizing
│
├── backtest/
│   ├── engine.py             # Vectorised PnL engine (gross and net)
│   └── execution.py          # Transaction cost model
│
├── analytics/
│   ├── performance.py        # Sharpe, Sortino, Calmar, drawdown, turnover
│   └── tearsheet.py          # 5-row, 7-panel tearsheet chart
│
├── results/                  # Auto-created; stores CSV and PNG outputs
│
└── code.py                   # Original PoC (kept for reference)
```

---

## Installation

Python 3.9+ is recommended.

```bash
pip install pandas numpy statsmodels yfinance matplotlib
```

No other dependencies are required.

---

## Quickstart

Run from the `Project3_PairTrading/` directory:

```bash
# Default pair: PEP / KO, 2013–2019
python run_backtest.py

# Custom pair: McDonald's vs Yum! Brands
python run_backtest.py --stock_a MCD --stock_b YUM --start 2015-01-01 --end 2022-12-31

# Tighter entry threshold, lower cost assumption
python run_backtest.py --entry 1.8 --exit 0.3 --commission 3.0 --slippage 2.0
```

Output:
- Console: in-sample diagnostics + three performance tables (gross, net, OOS)
- `results/tearsheet_{run_id}.png`: 7-panel strategy chart
- `results/backtest_{run_id}.csv`: full daily results DataFrame

---

## CLI Reference

| Argument | Default | Description |
|---|---|---|
| `--stock_a` | `PEP` | Dependent leg ticker (Y) |
| `--stock_b` | `KO` | Independent leg ticker (X) |
| `--start` | `2013-01-01` | Backtest start date |
| `--end` | `2019-12-31` | Backtest end date |
| `--train_ratio` | `0.60` | Fraction of data used as in-sample |
| `--beta_window` | `252` | Rolling OLS window for hedge ratio (days) |
| `--zscore_win` | `60` | Rolling window for z-score normalisation (days) |
| `--entry` | `2.0` | Z-score threshold to open a position |
| `--exit` | `0.5` | Z-score threshold to close on mean reversion |
| `--stop` | `3.5` | Z-score threshold for stop-loss exit |
| `--max_hold` | `60` | Maximum days to hold a position |
| `--target_vol` | `0.10` | Target annual portfolio volatility |
| `--commission` | `5.0` | One-way commission per leg (bps) |
| `--slippage` | `3.0` | One-way slippage per leg (bps) |
| `--borrow` | `50.0` | Annual borrow cost for short leg (bps) |

---

## Methodology

### 1. Data

Adjusted closing prices downloaded via `yfinance` (auto-adjusted for corporate actions). A validation layer checks for missing tickers and logs rows dropped due to NaN values.

### 2. Hedge Ratio Estimation

The hedge ratio β is estimated via **rolling OLS**:

```
β_t  =  Cov_{rolling}(Y, X)  /  Var_{rolling}(X)
```

Using a trailing window of `beta_window` (default: 252) trading days. The result is **shifted 1 day forward**, so the β used on day t was estimated from data through day t-1 — eliminating look-ahead bias.

The closed-form rolling covariance/variance approach is used instead of a Python loop, giving O(T) complexity.

### 3. Spread and Z-Score

```
spread_t  =  Y_t  −  β_{t-1} · X_t

z_t  =  (spread_t  −  μ_{rolling,t})  /  σ_{rolling,t}
```

where the rolling mean and standard deviation use the last `zscore_window` (default: 60) days.

### 4. In-Sample Diagnostics

Computed on the training slice only:

- **Engle-Granger cointegration test**: p-value and pass/fail flag
- **ADF test on the spread**: confirms stationarity of the model residual
- **Mean-reversion half-life** (from Ornstein-Uhlenbeck AR(1)):

  ```
  Δspread_t  =  α  +  κ · spread_{t-1}  +  ε_t
  half_life  =  −ln(2) / κ
  ```

  A half-life under 30 days is generally preferable for a daily-frequency strategy after costs.

### 5. Signal Generation — State Machine

The strategy operates a strict three-state machine:

```
FLAT ──── z ≤ −entry ──────────► LONG_SPREAD
FLAT ──── z ≥ +entry ──────────► SHORT_SPREAD

LONG_SPREAD ── z ≥ −exit ──────► FLAT   (mean-reversion exit)
LONG_SPREAD ── holding ≥ max ──► FLAT   (time-based exit)
LONG_SPREAD ── z ≤ −stop ──────► FLAT   (stop-loss: further divergence)

SHORT_SPREAD ─ z ≤ +exit ──────► FLAT
SHORT_SPREAD ─ holding ≥ max ──► FLAT
SHORT_SPREAD ─ z ≥ +stop ──────► FLAT
```

Exit conditions are checked before entry conditions each day, preventing a position from being opened and closed on the same bar.

### 6. Volatility-Targeted Sizing

```
scalar_t  =  clip(target_vol / (σ_{spread,t} · √252),  0,  max_leverage)

sized_position_t  =  direction_t  ×  scalar_t
```

where σ_{spread,t} is the rolling standard deviation of daily spread returns over the last `vol_window` days. This ensures the strategy targets a consistent level of risk across different volatility regimes.

### 7. Transaction Cost Model

Three cost components are applied to the **lagged** position:

| Component | Formula |
|---|---|
| Trading cost | `\|Δposition\| × (commission + slippage) × 2 legs / 10,000` |
| Borrow cost | `\|short_position\| × (borrow_annual / 252) / 10,000` |

Net PnL is computed as:

```
net_pnl_t  =  gross_pnl_t  −  trading_cost_t  −  borrow_cost_t
```

### 8. Performance Reporting

Three separate metric tables are printed:

1. **Full period — Gross**: no cost deduction (upper bound)
2. **Full period — Net**: after all costs
3. **Out-of-sample — Net**: only on data the model never saw during parameter estimation

The gap between gross and net illustrates the cost drag. For a mean-reversion strategy with high turnover, this gap is often the most important number.

---

## Performance Metrics

| Metric | Description |
|---|---|
| Annual Return | Geometric annualisation of mean daily PnL |
| Annual Volatility | σ_daily × √252 |
| Sharpe Ratio | (annual_return − rf) / annual_vol |
| Sortino Ratio | (annual_return − rf) / downside_vol; penalises only negative deviations |
| Calmar Ratio | annual_return / \|max_drawdown\| |
| Max Drawdown | Largest peak-to-trough decline in cumulative equity |
| Max DD Duration | Longest consecutive run of days below prior peak |
| Win Rate | Fraction of days with positive PnL |
| Annual Turnover | Mean \|Δposition\| × 252; proxy for trading frequency |
| Cost / Gross PnL | What fraction of gross return is consumed by costs |

---

## Known Limitations

1. **Data source**: yfinance is suitable for research prototyping but should be replaced with a paid, versioned vendor feed (e.g., Refinitiv, Bloomberg, Polygon) for production use.

2. **Single pair**: the strategy trades one pair at a time. A production implementation would run a universe of pairs, allocate capital across them, and apply portfolio-level risk constraints.

3. **Static parameters**: `beta_window`, `zscore_window`, `entry_zscore`, etc. are fixed for the full backtest. A walk-forward framework (re-estimating parameters on each rolling window) would give a more honest OOS performance estimate.

4. **No event filter**: the strategy does not avoid earnings announcements, large dividends, or other scheduled corporate events that can cause the spread to gap without reverting.

5. **Market microstructure**: the cost model uses fixed bps estimates. Real-world costs are time-varying and depend on trade size, market conditions, and broker relationships.

6. **No regime detection**: the cointegration relationship between any two equities is not guaranteed to be stable. A rolling ADF/cointegration check could disable the strategy during periods when the relationship breaks down.

---

## Upgrade Roadmap

For teams looking to take this to production:

| Priority | Upgrade |
|---|---|
| High | Walk-forward backtest: re-estimate parameters on each rolling window |
| High | Multi-pair universe with cross-pair capital allocation |
| High | Rolling cointegration monitoring to detect regime breaks |
| Medium | Kalman filter for dynamic beta estimation (continuous update vs. rolling OLS) |
| Medium | Earnings / event calendar filter |
| Medium | Sector-neutrality constraints across multi-pair portfolio |
| Low | Integration with a live execution management system (EMS) |
| Low | MLflow / W&B experiment tracking for parameter search |
| Low | Pytest suite for unit, regression, and snapshot tests |
