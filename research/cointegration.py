"""
research/cointegration.py
--------------------------
Statistical modelling layer: hedge ratio estimation, spread construction,
z-score normalisation, cointegration testing, and half-life calculation.

Key design principles
---------------------
1. NO look-ahead bias.  Every function that produces a time series either
   uses only past data at each point in time, or documents clearly that it
   is intended for in-sample diagnostics only.

2. Efficient rolling OLS via closed-form:
       beta_t = Cov_rolling(Y, X) / Var_rolling(X)
   This is mathematically identical to OLS for simple linear regression and
   avoids the O(T * window) loop that a naïve pd.rolling().apply() would use.

3. Separation of concerns:
   - Estimation  : estimate_rolling_beta
   - Construction: compute_spread, rolling_zscore
   - Diagnostics : test_cointegration, test_stationarity, estimate_half_life
"""
import logging
from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.api import OLS, add_constant
from statsmodels.tsa.stattools import adfuller, coint

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Hedge Ratio Estimation                                                      #
# --------------------------------------------------------------------------- #

def estimate_rolling_beta(
    y: pd.Series,
    x: pd.Series,
    window: int,
) -> pd.Series:
    """
    Estimate the hedge ratio (beta) using a rolling OLS window.

    Implementation
    --------------
    For simple linear regression Y ~ alpha + beta * X, the OLS estimator is:

        beta_t = Cov(Y_[t-w:t], X_[t-w:t]) / Var(X_[t-w:t])

    We compute rolling covariance and variance using pandas builtins (O(T)
    per rolling statistic, far faster than a Python loop).

    The resulting series is then **shifted forward by 1 day** so that the beta
    used on day t was estimated from data through day t-1.  This is the
    critical step that eliminates look-ahead bias.

    Parameters
    ----------
    y, x   : pd.Series  — price series (must share the same DatetimeIndex)
    window : int        — look-back window in trading days

    Returns
    -------
    pd.Series
        Rolling beta, shifted by 1.  First `window` values are NaN.
    """
    roll_cov = y.rolling(window=window).cov(x)
    roll_var = x.rolling(window=window).var().replace(0.0, np.nan)  # guard /0
    beta = roll_cov / roll_var

    # CRITICAL: shift ensures today's beta was computed from yesterday's data.
    beta = beta.shift(1)

    n_valid = beta.notna().sum()
    logger.info(
        "Rolling beta | window=%d | valid obs=%d / %d (%.1f%%)",
        window, n_valid, len(beta), 100 * n_valid / len(beta),
    )
    return beta


# --------------------------------------------------------------------------- #
#  Spread Construction                                                         #
# --------------------------------------------------------------------------- #

def compute_spread(
    y: pd.Series,
    x: pd.Series,
    beta: pd.Series,
) -> pd.Series:
    """
    Compute the price-level spread: spread_t = Y_t - beta_t * X_t.

    Because *beta* is already lag-1 shifted, this spread is free of
    look-ahead bias at every time step.
    """
    spread = y - beta * x
    spread.name = "Spread"
    return spread


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    """
    Standardise the spread into a z-score using a rolling mean and std.

    Only historical data (up to and including t-1 via the shift applied to
    beta) enters each z-score observation, so there is no look-ahead bias.

    Parameters
    ----------
    spread : pd.Series
    window : int  — rolling window for mean and standard deviation

    Returns
    -------
    pd.Series  — z-score; first `window-1` values are NaN.
    """
    roll_mean = spread.rolling(window=window).mean()
    roll_std = spread.rolling(window=window).std().replace(0.0, np.nan)
    zscore = (spread - roll_mean) / roll_std
    zscore.name = "ZScore"
    return zscore


# --------------------------------------------------------------------------- #
#  Statistical Diagnostics  (in-sample only)                                  #
# --------------------------------------------------------------------------- #

def test_cointegration(
    y: pd.Series,
    x: pd.Series,
    pvalue_threshold: float = 0.05,
) -> Tuple[float, bool]:
    """
    Engle-Granger two-step cointegration test on the *in-sample* period.

    This is a **diagnostic** function intended for the training window only.
    It uses the full slice passed in, so do NOT pass the full price history.

    Returns
    -------
    (p_value, is_cointegrated)
    """
    score, p_value, _ = coint(y, x)
    is_cointegrated = bool(p_value < pvalue_threshold)

    status = "PASS" if is_cointegrated else "FAIL"
    logger.info(
        "Cointegration test [%s] | score=%.4f | p=%.4f | threshold=%.2f",
        status, score, p_value, pvalue_threshold,
    )
    return p_value, is_cointegrated


def test_stationarity(series: pd.Series, name: str = "series") -> Tuple[float, bool]:
    """
    Augmented Dickey-Fuller test for unit root.

    Returns
    -------
    (p_value, is_stationary)
    """
    clean = series.dropna()
    result = adfuller(clean, autolag="AIC")
    p_value = result[1]
    is_stationary = bool(p_value < 0.05)

    logger.info(
        "ADF test on %s | stat=%.4f | p=%.4f | stationary=%s",
        name, result[0], p_value, is_stationary,
    )
    return p_value, is_stationary


def estimate_half_life(spread: pd.Series) -> float:
    """
    Estimate the mean-reversion half-life of the spread via OLS on AR(1):

        Δspread_t = alpha + kappa * spread_{t-1} + epsilon_t

    Half-life h solves: e^(kappa * h) = 0.5  →  h = -ln(2) / kappa.

    A shorter half-life implies faster mean reversion and is generally
    preferable for a pair trading strategy.  Values above ~120 days should
    prompt reconsideration of the pair.

    Returns
    -------
    float  — estimated half-life in trading days; np.inf if kappa >= 0.
    """
    clean = spread.dropna()
    delta = clean.diff().dropna()
    lag = clean.shift(1).dropna()
    delta, lag = delta.align(lag, join="inner")

    X = add_constant(lag.values)
    model = OLS(delta.values, X).fit()
    kappa = model.params[1]   # Mean-reversion speed; should be negative

    if kappa >= 0:
        logger.warning(
            "Half-life: kappa=%.4f >= 0 — spread does not appear mean-reverting.",
            kappa,
        )
        return np.inf

    half_life = -np.log(2) / kappa
    logger.info("Half-life estimate: %.1f trading days (kappa=%.4f)", half_life, kappa)
    return half_life
