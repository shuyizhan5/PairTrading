"""
data/loader.py
--------------
Data loading layer.  Abstracts away the vendor (yfinance) from the rest of the
codebase.  Validates schema and calendar alignment so downstream modules can
assume clean, ticker-indexed DataFrames of adjusted closing prices.

Design notes
------------
- Returns a DataFrame with tickers as columns and dates as index (DatetimeIndex).
- Only adjusted closing prices are returned; OHLCV is fetched but discarded here.
- Raises descriptive errors on schema violations so failures are caught early.
- Production upgrade path: swap `_download_yfinance` for a Parquet / Bloomberg
  reader without changing any caller signature.
"""
import logging
from typing import List

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Public API                                                                  #
# --------------------------------------------------------------------------- #

def load_prices(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted closing prices for *tickers* over [start, end].

    Parameters
    ----------
    tickers : list of str
        Ticker symbols, e.g. ["PEP", "KO"].
    start   : str  ISO-format date, e.g. "2013-01-01"
    end     : str  ISO-format date, e.g. "2019-12-31"

    Returns
    -------
    pd.DataFrame
        Shape (T, len(tickers)), DatetimeIndex, columns = tickers.
        All rows with any NaN are dropped and logged.

    Raises
    ------
    ValueError
        If a requested ticker is missing from the download or the data is empty.
    """
    logger.info("Fetching price data | tickers=%s | %s → %s", tickers, start, end)

    raw = _download_yfinance(tickers, start, end)
    prices = _extract_close(raw, tickers)
    prices = _validate_and_clean(prices, tickers)

    logger.info(
        "Price data ready | shape=%s | %s → %s",
        prices.shape,
        prices.index[0].date(),
        prices.index[-1].date(),
    )
    return prices


# --------------------------------------------------------------------------- #
#  Internal helpers                                                            #
# --------------------------------------------------------------------------- #

def _download_yfinance(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """Thin wrapper around yfinance.download with consistent kwargs."""
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,   # Returns adjusted prices in 'Close'
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise ValueError(
            f"yfinance returned an empty DataFrame for tickers={tickers}. "
            "Check your internet connection or ticker symbols."
        )
    return raw


def _extract_close(raw: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """
    Pull the 'Close' (or 'Adj Close') level from potentially multi-level columns.
    yfinance returns MultiIndex columns when downloading multiple tickers.
    """
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0).unique().tolist()
        if "Close" in level0:
            prices = raw["Close"]
        elif "Adj Close" in level0:
            prices = raw["Adj Close"]
        else:
            raise ValueError(
                f"Cannot find 'Close' or 'Adj Close' in MultiIndex columns. "
                f"Available top-level fields: {level0}"
            )
    else:
        # Single-ticker download — yfinance returns flat columns
        if "Close" in raw.columns:
            prices = raw[["Close"]].copy()
            prices.columns = tickers
        elif "Adj Close" in raw.columns:
            prices = raw[["Adj Close"]].copy()
            prices.columns = tickers
        else:
            raise ValueError(
                f"Single-ticker download: cannot find 'Close' or 'Adj Close'. "
                f"Available columns: {raw.columns.tolist()}"
            )

    return prices


def _validate_and_clean(prices: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """Schema checks, NaN handling, and column ordering."""
    # Ensure all requested tickers are present
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise ValueError(
            f"Tickers {missing} not found in downloaded data. "
            f"Available columns: {prices.columns.tolist()}"
        )

    prices = prices[tickers].copy()   # Enforce column order

    # Report and drop NaNs
    n_before = len(prices)
    prices = prices.dropna()
    n_dropped = n_before - len(prices)
    if n_dropped > 0:
        logger.warning("Dropped %d rows containing NaN values.", n_dropped)

    if prices.empty:
        raise ValueError("Price DataFrame is empty after dropping NaN rows.")

    # Basic sanity: prices should be positive
    for ticker in tickers:
        n_nonpos = (prices[ticker] <= 0).sum()
        if n_nonpos > 0:
            logger.warning(
                "Ticker %s has %d non-positive price observations.", ticker, n_nonpos
            )

    return prices
