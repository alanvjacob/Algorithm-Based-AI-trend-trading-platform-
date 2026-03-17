"""
TrendSense AI — Market Data Acquisition Module

Fetches historical OHLCV data from Yahoo Finance via yfinance,
with local CSV caching to minimize redundant API calls.
"""
import os
import hashlib
import pandas as pd
import yfinance as yf

from config.settings import DEFAULT_CONFIG, TradingConfig
from utils.logger import get_logger

log = get_logger(__name__)


class DataFetcher:
    """Fetches and caches market data from Yahoo Finance."""

    def __init__(self, config: TradingConfig = None):
        self.config = config or DEFAULT_CONFIG
        os.makedirs(self.config.cache_dir, exist_ok=True)

    def _cache_key(self, ticker: str, start: str, end: str, interval: str) -> str:
        """Generate a deterministic cache filename."""
        raw = f"{ticker}_{start}_{end}_{interval}"
        h = hashlib.md5(raw.encode()).hexdigest()[:10]
        return os.path.join(self.config.cache_dir, f"{ticker}_{h}.csv")

    def fetch(
        self,
        ticker: str = None,
        start: str = None,
        end: str = None,
        interval: str = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a ticker.

        Args:
            ticker: Stock/crypto ticker symbol (e.g., 'AAPL', 'BTC-USD').
            start: Start date string 'YYYY-MM-DD'.
            end: End date string 'YYYY-MM-DD'.
            interval: Data interval ('1d', '1h', '5m', etc.).
            use_cache: Whether to use/save local CSV cache.

        Returns:
            pd.DataFrame with columns: Open, High, Low, Close, Volume
        """
        ticker = ticker or self.config.default_ticker
        start = start or self.config.default_start
        end = end or self.config.default_end
        interval = interval or self.config.interval

        cache_path = self._cache_key(ticker, start, end, interval)

        # ── Check cache ───────────────────────────────────
        if use_cache and os.path.exists(cache_path):
            log.info(f"Loading cached data for {ticker} from {cache_path}")
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return df

        # ── Fetch from Yahoo Finance ─────────────────────
        log.info(f"Downloading {ticker} data: {start} → {end} ({interval})")
        try:
            data = yf.download(
                ticker,
                start=start,
                end=end,
                interval=interval,
                progress=False,
                auto_adjust=True,
            )
        except Exception as e:
            log.error(f"Failed to download data for {ticker}: {e}")
            raise RuntimeError(f"Data fetch failed for {ticker}: {e}") from e

        if data.empty:
            raise ValueError(f"No data returned for {ticker} ({start} to {end})")

        # Flatten multi-level columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Standardize columns
        df = data[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index.name = "Date"
        df.dropna(inplace=True)

        # ── Cache locally ─────────────────────────────────
        if use_cache:
            df.to_csv(cache_path)
            log.info(f"Cached {len(df)} rows → {cache_path}")

        log.info(f"Fetched {len(df)} data points for {ticker}")
        return df
