#!/usr/bin/env python3
"""
Historical Data Fetcher for Nobitex

Fetches OHLCV candle data from Nobitex public API and saves to CSV.
Supports multiple markets and timeframes.
"""

import requests
import pandas as pd
import time
from datetime import datetime, timedelta
from pathlib import Path
import sys


class NobitexFetcher:
    """Fetch historical OHLCV data from Nobitex API."""

    BASE_URL = "https://api.nobitex.ir"

    # Nobitex timeframe codes
    TIMEFRAME_MAP = {
        "1m": 1,
        "5m": 5,
        "15m": 15,
        "30m": 30,
        "1h": 60,
        "4h": 240,
        "1d": "1d",
    }

    def __init__(self, market: str = "btcusdt", timeframe: str = "1h"):
        self.market = market.lower().replace("/", "")
        self.timeframe = timeframe
        self.tf_code = self.TIMEFRAME_MAP.get(timeframe, 60)

    def fetch_candles(self, limit: int = 1000) -> pd.DataFrame:
        """Fetch OHLCV candles from Nobitex.
        
        Args:
            limit: Number of candles to fetch (max 1000 per request)
        
        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        print(f"Fetching {limit} candles for {self.market} ({self.timeframe})...")
        
        url = f"{self.BASE_URL}/v2/candles/{self.market}"
        params = {
            "timeframe": self.tf_code,
            "limit": min(limit, 1000),
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            if "candles" not in data:
                print(f"Error: No candles in response. Response: {data}")
                return pd.DataFrame()

            candles = data["candles"]
            if not candles:
                print("No candles returned.")
                return pd.DataFrame()

            # Parse candles (format: [timestamp, open, high, low, close, volume])
            records = []
            for candle in candles:
                if len(candle) >= 6:
                    records.append({
                        "timestamp": pd.to_datetime(candle[0], unit="s"),
                        "open": float(candle[1]),
                        "high": float(candle[2]),
                        "low": float(candle[3]),
                        "close": float(candle[4]),
                        "volume": float(candle[5]),
                    })

            df = pd.DataFrame(records)
            df = df.sort_values("timestamp").reset_index(drop=True)
            print(f"Fetched {len(df)} candles")
            return df

        except requests.RequestException as e:
            print(f"Request error: {e}")
            return pd.DataFrame()
        except Exception as e:
            print(f"Error parsing candles: {e}")
            return pd.DataFrame()

    def fetch_multiple_batches(self, total: int = 20000) -> pd.DataFrame:
        """Fetch multiple batches to accumulate data.
        
        Args:
            total: Total number of candles to fetch
        
        Returns:
            Combined DataFrame
        """
        all_dfs = []
        batches = (total + 999) // 1000  # Ceiling division

        for i in range(batches):
            print(f"Fetching batch {i+1}/{batches}...")
            df = self.fetch_candles(limit=1000)
            if df.empty:
                break
            all_dfs.append(df)
            time.sleep(1)  # Rate limiting

        if not all_dfs:
            print("No data fetched.")
            return pd.DataFrame()

        combined = pd.concat(all_dfs, ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp"])
        combined = combined.sort_values("timestamp").reset_index(drop=True)
        print(f"\nTotal candles fetched: {len(combined)}")
        return combined

    def save_to_csv(self, df: pd.DataFrame, output_path: str = None):
        """Save DataFrame to CSV."""
        if df.empty:
            print("DataFrame is empty, nothing to save.")
            return

        if output_path is None:
            output_path = f"data/{self.market}_{self.timeframe}.csv"

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_file, index=False)
        print(f"Saved {len(df)} candles to {output_file}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Fetch historical OHLCV data from Nobitex")
    parser.add_argument("--market", default="btcusdt", help="Market symbol (e.g., btcusdt, ethusdt)")
    parser.add_argument("--timeframe", default="1h", help="Timeframe (1m, 5m, 15m, 30m, 1h, 4h, 1d)")
    parser.add_argument("--limit", type=int, default=20000, help="Number of candles to fetch")
    parser.add_argument("--output", default=None, help="Output CSV path")

    args = parser.parse_args()

    fetcher = NobitexFetcher(market=args.market, timeframe=args.timeframe)
    df = fetcher.fetch_multiple_batches(total=args.limit)
    if not df.empty:
        fetcher.save_to_csv(df, output_path=args.output)
    else:
        print("Failed to fetch data.")
        sys.exit(1)


if __name__ == "__main__":
    main()
