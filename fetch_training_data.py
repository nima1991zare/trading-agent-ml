#!/usr/bin/env python3
"""
Multi-Source Data Fetcher for Trading Agent Training

Fetches historical OHLCV data from multiple sources:
- Nobitex API (public endpoint)
- TradingView (via unofficial API)
- Binance (if available)
- CSV imports
- Local files

Combines and deduplicates data for robust model training.
"""

import requests
import pandas as pd
import time
from datetime import datetime, timedelta
from pathlib import Path
import sys
import json


class MultiSourceDataFetcher:
    """Fetch and combine data from multiple sources."""

    def __init__(self, output_dir: str = "data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data = []

    def fetch_nobitex(self, symbol: str = "btcusdt", limit: int = 1000) -> pd.DataFrame:
        """Fetch data from Nobitex public API."""
        print(f"Fetching {limit} candles from Nobitex for {symbol}...")
        
        url = f"https://api.nobitex.ir/v2/candles/{symbol}"
        params = {
            "timeframe": 60,  # 1h
            "limit": min(limit, 1000),
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            if "candles" not in data or not data["candles"]:
                print("No data returned from Nobitex")
                return pd.DataFrame()

            records = []
            for candle in data["candles"]:
                if len(candle) >= 6:
                    records.append({
                        "timestamp": pd.to_datetime(candle[0], unit="s"),
                        "open": float(candle[1]),
                        "high": float(candle[2]),
                        "low": float(candle[3]),
                        "close": float(candle[4]),
                        "volume": float(candle[5]),
                        "source": "nobitex",
                    })

            df = pd.DataFrame(records)
            print(f"Fetched {len(df)} candles from Nobitex")
            return df

        except Exception as e:
            print(f"Error fetching from Nobitex: {e}")
            return pd.DataFrame()

    def fetch_binance(self, symbol: str = "BTCUSDT", interval: str = "1h", limit: int = 1000) -> pd.DataFrame:
        """Fetch data from Binance API."""
        print(f"Fetching {limit} candles from Binance for {symbol}...")
        
        url = "https://api.binance.com/api/v3/klines"
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": min(limit, 1000),
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            candles = response.json()

            if not candles:
                print("No data returned from Binance")
                return pd.DataFrame()

            records = []
            for candle in candles:
                records.append({
                    "timestamp": pd.to_datetime(candle[0], unit="ms"),
                    "open": float(candle[1]),
                    "high": float(candle[2]),
                    "low": float(candle[3]),
                    "close": float(candle[4]),
                    "volume": float(candle[7]),
                    "source": "binance",
                })

            df = pd.DataFrame(records)
            print(f"Fetched {len(df)} candles from Binance")
            return df

        except Exception as e:
            print(f"Error fetching from Binance: {e}")
            return pd.DataFrame()

    def fetch_tradingview_alternative(self, symbol: str = "BTCUSDT", timeframe: str = "60", limit: int = 1000) -> pd.DataFrame:
        """Fetch from TradingView-like public sources.
        
        Note: TradingView doesn't have a public API. This uses alternative sources.
        """
        print(f"Fetching from alternative source for {symbol}...")
        
        # Try CoinGecko for historical data
        try:
            # CoinGecko has historical data for major pairs
            # Note: Limited historical data available
            coin_id = "bitcoin" if "BTC" in symbol.upper() else "ethereum"
            url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/ohlc"
            params = {
                "vs_currency": "usd",
                "days": 90,
            }
            
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            if not data:
                print("No data from CoinGecko")
                return pd.DataFrame()

            records = []
            for point in data:
                records.append({
                    "timestamp": pd.to_datetime(point[0], unit="ms"),
                    "open": float(point[1]),
                    "high": float(point[2]),
                    "low": float(point[3]),
                    "close": float(point[4]),
                    "volume": 0,  # Not provided
                    "source": "coingecko",
                })

            df = pd.DataFrame(records)
            print(f"Fetched {len(df)} candles from CoinGecko")
            return df

        except Exception as e:
            print(f"Error fetching from alternative source: {e}")
            return pd.DataFrame()

    def load_csv_file(self, csv_path: str) -> pd.DataFrame:
        """Load data from local CSV file."""
        print(f"Loading CSV from {csv_path}...")
        
        try:
            df = pd.read_csv(csv_path)
            
            # Normalize columns
            df.columns = df.columns.str.lower().str.strip()
            
            # Ensure required columns
            if "close" in df.columns:
                if "open" not in df.columns:
                    df["open"] = df["close"]
                if "high" not in df.columns:
                    df["high"] = df["close"]
                if "low" not in df.columns:
                    df["low"] = df["close"]
            
            # Convert timestamp
            for col in ["timestamp", "time", "date", "datetime"]:
                if col in df.columns:
                    df["timestamp"] = pd.to_datetime(df[col])
                    break
            
            if "timestamp" not in df.columns:
                df["timestamp"] = pd.date_range(start="2024-01-01", periods=len(df), freq="1h")
            
            # Add volume if missing
            if "volume" not in df.columns:
                df["volume"] = 0
            
            df["source"] = "csv"
            
            print(f"Loaded {len(df)} rows from CSV")
            return df

        except Exception as e:
            print(f"Error loading CSV: {e}")
            return pd.DataFrame()

    def combine_sources(self, *dataframes) -> pd.DataFrame:
        """Combine multiple dataframes and remove duplicates."""
        if not dataframes or all(df.empty for df in dataframes):
            print("No data to combine")
            return pd.DataFrame()

        # Concatenate all dataframes
        combined = pd.concat(dataframes, ignore_index=True)
        
        # Remove duplicates (keep first occurrence)
        combined = combined.drop_duplicates(subset=["timestamp"], keep="first")
        
        # Sort by timestamp
        combined = combined.sort_values("timestamp").reset_index(drop=True)
        
        print(f"Combined {len(combined)} unique candles from all sources")
        return combined

    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean data."""
        if df.empty:
            return df

        # Convert to numeric
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Remove NaN prices
        df = df.dropna(subset=["close"])

        # Fix high/low relationships
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

        # Fill missing volume
        df["volume"] = df["volume"].fillna(0)

        print(f"Validated {len(df)} candles")
        return df

    def save_combined_data(self, df: pd.DataFrame, filename: str = "training_data.csv"):
        """Save combined data to CSV."""
        if df.empty:
            print("No data to save")
            return

        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df)} candles to {output_path}")

    def fetch_all_sources(self, symbol: str = "btcusdt", limit: int = 5000) -> pd.DataFrame:
        """Fetch from all available sources and combine."""
        dfs = []

        # Fetch from Nobitex
        df_nobitex = self.fetch_nobitex(symbol=symbol, limit=limit)
        if not df_nobitex.empty:
            dfs.append(df_nobitex)
        time.sleep(1)

        # Fetch from Binance (BTC/USDT specific)
        if "btc" in symbol.lower():
            df_binance = self.fetch_binance(symbol="BTCUSDT", limit=limit)
            if not df_binance.empty:
                dfs.append(df_binance)
            time.sleep(1)

        # Fetch from alternative sources
        df_alt = self.fetch_tradingview_alternative(symbol=symbol, limit=limit)
        if not df_alt.empty:
            dfs.append(df_alt)

        # Combine
        combined = self.combine_sources(*dfs)
        combined = self.validate_data(combined)
        
        return combined


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Fetch training data from multiple sources")
    parser.add_argument("--symbol", default="btcusdt", help="Symbol to fetch (e.g., btcusdt, ethusdt)")
    parser.add_argument("--limit", type=int, default=5000, help="Limit per source")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV file to include")
    parser.add_argument("--output", default="training_data.csv", help="Output filename")
    parser.add_argument("--nobitex", action="store_true", help="Fetch from Nobitex only")
    parser.add_argument("--binance", action="store_true", help="Fetch from Binance only")
    parser.add_argument("--combine-all", action="store_true", help="Fetch from all sources (default)")

    args = parser.parse_args()

    fetcher = MultiSourceDataFetcher()

    dfs = []

    if args.nobitex or args.combine_all:
        df = fetcher.fetch_nobitex(symbol=args.symbol, limit=args.limit)
        if not df.empty:
            dfs.append(df)
        time.sleep(1)

    if args.binance or args.combine_all:
        if "btc" in args.symbol.lower():
            df = fetcher.fetch_binance(symbol="BTCUSDT", limit=args.limit)
            if not df.empty:
                dfs.append(df)
            time.sleep(1)

    if args.csv:
        df = fetcher.load_csv_file(args.csv)
        if not df.empty:
            dfs.append(df)

    if not dfs:
        print("No data fetched. Try --combine-all to fetch from all sources.")
        sys.exit(1)

    # Combine and save
    combined = fetcher.combine_sources(*dfs)
    combined = fetcher.validate_data(combined)
    fetcher.save_combined_data(combined, args.output)

    print(f"\nData ready for training: {args.output}")
    print(f"Total candles: {len(combined)}")
    print(f"Date range: {combined['timestamp'].min()} to {combined['timestamp'].max()}")


if __name__ == "__main__":
    main()
