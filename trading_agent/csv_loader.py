from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np


class CSVMarketDataLoader:
    """Load market data from CSV files with multiple format support."""

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = Path(data_dir) if data_dir else Path("data")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_from_csv(self, csv_path: str) -> pd.DataFrame:
        """Load OHLCV data from CSV file.
        
        Supports multiple CSV formats:
        1. Standard: timestamp, open, high, low, close, volume
        2. Binance-style: Open time, Open, High, Low, Close, Volume, ...
        3. TradingView: Date, Open, High, Low, Close, Volume
        4. Simple: close only
        """
        try:
            df = pd.read_csv(csv_path)
        except FileNotFoundError:
            print(f"File not found: {csv_path}")
            return pd.DataFrame()
        except Exception as e:
            print(f"Error reading CSV: {e}")
            return pd.DataFrame()

        df = self._normalize_columns(df)
        df = self._validate_data(df)
        return df

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to standard format."""
        # Convert to lowercase for matching
        df.columns = df.columns.str.lower().str.strip()

        # Map common column names
        rename_map = {
            "date": "timestamp",
            "time": "timestamp",
            "datetime": "timestamp",
            "open_time": "timestamp",
            "opentime": "timestamp",
            "timestamp": "timestamp",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "vol": "volume",
            "volume": "volume",
        }

        df.rename(columns=rename_map, inplace=True)

        # If only close column, create dummy OHLCV
        if "close" in df.columns and "open" not in df.columns:
            print("Warning: Only 'close' column found. Creating dummy OHLCV...")
            df["open"] = df["close"]
            df["high"] = df["close"]
            df["low"] = df["close"]
            if "volume" not in df.columns:
                df["volume"] = 0

        # Ensure required columns exist
        required = {"open", "high", "low", "close"}
        if not required.issubset(set(df.columns)):
            print(f"Error: Missing required columns. Found: {df.columns.tolist()}")
            return pd.DataFrame()

        # Add timestamp if missing
        if "timestamp" not in df.columns:
            df["timestamp"] = pd.date_range(
                start="2024-01-01", periods=len(df), freq="1h"
            )

        # Convert timestamp to datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        # Add volume if missing
        if "volume" not in df.columns:
            df["volume"] = 1.0

        # Reorder columns
        column_order = ["timestamp", "open", "high", "low", "close", "volume"]
        df = df[[col for col in column_order if col in df.columns]]

        return df

    def _validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean data."""
        if df.empty:
            return df

        # Convert to numeric
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Remove rows with NaN prices
        df = df.dropna(subset=["close"])

        # Remove duplicates
        df = df.drop_duplicates(subset=["timestamp"], keep="first")

        # Sort by timestamp
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Ensure logical price relationships
        df["high"] = df[["open", "high", "close"]].max(axis=1)
        df["low"] = df[["open", "low", "close"]].min(axis=1)

        # Fill missing values
        df["volume"] = df["volume"].fillna(0)
        df["open"] = df["open"].fillna(method="ffill")
        df["high"] = df["high"].fillna(method="ffill")
        df["low"] = df["low"].fillna(method="ffill")

        return df

    def load_multiple_files(self, pattern: str = "*.csv") -> pd.DataFrame:
        """Load and concatenate multiple CSV files.
        
        Args:
            pattern: File pattern to match (e.g., "*.csv", "BTC*.csv")
        
        Returns:
            Combined DataFrame with all data
        """
        files = list(self.data_dir.glob(pattern))
        if not files:
            print(f"No files matching '{pattern}' in {self.data_dir}")
            return pd.DataFrame()

        dfs = []
        for file in sorted(files):
            print(f"Loading {file.name}...")
            df = self.load_from_csv(str(file))
            if not df.empty:
                dfs.append(df)

        if not dfs:
            return pd.DataFrame()

        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp"], keep="first")
        combined = combined.sort_values("timestamp").reset_index(drop=True)
        print(f"Total rows loaded: {len(combined)}")
        return combined

    def load_by_market(self, market: str, timeframe: str = "1h") -> pd.DataFrame:
        """Load data for specific market/timeframe."""
        filename = f"{market.replace('/', '_')}_{timeframe}.csv"
        csv_path = self.data_dir / filename
        return self.load_from_csv(str(csv_path))

    def list_available_files(self) -> list:
        """List all available CSV files."""
        return [f.name for f in self.data_dir.glob("*.csv")]

    def get_data_summary(self, df: pd.DataFrame) -> dict:
        """Get summary statistics for loaded data."""
        if df.empty:
            return {}

        return {
            "rows": len(df),
            "timeframe_start": df["timestamp"].min(),
            "timeframe_end": df["timestamp"].max(),
            "duration_hours": (
                df["timestamp"].max() - df["timestamp"].min()
            ).total_seconds() / 3600,
            "price_min": df["close"].min(),
            "price_max": df["close"].max(),
            "price_start": df["close"].iloc[0],
            "price_end": df["close"].iloc[-1],
            "total_return_pct": (
                (df["close"].iloc[-1] - df["close"].iloc[0])
                / df["close"].iloc[0]
                * 100
            ),
            "volume_total": df["volume"].sum() if "volume" in df.columns else 0,
        }
