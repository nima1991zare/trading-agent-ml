import os
from pathlib import Path
from typing import Optional

import pandas as pd


class DataManager:
    def __init__(self, market: str, timeframe: str, data_dir: Optional[str] = None):
        self.market = market
        self.timeframe = timeframe
        self.data_dir = Path(data_dir) if data_dir else Path("data")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self, csv_path: Optional[str] = None) -> pd.DataFrame:
        if csv_path is None:
            filename = f"{self.market.replace('/', '_')}_{self.timeframe}.csv"
            csv_path = self.data_dir / filename

        if not csv_path.exists():
            csv_path = self.data_dir / "sample_market_data.csv"

        if not csv_path.exists():
            return self._generate_sample_data()

        df = pd.read_csv(csv_path)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        if "close" in df.columns:
            df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def save_data(self, df: pd.DataFrame, csv_path: Optional[str] = None) -> None:
        if csv_path is None:
            filename = f"{self.market.replace('/', '_')}_{self.timeframe}.csv"
            csv_path = self.data_dir / filename
        df.to_csv(csv_path, index=False)

    def _generate_sample_data(self) -> pd.DataFrame:
        import numpy as np

        rows = 500
        rng = np.random.default_rng(42)
        price = 60000.0
        timestamps = pd.date_range(end=pd.Timestamp.utcnow(), periods=rows, freq="1h")
        closes = []

        for i in range(rows):
            drift = 0.0006 * np.sin(i / 20)
            noise = rng.normal(0, 0.008)
            price = price * (1 + drift + noise)
            closes.append(price)

        df = pd.DataFrame({
            "timestamp": timestamps,
            "open": [c * (1 - rng.normal(0, 0.002)) for c in closes],
            "high": [c * (1 + rng.uniform(0.001, 0.01)) for c in closes],
            "low": [c * (1 - rng.uniform(0.001, 0.01)) for c in closes],
            "close": closes,
            "volume": [int(x) for x in rng.uniform(100, 1000, size=rows)],
        })

        return df
