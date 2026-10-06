import numpy as np
import pandas as pd


class FeatureEngineer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy().reset_index(drop=True)

    def add_technical_features(self) -> pd.DataFrame:
        df = self.df.copy()

        df["return_1h"] = df["close"].pct_change().fillna(0)
        df["return_3h"] = df["close"].pct_change(3).fillna(0)
        df["volatility_5h"] = df["return_1h"].rolling(5).std().fillna(0)
        df["volatility_10h"] = df["return_1h"].rolling(10).std().fillna(0)

        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / (avg_loss.replace(0, np.nan))
        df["rsi_14"] = 100 - (100 / (1 + rs)).fillna(50)

        ema_fast = df["close"].ewm(span=12, adjust=False).mean()
        ema_slow = df["close"].ewm(span=26, adjust=False).mean()
        df["ema_signal"] = ema_fast - ema_slow

        df["atr_14"] = (
            (df["high"] - df["low"]).rolling(14).mean()
            .fillna(method="bfill")
            .fillna(0)
        )

        df["momentum"] = df["close"] - df["close"].shift(5)
        df["sma_short"] = df["close"].rolling(10).mean()
        df["sma_long"] = df["close"].rolling(30).mean()

        return df

    def build_ml_matrix(self) -> pd.DataFrame:
        df = self.add_technical_features()
        target = df["close"].pct_change().shift(-1).fillna(0)
        df["target_next_return"] = target
        return df
