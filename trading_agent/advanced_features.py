import numpy as np
import pandas as pd


class AdvancedFeatureEngineer:
    """Enhanced feature engineering with multiple strategies."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy().reset_index(drop=True)

    def add_technical_features(self) -> pd.DataFrame:
        """Add core technical indicators."""
        df = self.df.copy()

        # Returns and volatility
        df["return_1h"] = df["close"].pct_change().fillna(0)
        df["return_3h"] = df["close"].pct_change(3).fillna(0)
        df["return_4h"] = df["close"].pct_change(4).fillna(0)
        df["volatility_5h"] = df["return_1h"].rolling(5).std().fillna(0)
        df["volatility_10h"] = df["return_1h"].rolling(10).std().fillna(0)
        df["volatility_20h"] = df["return_1h"].rolling(20).std().fillna(0)

        # RSI (Relative Strength Index)
        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / (avg_loss.replace(0, np.nan))
        df["rsi_14"] = 100 - (100 / (1 + rs)).fillna(50)

        # RSI extremes
        df["rsi_oversold"] = (df["rsi_14"] < 30).astype(int)
        df["rsi_overbought"] = (df["rsi_14"] > 70).astype(int)

        # MACD (Moving Average Convergence Divergence)
        ema_fast = df["close"].ewm(span=12, adjust=False).mean()
        ema_slow = df["close"].ewm(span=26, adjust=False).mean()
        df["macd_line"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd_line"].ewm(span=9, adjust=False).mean()
        df["macd_histogram"] = df["macd_line"] - df["macd_signal"]

        # MACD momentum
        df["macd_momentum"] = np.sign(df["macd_histogram"]).fillna(0)
        df["macd_positive"] = (df["macd_histogram"] > 0).astype(int)

        # Bollinger Bands
        sma_20 = df["close"].rolling(20).mean()
        std_20 = df["close"].rolling(20).std()
        df["bb_upper"] = sma_20 + (std_20 * 2)
        df["bb_lower"] = sma_20 - (std_20 * 2)
        df["bb_squeeze"] = std_20 / sma_20  # Bollinger width indicator
        df["bb_position"] = (
            (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
        ).fillna(0.5)  # 0=lower band, 1=upper band, 0.5=middle

        # ATR (Average True Range)
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - df["close"].shift())
        low_close = np.abs(df["low"] - df["close"].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df["atr_14"] = true_range.rolling(14).mean().fillna(0)
        df["atr_ratio"] = df["atr_14"] / df["close"]  # ATR as % of price

        # Momentum indicators
        df["momentum"] = df["close"] - df["close"].shift(5)
        df["momentum_10"] = df["close"] - df["close"].shift(10)
        df["rate_of_change"] = df["close"].pct_change(5).fillna(0)

        # Moving averages (trend)
        df["sma_10"] = df["close"].rolling(10).mean()
        df["sma_20"] = df["close"].rolling(20).mean()
        df["sma_50"] = df["close"].rolling(50).mean()
        df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
        df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()

        # Trend strength
        df["price_above_sma10"] = (df["close"] > df["sma_10"]).astype(int)
        df["price_above_sma20"] = (df["close"] > df["sma_20"]).astype(int)
        df["price_above_sma50"] = (df["close"] > df["sma_50"]).astype(int)
        df["trend_alignment"] = (
            (df["price_above_sma10"] + df["price_above_sma20"] + df["price_above_sma50"]) / 3
        ).fillna(0.5)

        # Volume features (if volume available)
        if "volume" in df.columns:
            df["volume_sma"] = df["volume"].rolling(20).mean().fillna(1)
            df["volume_ratio"] = df["volume"] / df["volume_sma"]
            df["volume_spike"] = (df["volume_ratio"] > 1.5).astype(int)
            df["volume_increased"] = (
                df["volume"] > df["volume"].rolling(10).mean()
            ).astype(int)
        else:
            df["volume_ratio"] = 1.0
            df["volume_spike"] = 0
            df["volume_increased"] = 0

        # Stochastic Oscillator
        low_14 = df["low"].rolling(14).min()
        high_14 = df["high"].rolling(14).max()
        df["stoch_k"] = (
            (df["close"] - low_14) / (high_14 - low_14) * 100
        ).fillna(50)
        df["stoch_d"] = df["stoch_k"].rolling(3).mean().fillna(50)

        # Support/Resistance
        df["resistance_5h"] = df["high"].rolling(5).max()
        df["support_5h"] = df["low"].rolling(5).min()
        df["near_resistance"] = (
            df["close"] > df["resistance_5h"] * 0.98
        ).astype(int)
        df["near_support"] = (df["close"] < df["support_5h"] * 1.02).astype(int)

        return df

    def add_multi_timeframe_features(self) -> pd.DataFrame:
        """Add features from multiple timeframe analysis."""
        df = self.add_technical_features()

        # Trend direction across timeframes
        # Short-term (1-3h trend)
        df["trend_short"] = np.sign(
            df["close"] - df["close"].shift(3)
        ).fillna(0)

        # Medium-term (4-8h trend)
        df["trend_medium"] = np.sign(
            df["close"] - df["close"].shift(8)
        ).fillna(0)

        # Long-term (24h trend)
        df["trend_long"] = np.sign(
            df["close"] - df["close"].shift(24)
        ).fillna(0)

        # Multi-timeframe confluence
        df["trend_confluence"] = (
            (df["trend_short"] + df["trend_medium"] + df["trend_long"]) / 3
        ).fillna(0)

        return df

    def add_reversal_signals(self) -> pd.DataFrame:
        """Add mean reversion and reversal signals."""
        df = self.add_multi_timeframe_features()

        # Bollinger Band reversal (price touches extreme)
        df["bb_touch_upper"] = (
            (df["close"] > df["bb_upper"] * 0.99).astype(int)
        )
        df["bb_touch_lower"] = (
            (df["close"] < df["bb_lower"] * 1.01).astype(int)
        )

        # RSI reversal signals
        df["rsi_reversal_up"] = (
            (df["rsi_14"] < 30) & (df["return_1h"] > 0)
        ).astype(int)
        df["rsi_reversal_down"] = (
            (df["rsi_14"] > 70) & (df["return_1h"] < 0)
        ).astype(int)

        # Price action reversal (wick patterns)
        df["upper_wick"] = df["high"] - df["close"]
        df["lower_wick"] = df["close"] - df["low"]
        df["upper_wick_ratio"] = df["upper_wick"] / (df["high"] - df["low"] + 1e-6)
        df["lower_wick_ratio"] = df["lower_wick"] / (df["high"] - df["low"] + 1e-6)

        return df

    def add_momentum_features(self) -> pd.DataFrame:
        """Add momentum-based features."""
        df = self.add_reversal_signals()

        # Price acceleration
        df["price_accel"] = df["return_1h"] - df["return_1h"].shift(1)
        df["price_accel_5h"] = (
            df["return_1h"].rolling(5).mean() - df["return_1h"].rolling(5).mean().shift(5)
        ).fillna(0)

        # Volume-weighted momentum
        if df["volume_ratio"].max() > 0:
            df["vwap_momentum"] = df["return_1h"] * df["volume_ratio"]
        else:
            df["vwap_momentum"] = 0

        # Squeeze signal (low volatility + price ready to move)
        df["squeeze_signal"] = (
            (df["bb_squeeze"] < df["bb_squeeze"].rolling(20).mean())
            & (df["macd_histogram"].abs() > 0.001)
        ).astype(int)

        return df

    def build_ml_matrix(self) -> pd.DataFrame:
        """Build complete feature matrix with target."""
        df = self.add_momentum_features()

        # Target: predict if price goes UP or DOWN in next hour
        df["target_next_return"] = df["close"].pct_change().shift(-1).fillna(0)
        df["target_next_direction"] = (df["target_next_return"] > 0).astype(int)

        # Also add multi-hour targets for better signal
        df["target_3h_return"] = df["close"].pct_change(3).shift(-1).fillna(0)
        df["target_3h_direction"] = (df["target_3h_return"] > 0).astype(int)

        return df
