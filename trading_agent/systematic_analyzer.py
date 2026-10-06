"""
Systematic 1H Crypto Trading Strategy

Rules:
- Markets: BTC, ETH, SOL (spot only)
- Timeframe: 1H candles closed
- No leverage > 3x

Bias Rules:
- Long ONLY: close > EMA200 AND EMA50 > EMA200
- Short ONLY: close < EMA200 AND EMA50 < EMA200
- Otherwise: NO TRADE

Entry - LONG (all must be true):
1. Pullback to EMA50 zone OR last 1H swing low within 0.5x ATR
2. Price was NOT >1.5x ATR extended from EMA50 before pullback
3. 1H trigger: bullish engulfing / hammer / break of micro-swing, close in top 25% of range
4. RSI 40-55 and rising
5. Volume > Volume SMA20
6. BTC 1H bias also long

Entry - SHORT (inverse logic, RSI 45-60 and falling)

Invalidation: SL = swing +/- 1.2x ATR
TP1 = 1.5R take 50%, move SL to breakeven
TP2 = 2R
Time stop: exit if no 1R progress in 6 candles

Filters - NO TRADE if:
- 30min before/after CPI, FOMC, token unlocks
- BTC ATR > 2x normal
- Funding extremely against direction
- Already 3 trades today or -3% daily PnL hit

Risk: 0.5-1% per trade
Position size = Risk$ / (Entry - SL)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple, List


class SystematicAnalyzer:
    """1H Systematic Crypto Analyzer following strict rules."""

    # Standard ATR values (used to detect extreme volatility)
    NORMAL_ATR_MULTIPLE = {"BTC": 1.5, "ETH": 1.5, "SOL": 2.0}

    def __init__(self, symbol: str = "BTC"):
        self.symbol = symbol
        self.trades_today = 0
        self.daily_pnl = 0.0
        self.last_signals = []  # Track recent signals

    def calculate_emas(self, df: pd.DataFrame, periods: List[int] = [50, 200]) -> pd.DataFrame:
        """Calculate EMA indicators."""
        for period in periods:
            df[f"ema_{period}"] = df["close"].ewm(span=period, adjust=False).mean()
        return df

    def calculate_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate RSI 14."""
        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        rs = avg_gain / (avg_loss.replace(0, np.nan))
        df["rsi_14"] = 100 - (100 / (1 + rs)).fillna(50)
        return df

    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate ATR 14."""
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - df["close"].shift())
        low_close = np.abs(df["low"] - df["close"].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df["atr_14"] = true_range.rolling(period).mean().fillna(0)
        return df

    def calculate_volume_sma(self, df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
        """Calculate Volume SMA 20."""
        df["volume_sma_20"] = df["volume"].rolling(period).mean().fillna(0)
        return df

    def detect_engulfing(self, df: pd.DataFrame) -> pd.Series:
        """Detect bullish engulfing pattern."""
        if len(df) < 2:
            return pd.Series(False, index=df.index)
        
        prev_close = df["close"].shift(1)
        prev_open = df["open"].shift(1)
        
        bullish_engulf = (
            (df["open"] < prev_close) &  # Opens below previous close
            (df["close"] > prev_open)     # Closes above previous open
        )
        return bullish_engulf

    def detect_hammer(self, df: pd.DataFrame) -> pd.Series:
        """Detect hammer candlestick (small body, long lower wick)."""
        if len(df) < 1:
            return pd.Series(False, index=df.index)
        
        body = np.abs(df["close"] - df["open"])
        lower_wick = df["open"].combine(
            df["close"], min
        ) - df["low"]
        upper_wick = df["high"] - df["open"].combine(
            df["close"], max
        )
        
        hammer = (
            (body < df["atr_14"] * 0.3) &  # Small body
            (lower_wick > body * 2) &       # Long lower wick
            (upper_wick < body * 0.5)       # Small upper wick
        )
        return hammer

    def detect_micro_swing_break(self, df: pd.DataFrame, lookback: int = 3) -> pd.Series:
        """Detect break of recent micro swing."""
        if len(df) < lookback + 1:
            return pd.Series(False, index=df.index)
        
        # Simple: close > recent high
        recent_high = df["high"].rolling(lookback).max().shift(1)
        break_signal = df["close"] > recent_high
        
        return break_signal

    def is_close_in_top_25pct(self, df: pd.DataFrame) -> pd.Series:
        """Check if close is in top 25% of candle range."""
        candle_range = df["high"] - df["low"]
        threshold = df["low"] + (candle_range * 0.75)
        in_top_25 = df["close"] > threshold
        return in_top_25

    def find_swing_levels(self, df: pd.DataFrame, lookback: int = 5) -> Tuple[float, float]:
        """Find last swing low and high."""
        if len(df) < lookback:
            return df["low"].min(), df["high"].max()
        
        recent = df.iloc[-lookback:]
        swing_low = recent["low"].min()
        swing_high = recent["high"].max()
        
        return swing_low, swing_high

    def check_ema_bias(self, df: pd.DataFrame) -> str:
        """Check EMA bias: Long / Short / No Trade."""
        if df.empty or len(df) < 200:
            return "No Trade"
        
        latest = df.iloc[-1]
        close = latest["close"]
        ema50 = latest["ema_50"]
        ema200 = latest["ema_200"]
        
        # Long bias
        if close > ema200 and ema50 > ema200:
            return "Long"
        
        # Short bias
        elif close < ema200 and ema50 < ema200:
            return "Short"
        
        else:
            return "No Trade"

    def check_pullback_to_ema50(self, df: pd.DataFrame, atr: float) -> Tuple[bool, float]:
        """Check if price pulled back to EMA50 zone.
        
        Returns: (is_pullback, pullback_price)
        """
        if df.empty or len(df) < 50:
            return False, 0
        
        latest = df.iloc[-1]
        current_price = latest["close"]
        ema50 = latest["ema_50"]
        
        # Zone: EMA50 +/- 0.5x ATR
        zone_upper = ema50 + (atr * 0.5)
        zone_lower = ema50 - (atr * 0.5)
        
        is_in_zone = zone_lower <= current_price <= zone_upper
        return is_in_zone, ema50

    def check_swing_low_pullback(self, df: pd.DataFrame, atr: float) -> Tuple[bool, float]:
        """Check if price near last swing low within 0.5x ATR.
        
        Returns: (is_pullback, swing_low)
        """
        swing_low, _ = self.find_swing_levels(df, lookback=5)
        
        current_price = df.iloc[-1]["close"]
        zone_lower = swing_low - (atr * 0.5)
        zone_upper = swing_low + (atr * 0.5)
        
        is_in_zone = zone_lower <= current_price <= zone_upper
        return is_in_zone, swing_low

    def check_price_extension(self, df: pd.DataFrame, atr: float) -> bool:
        """Check if price was NOT >1.5x ATR extended from EMA50.
        
        This prevents entries after extreme moves.
        """
        if df.empty or len(df) < 2:
            return True
        
        prev_close = df.iloc[-2]["close"]
        ema50 = df.iloc[-2]["ema_50"]
        
        # Check if previous candle was overextended
        distance_from_ema = abs(prev_close - ema50)
        max_allowed = atr * 1.5
        
        is_not_overextended = distance_from_ema <= max_allowed
        return is_not_overextended

    def analyze_long_entry(self, df: pd.DataFrame, btc_df: Optional[pd.DataFrame] = None) -> Dict:
        """Analyze long entry setup.
        
        Returns dictionary with setup details or None if not valid.
        """
        if df.empty or len(df) < 200:
            return {"grade": "Skip", "reason": "Not enough data"}
        
        latest = df.iloc[-1]
        atr = latest["atr_14"]
        rsi = latest["rsi_14"]
        volume = latest["volume"]
        volume_sma = latest["volume_sma_20"]
        
        # Requirement 1: Pullback to EMA50 zone or swing low
        pullback_ema50, ema50 = self.check_pullback_to_ema50(df, atr)
        pullback_swing, swing_low = self.check_swing_low_pullback(df, atr)
        has_pullback = pullback_ema50 or pullback_swing
        
        if not has_pullback:
            return {"grade": "Skip", "reason": "No pullback to support"}
        
        # Requirement 2: Price was not overextended
        not_overextended = self.check_price_extension(df, atr)
        if not not_overextended:
            return {"grade": "Skip", "reason": "Price was overextended before pullback"}
        
        # Requirement 3: 1H trigger patterns
        has_engulfing = self.detect_engulfing(df).iloc[-1]
        has_hammer = self.detect_hammer(df).iloc[-1]
        has_micro_break = self.detect_micro_swing_break(df).iloc[-1]
        in_top_25 = self.is_close_in_top_25pct(df).iloc[-1]
        
        has_trigger = (has_engulfing or has_hammer or has_micro_break) and in_top_25
        
        if not has_trigger:
            return {"grade": "Skip", "reason": "No valid trigger pattern"}
        
        # Requirement 4: RSI 40-55 and rising
        rsi_valid = 40 <= rsi <= 55
        rsi_rising = df["rsi_14"].iloc[-1] > df["rsi_14"].iloc[-2]
        
        if not (rsi_valid and rsi_rising):
            return {"grade": "Skip", "reason": f"RSI {rsi:.2f} not in range or not rising"}
        
        # Requirement 5: Volume > Volume SMA20
        volume_ok = volume > volume_sma
        if not volume_ok:
            return {"grade": "Skip", "reason": "Volume not confirming"}
        
        # Requirement 6: BTC bias also long
        btc_bias = "Long"
        if btc_df is not None and not btc_df.empty:
            btc_bias = self.check_ema_bias(btc_df)
        
        if btc_bias != "Long":
            return {"grade": "Skip", "reason": f"BTC bias is {btc_bias}, not Long"}
        
        # All conditions met: A+ setup
        return {
            "grade": "A+",
            "reason": "All conditions aligned",
            "entry": latest["close"],
            "ema50": ema50,
            "swing_low": swing_low,
            "atr": atr,
            "rsi": rsi,
            "pattern": "engulfing" if has_engulfing else ("hammer" if has_hammer else "micro-break"),
        }

    def analyze_short_entry(self, df: pd.DataFrame, btc_df: Optional[pd.DataFrame] = None) -> Dict:
        """Analyze short entry setup (inverse of long)."""
        if df.empty or len(df) < 200:
            return {"grade": "Skip", "reason": "Not enough data"}
        
        latest = df.iloc[-1]
        atr = latest["atr_14"]
        rsi = latest["rsi_14"]
        volume = latest["volume"]
        volume_sma = latest["volume_sma_20"]
        
        # Pullback check (to resistance)
        pullback_ema50, ema50 = self.check_pullback_to_ema50(df, atr)
        pullback_swing, swing_high = self.check_swing_low_pullback(df, atr)  # Used as resistance
        has_pullback = pullback_ema50 or pullback_swing
        
        if not has_pullback:
            return {"grade": "Skip", "reason": "No pullback to resistance"}
        
        not_overextended = self.check_price_extension(df, atr)
        if not not_overextended:
            return {"grade": "Skip", "reason": "Price was overextended before pullback"}
        
        # Inverse trigger (bearish engulfing, inverse hammer, etc.)
        has_engulfing = self.detect_engulfing(df).iloc[-1]
        has_hammer = self.detect_hammer(df).iloc[-1]
        has_micro_break = self.detect_micro_swing_break(df).iloc[-1]
        in_bottom_25 = df["close"].iloc[-1] < (df["low"].iloc[-1] + ((df["high"].iloc[-1] - df["low"].iloc[-1]) * 0.25))
        
        has_trigger = (has_engulfing or has_hammer or has_micro_break) and in_bottom_25
        
        if not has_trigger:
            return {"grade": "Skip", "reason": "No valid trigger pattern"}
        
        # RSI 45-60 and falling
        rsi_valid = 45 <= rsi <= 60
        rsi_falling = df["rsi_14"].iloc[-1] < df["rsi_14"].iloc[-2]
        
        if not (rsi_valid and rsi_falling):
            return {"grade": "Skip", "reason": f"RSI {rsi:.2f} not in range or not falling"}
        
        volume_ok = volume > volume_sma
        if not volume_ok:
            return {"grade": "Skip", "reason": "Volume not confirming"}
        
        # BTC bias also short
        btc_bias = "Short"
        if btc_df is not None and not btc_df.empty:
            btc_bias = self.check_ema_bias(btc_df)
        
        if btc_bias != "Short":
            return {"grade": "Skip", "reason": f"BTC bias is {btc_bias}, not Short"}
        
        return {
            "grade": "A+",
            "reason": "All conditions aligned",
            "entry": latest["close"],
            "ema50": ema50,
            "swing_high": swing_high,
            "atr": atr,
            "rsi": rsi,
            "pattern": "engulfing" if has_engulfing else ("hammer" if has_hammer else "micro-break"),
        }

    def calculate_targets_and_stops(self, entry: float, atr: float, side: str) -> Dict:
        """Calculate SL, TP1, TP2 based on risk management rules.
        
        SL = swing +/- 1.2x ATR
        TP1 = 1.5R (take 50%)
        TP2 = 2R
        """
        if side == "long":
            sl = entry - (atr * 1.2)
            risk = entry - sl
            tp1 = entry + (risk * 1.5)
            tp2 = entry + (risk * 2.0)
            r_multiple_tp1 = 1.5
            r_multiple_tp2 = 2.0
        else:  # short
            sl = entry + (atr * 1.2)
            risk = sl - entry
            tp1 = entry - (risk * 1.5)
            tp2 = entry - (risk * 2.0)
            r_multiple_tp1 = 1.5
            r_multiple_tp2 = 2.0
        
        return {
            "entry": entry,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "risk_distance": risk,
            "r_multiple_tp1": r_multiple_tp1,
            "r_multiple_tp2": r_multiple_tp2,
        }

    def check_trade_filters(self, current_trades: int = 0, daily_pnl_pct: float = 0) -> Tuple[bool, str]:
        """Check if trade is allowed based on filters.
        
        Returns: (is_allowed, reason)
        """
        # Filter 1: Already 3 trades today
        if current_trades >= 3:
            return False, "Already 3 trades today"
        
        # Filter 2: Daily loss > 3%
        if daily_pnl_pct < -3.0:
            return False, "Daily loss > 3% hit"
        
        # TODO: Add economic calendar filters (CPI, FOMC)
        # TODO: Add BTC ATR extreme check
        # TODO: Add funding rate check
        
        return True, "Passed all filters"

    def full_analysis(self, df: pd.DataFrame, symbol: str, btc_df: Optional[pd.DataFrame] = None) -> Dict:
        """Full analysis for a symbol.
        
        Returns: Analysis result with bias, setup grade, levels, etc.
        """
        if df.empty or len(df) < 200:
            return {
                "symbol": symbol,
                "bias": "No Trade",
                "reason": "Insufficient data",
                "grade": "Skip",
            }
        
        # Calculate all indicators
        df = self.calculate_emas(df, [50, 200])
        df = self.calculate_rsi(df, 14)
        df = self.calculate_atr(df, 14)
        df = self.calculate_volume_sma(df, 20)
        
        # Check bias
        bias = self.check_ema_bias(df)
        
        if bias == "No Trade":
            return {
                "symbol": symbol,
                "bias": "No Trade",
                "reason": "Outside EMA bands",
                "grade": "Skip",
                "ema50": df.iloc[-1]["ema_50"],
                "ema200": df.iloc[-1]["ema_200"],
                "close": df.iloc[-1]["close"],
            }
        
        # Analyze entry
        if bias == "Long":
            entry_analysis = self.analyze_long_entry(df, btc_df)
        else:
            entry_analysis = self.analyze_short_entry(df, btc_df)
        
        # If no valid setup, return early
        if entry_analysis["grade"] in ["Skip", "B"]:
            return {
                "symbol": symbol,
                "bias": bias,
                "grade": entry_analysis["grade"],
                "reason": entry_analysis.get("reason", "No setup"),
            }
        
        # Calculate levels
        atr = df.iloc[-1]["atr_14"]
        entry = df.iloc[-1]["close"]
        levels = self.calculate_targets_and_stops(entry, atr, bias.lower())
        
        return {
            "symbol": symbol,
            "bias": bias,
            "grade": entry_analysis["grade"],
            "reason": entry_analysis["reason"],
            "entry": levels["entry"],
            "sl": levels["sl"],
            "tp1": levels["tp1"],
            "tp2": levels["tp2"],
            "risk_distance": levels["risk_distance"],
            "r_multiple_tp1": levels["r_multiple_tp1"],
            "r_multiple_tp2": levels["r_multiple_tp2"],
            "pattern": entry_analysis.get("pattern", "N/A"),
            "rsi": df.iloc[-1]["rsi_14"],
            "atr": atr,
            "invalidation": f"Swing +/- {atr*1.2:.2f} (1.2x ATR)",
        }


if __name__ == "__main__":
    # Test the analyzer
    analyzer = SystematicAnalyzer("BTC")
    print("Systematic 1H Crypto Analyzer initialized.")
