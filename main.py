from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from trading_agent.config_loader import load_config
from trading_agent.data_manager import DataManager
from trading_agent.feature_engineering import FeatureEngineer
from trading_agent.models import SignalModel
from trading_agent.paper_trader import PaperOrder, PaperTrader
from trading_agent.risk_manager import Position, RiskManager
from trading_agent.trade_journal import TradeJournal
from trading_agent.live_trader import LiveTrader


class LocalReasoner:
    """Local decision engine for trade signals."""

    def __init__(self, confidence_threshold: float = 0.55):
        self.confidence_threshold = confidence_threshold

    def decide(self, signal: str, confidence: float) -> str:
        """Decide whether to act on the signal."""
        if confidence < self.confidence_threshold:
            return "hold"
        return signal if signal in {"buy", "sell"} else "hold"


class TradingAgent:
    """Local ML-driven crypto trading agent.
    
    Rules:
    - Open position when ML signal says buy/sell (and no position is open)
    - Close position when:
      1. Take-profit is hit (target reached) -> WIN
      2. Stop-loss is hit (risk limit breached) -> LOSS  
      3. 8 hours have passed without hitting target -> Expire (close at market)
    """

    def __init__(self, config_path: str, mode: str, market: str, timeframe: str):
        self.config = load_config(config_path)
        self.mode = mode
        self.market = market or self.config.market_symbol
        self.timeframe = timeframe or self.config.timeframe
        
        self.data_manager = DataManager(self.market, self.timeframe)
        self.risk_manager = RiskManager(
            max_position_hours=self.config.max_position_hours,
            max_position_pct_of_capital=self.config.max_position_pct_of_capital,
            stop_loss_pct=self.config.stop_loss_pct,
            take_profit_pct=self.config.take_profit_pct,
            max_daily_loss_pct=self.config.max_daily_loss_pct,
        )
        self.journal = TradeJournal(self.config.journal_db_path)
        self.paper_trader = PaperTrader(
            initial_capital=10000.0,
            slippage_pct=self.config.slippage_pct,
        )
        self.local_reasoner = LocalReasoner(self.config.confidence_threshold)
        self.signal_model = SignalModel(use_xgboost=self.config.use_xgboost)
        self.live_trader = LiveTrader(
            self.config.base_url,
            test_mode=self.config.test_mode,
        )
        
        self.open_position: Optional[Position] = None
        self.trade_count = 0

    def _prepare_feature_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for ML model."""
        engineered = FeatureEngineer(df).build_ml_matrix()
        return engineered.dropna().reset_index(drop=True)

    def _train_signal_model(self, df: pd.DataFrame):
        """Train ML model on historical data."""
        if df.empty or len(df) < 30:
            return

        feature_columns = [
            "return_1h",
            "return_3h",
            "volatility_5h",
            "volatility_10h",
            "rsi_14",
            "ema_signal",
            "atr_14",
            "momentum",
            "sma_short",
            "sma_long",
        ]
        
        feature_df = df[feature_columns].copy()
        labels = (df["target_next_return"] > 0).astype(int)
        self.signal_model.fit(feature_df, labels)
        print(f"Model trained on {len(df)} samples")

    def _get_current_signal(self, df: pd.DataFrame) -> tuple[str, float]:
        """Generate signal from latest candle."""
        if df.empty:
            return "hold", 0.5
        
        latest = df.iloc[-1]
        signal_columns = [
            "return_1h",
            "return_3h",
            "volatility_5h",
            "volatility_10h",
            "rsi_14",
            "ema_signal",
            "atr_14",
            "momentum",
            "sma_short",
            "sma_long",
        ]
        
        sample = pd.DataFrame([latest[signal_columns]])
        direction = self.signal_model.predict_direction(sample)
        score = self.signal_model.predict_proba(sample)
        return direction, float(score)

    def _open_position(self, signal: str, current_price: float, now: datetime) -> Optional[Position]:
        """Open a new position if signal is valid."""
        if signal not in {"buy", "sell"}:
            return None

        if self.open_position is not None:
            return self.open_position

        size = self.risk_manager.position_size(self.paper_trader.cash, current_price)
        if size <= 0:
            print("Not enough cash to open position")
            return None

        side = signal
        order = PaperOrder(
            market=self.market,
            side=side,
            size=size,
            price=current_price,
            timestamp=now,
            strategy="ml_signal",
        )

        try:
            result = self.paper_trader.open_position(order)
            entry_price = float(result["entry_price"])
            stop = self.risk_manager.compute_stop_loss(entry_price, side)
            take = self.risk_manager.compute_take_profit(entry_price, side)
            max_close_time = self.risk_manager.max_hold_deadline(now)

            position = Position(
                side=side,
                entry_price=entry_price,
                size=size,
                opened_at=now,
                stop_loss=stop,
                take_profit=take,
                max_hold_until=max_close_time,
            )

            self.open_position = position
            print(f"\n✓ OPENED {side.upper()} at {entry_price:.4f}")
            print(f"  Stop-Loss: {stop:.4f} | Take-Profit: {take:.4f}")
            print(f"  Max hold until: {max_close_time.strftime('%Y-%m-%d %H:%M:%S')} (8h window)")
            print(f"  Size: {size:.6f}\n")
            return position
        except ValueError as e:
            print(f"Failed to open position: {e}")
            return None

    def _close_position(self, position: Position, current_price: float, close_reason: str, now: datetime):
        """Close the current position."""
        if self.open_position is None or self.paper_trader.position is None:
            return

        try:
            closing = self.paper_trader.close_position(current_price, now)
            pnl = closing["pnl"]
            pnl_pct = (pnl / (position.entry_price * position.size)) * 100 if position.entry_price * position.size > 0 else 0

            self.journal.log_trade(
                market=self.market,
                side=position.side,
                entry_price=position.entry_price,
                exit_price=current_price,
                size=position.size,
                pnl=pnl,
                strategy="ml_signal",
                notes=close_reason,
            )
            
            self.trade_count += 1
            self.open_position = None
            
            status = "✓ WIN" if pnl > 0 else "✗ LOSS" if pnl < 0 else "= BREAKEVEN"
            print(f"\n{status} CLOSED {position.side.upper()} at {current_price:.4f}")
            print(f"  Entry: {position.entry_price:.4f} | Exit: {current_price:.4f}")
            print(f"  P&L: {pnl:.4f} ({pnl_pct:.2f}%)")
            print(f"  Reason: {close_reason}\n")
        except ValueError as e:
            print(f"Failed to close position: {e}")

    def _check_position_exit(self, position: Position, current_price: float, now: datetime) -> bool:
        """Check if position should be closed.
        
        Returns True if position was closed.
        """
        if position is None:
            return False

        if position.side == "buy" and current_price >= position.take_profit:
            self._close_position(position, current_price, "TAKE-PROFIT HIT", now)
            return True
        elif position.side == "sell" and current_price <= position.take_profit:
            self._close_position(position, current_price, "TAKE-PROFIT HIT", now)
            return True

        if position.side == "buy" and current_price <= position.stop_loss:
            self._close_position(position, current_price, "STOP-LOSS HIT", now)
            return True
        elif position.side == "sell" and current_price >= position.stop_loss:
            self._close_position(position, current_price, "STOP-LOSS HIT", now)
            return True

        time_held = now - position.opened_at
        if time_held >= timedelta(hours=self.config.max_position_hours):
            self._close_position(position, current_price, f"8H TIMEOUT (no TP hit after {time_held.total_seconds()/3600:.1f}h)", now)
            return True

        return False

    def _normalize_symbol(self, symbol: str) -> str:
        normalized = str(symbol).strip().upper().replace(" ", "")
        if "/" not in normalized:
            if normalized.endswith("USDT"):
                return normalized[:-4] + "/USDT"
            return normalized + "/USDT"
        return normalized

    def _resolve_symbols(self, symbols: Optional[str | list[str]] = None) -> list[str]:
        if symbols is None:
            if self.mode == "paper" and self.config.paper_watchlist:
                chosen = self.config.paper_watchlist
            else:
                chosen = [self.market]
        elif isinstance(symbols, str):
            chosen = [p.strip() for p in symbols.split(",") if p.strip()]
        else:
            chosen = list(symbols)

        return [self._normalize_symbol(symbol) for symbol in chosen if str(symbol).strip()]

    def _run_market_cycle(self, market: str, use_csv: bool = False, csv_path: Optional[str] = None):
        self.market = self._normalize_symbol(market)
        self.data_manager = DataManager(self.market, self.timeframe)

        df = self.data_manager.load_data(csv_path)
        df = self._prepare_feature_frame(df)
        self._train_signal_model(df)

        if df.empty:
            print(f"No data available for {self.market}")
            return

        current_price = float(df.iloc[-1]["close"])
        current_time = datetime.utcnow()

        signal, confidence = self._get_current_signal(df)
        action = self.local_reasoner.decide(signal, confidence)

        print(f"\n{'='*60}")
        print(f"Market: {self.market} | Timeframe: {self.timeframe}")
        print(f"Current price: {current_price:.4f}")
        print(f"Signal: {signal.upper()} (confidence: {confidence:.2%})")
        print(f"Action: {action.upper()}")
        print(f"Mode: {self.mode.upper()}")
        print(f"{'='*60}\n")

        if self.mode == "paper":
            self._run_paper_mode(current_price, action, current_time)
        elif self.mode == "live":
            self._run_live_mode(current_price, action, current_time)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

    def run_loop(self, use_csv: bool = False, csv_path: Optional[str] = None, symbols: Optional[str | list[str]] = None, scan_interval_minutes: int = 5):
        """Main trading loop. In paper mode, if a watchlist is provided or configured,
        it scans each market repeatedly every N minutes.
        """
        resolved_symbols = self._resolve_symbols(symbols)

        if self.mode == "paper" and len(resolved_symbols) > 1:
            while True:
                for market in resolved_symbols:
                    self._run_market_cycle(market, use_csv=use_csv, csv_path=csv_path)
                print(f"\n[SCAN] Waiting {scan_interval_minutes} minutes before next asset check.\n")
                time.sleep(max(1, scan_interval_minutes) * 60)
            
        self._run_market_cycle(resolved_symbols[0], use_csv=use_csv, csv_path=csv_path)

    def _run_paper_mode(self, current_price: float, action: str, now: datetime):
        """Paper trading mode."""
        if self.open_position is not None:
            self._check_position_exit(self.open_position, current_price, now)

        if self.open_position is None and action in {"buy", "sell"}:
            self._open_position(action, current_price, now)
        elif self.open_position is None and action == "hold":
            print("No position open and no signal to enter.")

    def _run_live_mode(self, current_price: float, action: str, now: datetime):
        """Live trading mode (stub)."""
        print(f"[LIVE MODE] Received action: {action}")
        print(f"[LIVE MODE] Current price: {current_price:.4f}")

        if self.open_position is not None:
            self._check_position_exit(self.open_position, current_price, now)

        if self.open_position is None and action in {"buy", "sell"}:
            print(f"[LIVE MODE] Would open {action} position (requires real exchange integration)")

        print("[LIVE MODE] Live trading is not yet implemented. Use paper mode to test.")


path="trading_agent/advanced_agent.py","content":"from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from trading_agent.config_loader import load_config
from trading_agent.csv_loader import CSVMarketDataLoader
from trading_agent.data_manager import DataManager
from trading_agent.advanced_features import AdvancedFeatureEngineer
from trading_agent.ensemble_model import EnsembleSignalModel
from trading_agent.paper_trader import PaperOrder, PaperTrader
from trading_agent.risk_manager import Position, RiskManager
from trading_agent.trade_journal import TradeJournal
from trading_agent.live_trader import LiveTrader


class LocalReasoner:
    """Local decision engine for trade signals."""

    def __init__(self, confidence_threshold: float = 0.55):
        self.confidence_threshold = confidence_threshold

    def decide(self, signal: str, confidence: float) -> str:
        """Decide whether to act on the signal."""
        if confidence < self.confidence_threshold:
            return "hold"
        return signal if signal in {"buy", "sell"} else "hold"


class AdvancedTradingAgent:
    """Advanced ML-driven crypto trading agent.
    
    Features:
    - Ensemble ML model (XGBoost + Random Forest + Logistic Regression)
    - Advanced technical indicators
    - Multi-timeframe analysis
    - CSV data loader support
    - No forced close (only TP, SL, or 8h timeout)
    """

    def __init__(self, config_path: str, mode: str, market: str, timeframe: str):
        self.config = load_config(config_path)
        self.mode = mode
        self.market = market or self.config.market_symbol
        self.timeframe = timeframe or self.config.timeframe
        
        self.csv_loader = CSVMarketDataLoader()
        self.data_manager = DataManager(self.market, self.timeframe)
        self.risk_manager = RiskManager(
            max_position_hours=self.config.max_position_hours,
            max_position_pct_of_capital=self.config.max_position_pct_of_capital,
            stop_loss_pct=self.config.stop_loss_pct,
            take_profit_pct=self.config.take_profit_pct,
            max_daily_loss_pct=self.config.max_daily_loss_pct,
        )
        self.journal = TradeJournal(self.config.journal_db_path)
        self.paper_trader = PaperTrader(
            initial_capital=10000.0,
            slippage_pct=self.config.slippage_pct,
        )
        self.local_reasoner = LocalReasoner(self.config.confidence_threshold)
        self.signal_model = EnsembleSignalModel(use_xgboost=self.config.use_xgboost)
        self.live_trader = LiveTrader(
            self.config.base_url,
            test_mode=self.config.test_mode,
        )
        
        self.open_position: Optional[Position] = None
        self.trade_count = 0

    def load_data(self, csv_path: Optional[str] = None, use_csv: bool = False) -> pd.DataFrame:
        """Load market data from CSV or API."""
        if use_csv or csv_path:
            if csv_path is None:
                csv_path = self.csv_loader.load_by_market(self.market, self.timeframe)
            else:
                csv_path = self.csv_loader.load_from_csv(csv_path)
            if not csv_path.empty:
                print(f"Loaded {len(csv_path)} candles from CSV")
                summary = self.csv_loader.get_data_summary(csv_path)
                print(f"Data summary: {summary}")
                return csv_path
        
        df = self.data_manager.load_data()
        return df

    def _prepare_feature_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare advanced features for ML model."""
        engineered = AdvancedFeatureEngineer(df).build_ml_matrix()
        return engineered.dropna().reset_index(drop=True)

    def _train_signal_model(self, df: pd.DataFrame):
        """Train ensemble ML model."""
        if df.empty or len(df) < 50:
            print("Not enough data to train model")
            return

        feature_columns = [
            "return_1h", "return_3h", "return_4h",
            "volatility_5h", "volatility_10h", "volatility_20h",
            "rsi_14", "rsi_oversold", "rsi_overbought",
            "macd_line", "macd_signal", "macd_histogram", "macd_momentum", "macd_positive",
            "bb_upper", "bb_lower", "bb_squeeze", "bb_position",
            "atr_14", "atr_ratio",
            "momentum", "momentum_10", "rate_of_change",
            "sma_10", "sma_20", "sma_50", "ema_12", "ema_26",
            "price_above_sma10", "price_above_sma20", "price_above_sma50", "trend_alignment",
            "volume_ratio", "volume_spike", "volume_increased",
            "stoch_k", "stoch_d",
            "near_resistance", "near_support",
            "trend_short", "trend_medium", "trend_long", "trend_confluence",
            "bb_touch_upper", "bb_touch_lower",
            "rsi_reversal_up", "rsi_reversal_down",
            "upper_wick_ratio", "lower_wick_ratio",
            "price_accel", "price_accel_5h", "vwap_momentum",
            "squeeze_signal"
        ]
        
        available_features = [col for col in feature_columns if col in df.columns]
        feature_df = df[available_features].copy()
        labels = df["target_next_direction"].copy()
        
        self.signal_model.fit(feature_df, labels)
        print(f"Model trained on {len(df)} samples with {len(available_features)} features")

        importance = self.signal_model.get_feature_importance()
        if importance:
            top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
            print("Top 10 features:")
            for feat, imp in top_features:
                print(f"  {feat}: {imp:.4f}")

    def _get_current_signal(self, df: pd.DataFrame) -> tuple[str, float, float]:
        """Generate signal from latest candle."""
        if df.empty:
            return "hold", 0.5, 0.0
        
        latest = df.iloc[-1]
        feature_columns = [
            col for col in df.columns
            if col not in {"timestamp", "target_next_return", "target_next_direction", "target_3h_return", "target_3h_direction"}
        ]
        
        sample = pd.DataFrame([latest[feature_columns]])
        direction = self.signal_model.predict_direction(sample)
        probability = self.signal_model.predict_proba(sample)
        confidence = self.signal_model.confidence_level(sample)
        
        return direction, float(probability), float(confidence)

    def _open_position(self, signal: str, current_price: float, now: datetime) -> Optional[Position]:
        """Open a new position."""
        if signal not in {"buy", "sell"}:
            return None

        if self.open_position is not None:
            return self.open_position

        size = self.risk_manager.position_size(self.paper_trader.cash, current_price)
        if size <= 0:
            print("Not enough cash to open position")
            return None

        side = signal
        order = PaperOrder(
            market=self.market,
            side=side,
            size=size,
            price=current_price,
            timestamp=now,
            strategy="ensemble_ml",
        )

        try:
            result = self.paper_trader.open_position(order)
            entry_price = float(result["entry_price"])
            stop = self.risk_manager.compute_stop_loss(entry_price, side)
            take = self.risk_manager.compute_take_profit(entry_price, side)
            max_close_time = self.risk_manager.max_hold_deadline(now)

            position = Position(
                side=side,
                entry_price=entry_price,
                size=size,
                opened_at=now,
                stop_loss=stop,
                take_profit=take,
                max_hold_until=max_close_time,
            )

            self.open_position = position
            print(f"\n✓ OPENED {side.upper()} at {entry_price:.4f}")
            print(f"  Stop-Loss: {stop:.4f} | Take-Profit: {take:.4f}")
            print(f"  Max hold until: {max_close_time.strftime('%Y-%m-%d %H:%M:%S')} (8h window)")
            print(f"  Size: {size:.6f}\n")
            return position
        except ValueError as e:
            print(f"Failed to open position: {e}")
            return None

    def _close_position(self, position: Position, current_price: float, close_reason: str, now: datetime):
        """Close the current position."""
        if self.open_position is None or self.paper_trader.position is None:
            return

        try:
            closing = self.paper_trader.close_position(current_price, now)
            pnl = closing["pnl"]
            pnl_pct = (pnl / (position.entry_price * position.size)) * 100 if position.entry_price * position.size > 0 else 0

            self.journal.log_trade(
                market=self.market,
                side=position.side,
                entry_price=position.entry_price,
                exit_price=current_price,
                size=position.size,
                pnl=pnl,
                strategy="ensemble_ml",
                notes=close_reason,
            )
            
            self.trade_count += 1
            self.open_position = None
            
            status = "✓ WIN" if pnl > 0 else "✗ LOSS" if pnl < 0 else "= BREAKEVEN"
            print(f"\n{status} CLOSED {position.side.upper()} at {current_price:.4f}")
            print(f"  Entry: {position.entry_price:.4f} | Exit: {current_price:.4f}")
            print(f"  P&L: {pnl:.4f} ({pnl_pct:.2f}%)")
            print(f"  Reason: {close_reason}\n")
        except ValueError as e:
            print(f"Failed to close position: {e}")

    def _check_position_exit(self, position: Position, current_price: float, now: datetime) -> bool:
        """Check if position should be closed."""
        if position is None:
            return False

        if position.side == "buy" and current_price >= position.take_profit:
            self._close_position(position, current_price, "TAKE-PROFIT HIT", now)
            return True
        elif position.side == "sell" and current_price <= position.take_profit:
            self._close_position(position, current_price, "TAKE-PROFIT HIT", now)
            return True

        if position.side == "buy" and current_price <= position.stop_loss:
            self._close_position(position, current_price, "STOP-LOSS HIT", now)
            return True
        elif position.side == "sell" and current_price >= position.stop_loss:
            self._close_position(position, current_price, "STOP-LOSS HIT", now)
            return True

        time_held = now - position.opened_at
        if time_held >= timedelta(hours=self.config.max_position_hours):
            self._close_position(position, current_price, f"8H TIMEOUT (signal expired)", now)
            return True

        return False

    def _normalize_symbol(self, symbol: str) -> str:
        normalized = str(symbol).strip().upper().replace(" ", "")
        if "/" not in normalized:
            if normalized.endswith("USDT"):
                return normalized[:-4] + "/USDT"
            return normalized + "/USDT"
        return normalized

    def _resolve_symbols(self, symbols: Optional[str | list[str]] = None) -> list[str]:
        if symbols is None:
            if self.mode == "paper" and self.config.paper_watchlist:
                chosen = self.config.paper_watchlist
            else:
                chosen = [self.market]
        elif isinstance(symbols, str):
            chosen = [p.strip() for p in symbols.split(",") if p.strip()]
        else:
            chosen = list(symbols)

        return [self._normalize_symbol(symbol) for symbol in chosen if str(symbol).strip()]

    def _run_market_cycle(self, market: str, use_csv: bool = False, csv_path: Optional[str] = None):
        self.market = self._normalize_symbol(market)
        self.data_manager = DataManager(self.market, self.timeframe)

        df = self.load_data(csv_path=csv_path, use_csv=use_csv)
        df = self._prepare_feature_frame(df)
        self._train_signal_model(df)

        if df.empty:
            print(f"No data available for {self.market}")
            return

        current_price = float(df.iloc[-1]["close"])
        current_time = datetime.utcnow()
        
        signal, probability, confidence = self._get_current_signal(df)
        action = self.local_reasoner.decide(signal, confidence)

        print(f"\n{'='*60}")
        print(f"Market: {self.market} | Timeframe: {self.timeframe}")
        print(f"Current price: {current_price:.4f}")
        print(f"Signal: {signal.upper()} (probability: {probability:.2%}, confidence: {confidence:.2%})")
        print(f"Action: {action.upper()}")
        print(f"Mode: {self.mode.upper()}")
        print(f"{'='*60}\n")

        if self.mode == "paper":
            self._run_paper_mode(current_price, action, current_time)
        elif self.mode == "live":
            self._run_live_mode(current_price, action, current_time)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

    def run_loop(self, use_csv: bool = False, csv_path: Optional[str] = None, symbols: Optional[str | list[str]] = None, scan_interval_minutes: int = 5):
        """Main trading loop. In paper mode, if a watchlist is provided or configured,
        it scans each market repeatedly every N minutes.
        """
        resolved_symbols = self._resolve_symbols(symbols)

        if self.mode == "paper" and len(resolved_symbols) > 1:
            while True:
                for market in resolved_symbols:
                    self._run_market_cycle(market, use_csv=use_csv, csv_path=csv_path)
                print(f"\n[SCAN] Waiting {scan_interval_minutes} minutes before next asset check.\n")
                time.sleep(max(1, scan_interval_minutes) * 60)

        self._run_market_cycle(resolved_symbols[0], use_csv=use_csv, csv_path=csv_path)

    def _run_paper_mode(self, current_price: float, action: str, now: datetime):
        """Paper trading mode."""
        if self.open_position is not None:
            self._check_position_exit(self.open_position, current_price, now)

        if self.open_position is None and action in {"buy", "sell"}:
            self._open_position(action, current_price, now)
        elif self.open_position is None and action == "hold":
            print("No position open and no signal to enter.")

    def _run_live_mode(self, current_price: float, action: str, now: datetime):
        """Live trading mode stub."""
        print(f"[LIVE MODE] Received action: {action}")
        print(f"[LIVE MODE] Current price: {current_price:.4f}")
        
        if self.open_position is not None:
            self._check_position_exit(self.open_position, current_price, now)
        
        print("[LIVE MODE] Live trading requires Nobitex API integration.")

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""

"""