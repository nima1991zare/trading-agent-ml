from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import numpy as np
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

        # Check take-profit
        if position.side == "buy" and current_price >= position.take_profit:
            self._close_position(position, current_price, "TAKE-PROFIT HIT", now)
            return True
        elif position.side == "sell" and current_price <= position.take_profit:
            self._close_position(position, current_price, "TAKE-PROFIT HIT", now)
            return True

        # Check stop-loss
        if position.side == "buy" and current_price <= position.stop_loss:
            self._close_position(position, current_price, "STOP-LOSS HIT", now)
            return True
        elif position.side == "sell" and current_price >= position.stop_loss:
            self._close_position(position, current_price, "STOP-LOSS HIT", now)
            return True

        # Check 8-hour max hold time (only if not expired already)
        time_held = now - position.opened_at
        if time_held >= timedelta(hours=self.config.max_position_hours):
            self._close_position(position, current_price, f"8H TIMEOUT (no TP hit after {time_held.total_seconds()/3600:.1f}h)", now)
            return True

        return False

    def run_loop(self):
        """Main trading loop."""
        df = self.data_manager.load_data()
        df = self._prepare_feature_frame(df)
        self._train_signal_model(df)

        if df.empty:
            print("No data available")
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

    def _run_paper_mode(self, current_price: float, action: str, now: datetime):
        """Paper trading mode."""
        # Check if open position should exit
        if self.open_position is not None:
            self._check_position_exit(self.open_position, current_price, now)
        
        # Try to open new position if no position is open
        if self.open_position is None and action in {"buy", "sell"}:
            self._open_position(action, current_price, now)
        elif self.open_position is None and action == "hold":
            print("No position open and no signal to enter.")

    def _run_live_mode(self, current_price: float, action: str, now: datetime):
        """Live trading mode (stub)."""
        print(f"[LIVE MODE] Received action: {action}")
        print(f"[LIVE MODE] Current price: {current_price:.4f}")
        
        # Check if open position should exit
        if self.open_position is not None:
            self._check_position_exit(self.open_position, current_price, now)
        
        # Try to open new position
        if self.open_position is None and action in {"buy", "sell"}:
            print(f"[LIVE MODE] Would open {action} position (requires real exchange integration)")
        
        print("[LIVE MODE] Live trading is not yet implemented. Use paper mode to test.")
