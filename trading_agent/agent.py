from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from trading_agent.config_loader import Config, load_config
from trading_agent.data_manager import DataManager
from trading_agent.feature_engineering import FeatureEngineer
from trading_agent.models import SignalModel
from trading_agent.paper_trader import PaperOrder, PaperTrader
from trading_agent.risk_manager import Position, RiskManager
from trading_agent.trade_journal import TradeJournal
from trading_agent.live_trader import LiveTrader


class LocalReasoner:
    def __init__(self, confidence_threshold: float = 0.55):
        self.confidence_threshold = confidence_threshold

    def decide(self, features: pd.DataFrame, signal: str, confidence: float) -> str:
        if confidence < self.confidence_threshold:
            return "hold"
        if signal == "buy":
            return "buy"
        if signal == "sell":
            return "sell"
        return "hold"


class TradingAgent:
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

    def _prepare_feature_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        engineered = FeatureEngineer(df).build_ml_matrix()
        return engineered.dropna().reset_index(drop=True)

    def _train_signal_model(self, df: pd.DataFrame):
        if df.empty:
            return

        features = df[[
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
        ]].copy()

        labels = df["target_next_return"].copy()
        self.signal_model.fit(features, labels)

    def _current_signal(self, df: pd.DataFrame) -> tuple[str, float]:
        latest = df.iloc[-1]
        sample = pd.DataFrame([latest])
        direction = self.signal_model.predict_direction(sample)
        score = self.signal_model.predict_proba(sample)
        return direction, float(score)

    def _open_position(self, signal: str, current_price: float, market: str):
        if signal not in {"buy", "sell"}:
            return None

        size = self.risk_manager.position_size(self.paper_trader.cash, current_price)
        if size <= 0:
            return None

        side = signal
        order = PaperOrder(
            market=market,
            side=side,
            size=size,
            price=current_price,
            timestamp=datetime.utcnow(),
            strategy="ml_reasoning",
        )

        result = self.paper_trader.open_position(order)
        entry = result["entry_price"]
        stop = self.risk_manager.compute_stop_loss(entry, side)
        take = self.risk_manager.compute_take_profit(entry, side)

        position = Position(
            side=side,
            entry_price=entry,
            size=size,
            opened_at=datetime.utcnow(),
            stop_loss=stop,
            take_profit=take,
            max_hold_until=self.risk_manager.max_hold_deadline(datetime.utcnow()),
        )

        print(f"Opened {side} position at {entry:.4f} | stop={stop:.4f} tp={take:.4f} size={size:.6f}")
        return position

    def _close_position(self, position: Position, current_price: float, market: str):
        closing = self.paper_trader.close_position(current_price, datetime.utcnow())
        self.journal.log_trade(
            market=market,
            side=position.side,
            entry_price=position.entry_price,
            exit_price=current_price,
            size=position.size,
            pnl=closing["pnl"],
            strategy="ml_reasoning",
            notes="closed by strategy or max hold",
        )
        print(f"Closed position. PnL: {closing['pnl']:.4f}")

    def run_loop(self):
        df = self.data_manager.load_data()
        df = self._prepare_feature_frame(df)
        self._train_signal_model(df)

        latest = df.iloc[-1]
        current_price = float(latest["close"])
        signal, confidence = self._current_signal(df)
        action = self.local_reasoner.decide(df, signal, confidence)

        if self.mode == "paper":
            self._run_paper_mode(df, current_price, action)
        elif self.mode == "live":
            self._run_live_mode(df, current_price, action)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

    def _run_paper_mode(self, df: pd.DataFrame, current_price: float, action: str):
        print(f"Current decision: {action} | confidence={self.signal_model.predict_proba(df.iloc[[-1]])}")

        if self.paper_trader.position is None:
            if action == "buy":
                self._open_position("buy", current_price, self.market)
            elif action == "sell":
                self._open_position("sell", current_price, self.market)
            else:
                print("No trade triggered.")
        else:
            pos = self.paper_trader.position
            if self.risk_manager.should_close(pos, current_price, datetime.utcnow()):
                self._close_position(
                    Position(
                        side=pos["side"],
                        entry_price=pos["entry_price"],
                        size=pos["size"],
                        opened_at=pos["opened_at"],
                        stop_loss=0,
                        take_profit=0,
                        max_hold_until=self.risk_manager.max_hold_deadline(pos["opened_at"]),
                    ),
                    current_price,
                    self.market,
                )

    def _run_live_mode(self, df: pd.DataFrame, current_price: float, action: str):
        print(f"Live mode received decision: {action}")
        resp = self.live_trader.get_market_ticker(self.market.replace("/", ""))
        print(resp)
        if action in {"buy", "sell"}:
            print("Simulation only: live order placement requires credentials and exchange integration.")
