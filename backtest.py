#!/usr/bin/env python3
"""
Backtester for Training Agent Strategy

Walk-forward backtesting with:
- Training on historical data
- Testing on out-of-sample period
- Performance metrics (Sharpe, max drawdown, win rate)
- Trade-by-trade analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, List

from trading_agent.csv_loader import CSVMarketDataLoader
from trading_agent.advanced_features import AdvancedFeatureEngineer
from trading_agent.ensemble_model import EnsembleSignalModel
from trading_agent.risk_manager import RiskManager, Position


class Backtester:
    """Walk-forward backtest engine."""

    def __init__(
        self,
        initial_capital: float = 10000.0,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.05,
        max_position_hours: int = 8,
        slippage_pct: float = 0.0005,
    ):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.risk_manager = RiskManager(
            max_position_hours=max_position_hours,
            max_position_pct_of_capital=0.10,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )
        self.slippage_pct = slippage_pct
        self.trades = []
        self.open_position = None

    def run_backtest(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.8,
        test_ratio: float = 0.2,
    ) -> Dict:
        """Run walk-forward backtest.
        
        Args:
            df: Full OHLCV dataframe
            train_ratio: Ratio of data to use for training
            test_ratio: Ratio of data to use for testing
        
        Returns:
            Dictionary with backtest results
        """
        if df.empty:
            return {"error": "No data"}

        # Split data
        train_end = int(len(df) * train_ratio)
        test_end = train_end + int(len(df) * test_ratio)

        train_df = df[:train_end].copy()
        test_df = df[train_end:test_end].copy()

        print(f"\nBacktest Configuration:")
        print(f"Total candles: {len(df)}")
        print(f"Training: {len(train_df)} candles ({train_ratio*100:.0f}%)")
        print(f"Testing: {len(test_df)} candles ({test_ratio*100:.0f}%)")
        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        # Prepare features for training data
        print("\nPreparing features...")
        train_engineered = AdvancedFeatureEngineer(train_df).build_ml_matrix()
        train_engineered = train_engineered.dropna().reset_index(drop=True)

        # Train model
        print("Training ensemble model...")
        model = EnsembleSignalModel(use_xgboost=True)
        
        feature_columns = [
            col for col in train_engineered.columns
            if col not in {"timestamp", "target_next_return", "target_next_direction", "target_3h_return", "target_3h_direction"}
        ]
        
        X_train = train_engineered[feature_columns]
        y_train = train_engineered["target_next_direction"]
        model.fit(X_train, y_train)
        
        # Get feature importance
        importance = model.get_feature_importance()
        if importance:
            top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
            print("Top features:")
            for feat, imp in top_features:
                print(f"  {feat}: {imp:.4f}")

        # Simulate on test data
        print("\nRunning simulation on test data...")
        test_engineered = AdvancedFeatureEngineer(test_df).build_ml_matrix()
        test_engineered = test_engineered.dropna().reset_index(drop=True)
        
        self.trades = []
        self.capital = self.initial_capital
        self.open_position = None
        
        for idx in range(1, len(test_engineered)):
            row = test_engineered.iloc[idx]
            price = float(row["close"])
            
            # Get signal
            sample = pd.DataFrame([row[feature_columns]])
            signal = model.predict_direction(sample)
            
            # Check if we should close
            if self.open_position:
                if self._should_close(self.open_position, price):
                    pnl = self._close_position(self.open_position, price)
                    self.open_position = None
            
            # Try to open
            if self.open_position is None and signal in {"buy", "sell"}:
                position = self._open_position(signal, price, idx)
                if position:
                    self.open_position = position
        
        # Close any open position at end
        if self.open_position:
            final_price = test_engineered.iloc[-1]["close"]
            self._close_position(self.open_position, final_price)
        
        # Calculate metrics
        metrics = self._calculate_metrics()
        return metrics

    def _open_position(self, signal: str, price: float, idx: int) -> Position:
        """Open a position."""
        size = self.capital * 0.10 / price
        if size <= 0:
            return None
        
        entry_price = price * (1 + self.slippage_pct if signal == "buy" else 1 - self.slippage_pct)
        stop = self.risk_manager.compute_stop_loss(entry_price, signal)
        take = self.risk_manager.compute_take_profit(entry_price, signal)
        
        self.capital -= entry_price * size
        
        return Position(
            side=signal,
            entry_price=entry_price,
            size=size,
            opened_at=datetime.now(),
            stop_loss=stop,
            take_profit=take,
            max_hold_until=datetime.now(),  # Placeholder
        )

    def _close_position(self, position: Position, price: float) -> float:
        """Close a position and return PnL."""
        pnl = 0
        if position.side == "buy":
            pnl = (price - position.entry_price) * position.size
        else:
            pnl = (position.entry_price - price) * position.size
        
        self.capital += position.entry_price * position.size + pnl
        self.trades.append({
            "side": position.side,
            "entry": position.entry_price,
            "exit": price,
            "size": position.size,
            "pnl": pnl,
        })
        
        return pnl

    def _should_close(self, position: Position, price: float) -> bool:
        """Check if position should close."""
        if position.side == "buy":
            if price >= position.take_profit or price <= position.stop_loss:
                return True
        else:
            if price <= position.take_profit or price >= position.stop_loss:
                return True
        return False

    def _calculate_metrics(self) -> Dict:
        """Calculate performance metrics."""
        if not self.trades:
            return {"error": "No trades executed"}
        
        trades_df = pd.DataFrame(self.trades)
        
        total_pnl = trades_df["pnl"].sum()
        wins = (trades_df["pnl"] > 0).sum()
        losses = (trades_df["pnl"] < 0).sum()
        win_rate = wins / len(trades_df) if len(trades_df) > 0 else 0
        
        avg_win = trades_df[trades_df["pnl"] > 0]["pnl"].mean() if wins > 0 else 0
        avg_loss = trades_df[trades_df["pnl"] < 0]["pnl"].mean() if losses > 0 else 0
        
        # Sharpe ratio (simplified)
        returns = trades_df["pnl"] / (trades_df["entry"] * trades_df["size"])
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        
        # Max drawdown
        equity = [self.initial_capital]
        for pnl in trades_df["pnl"]:
            equity.append(equity[-1] + pnl)
        
        running_max = np.maximum.accumulate(equity)
        drawdown = (np.array(equity) - running_max) / running_max
        max_drawdown = drawdown.min()
        
        return {
            "total_trades": len(trades_df),
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": abs(avg_win / avg_loss) if avg_loss != 0 else 0,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "final_capital": self.capital,
            "roi": (self.capital - self.initial_capital) / self.initial_capital,
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Backtest trading strategy")
    parser.add_argument("--data", type=str, default="data/training_data.csv", help="Path to training data CSV")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Training data ratio")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Testing data ratio")
    parser.add_argument("--stop-loss", type=float, default=0.02, help="Stop loss %")
    parser.add_argument("--take-profit", type=float, default=0.05, help="Take profit %")

    args = parser.parse_args()

    # Load data
    loader = CSVMarketDataLoader()
    df = loader.load_from_csv(args.data)
    
    if df.empty:
        print("No data loaded")
        return
    
    print(f"Loaded {len(df)} candles from {args.data}")

    # Run backtest
    backtester = Backtester(
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
    )
    
    results = backtester.run_backtest(
        df,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
    )

    # Print results
    print("\n" + "="*60)
    print("BACKTEST RESULTS")
    print("="*60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    print("="*60)


if __name__ == "__main__":
    main()
