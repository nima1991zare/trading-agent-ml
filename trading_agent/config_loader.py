from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any

import yaml


@dataclass
class Config:
    exchange_name: str
    base_url: str
    market_symbol: str
    timeframe: str
    mode: str
    max_position_hours: int
    max_daily_loss_pct: float
    max_position_pct_of_capital: float
    stop_loss_pct: float
    take_profit_pct: float
    max_leverage: int
    slippage_pct: float
    journal_db_path: str
    use_xgboost: bool
    use_lstm: bool
    retrain_every_trades: int
    train_window_rows: int
    local_reasoning_enabled: bool
    confidence_threshold: float
    api_key_env_var: str
    api_secret_env_var: str
    test_mode: bool


def load_config(config_path: str) -> Config:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    trade_cfg = raw.get("trading", {})
    exec_cfg = raw.get("execution", {})
    model_cfg = raw.get("models", {})
    reasoning_cfg = raw.get("reasoning", {})
    journal_cfg = raw.get("journal", {})
    live_cfg = raw.get("live", {})
    exchange_cfg = raw.get("exchange", {})
    market_cfg = raw.get("market", {})

    return Config(
        exchange_name=exchange_cfg.get("name", "nobitex"),
        base_url=exchange_cfg.get("base_url", "https://api.nobitex.ir"),
        market_symbol=market_cfg.get("symbol", "BTC/USDT"),
        timeframe=market_cfg.get("timeframe", "1h"),
        mode=trade_cfg.get("mode", "paper"),
        max_position_hours=trade_cfg.get("max_position_hours", 8),
        max_daily_loss_pct=trade_cfg.get("max_daily_loss_pct", 0.05),
        max_position_pct_of_capital=trade_cfg.get("max_position_pct_of_capital", 0.10),
        stop_loss_pct=trade_cfg.get("stop_loss_pct", 0.02),
        take_profit_pct=trade_cfg.get("take_profit_pct", 0.05),
        max_leverage=trade_cfg.get("max_leverage", 1),
        slippage_pct=exec_cfg.get("slippage_pct", 0.0005),
        journal_db_path=journal_cfg.get("db_path", "trading_agent.db"),
        use_xgboost=model_cfg.get("use_xgboost", True),
        use_lstm=model_cfg.get("use_lstm", False),
        retrain_every_trades=model_cfg.get("retrain_every_trades", 50),
        train_window_rows=model_cfg.get("train_window_rows", 500),
        local_reasoning_enabled=reasoning_cfg.get("local_reasoning_enabled", True),
        confidence_threshold=reasoning_cfg.get("confidence_threshold", 0.55),
        api_key_env_var=live_cfg.get("api_key_env_var", "NOBITEX_API_KEY"),
        api_secret_env_var=live_cfg.get("api_secret_env_var", "NOBITEX_API_SECRET"),
        test_mode=live_cfg.get("test_mode", True),
    )
