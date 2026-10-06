from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path


class TradeJournal:
    def __init__(self, db_path: str = "trading_agent.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    market TEXT,
                    side TEXT,
                    entry_price REAL,
                    exit_price REAL,
                    size REAL,
                    pnl REAL,
                    strategy TEXT,
                    notes TEXT
                )
                """
            )

    def log_trade(
        self,
        market: str,
        side: str,
        entry_price: float,
        exit_price: float,
        size: float,
        pnl: float,
        strategy: str,
        notes: str = "",
    ):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO trades (timestamp, market, side, entry_price, exit_price, size, pnl, strategy, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.utcnow().isoformat(),
                    market,
                    side,
                    entry_price,
                    exit_price,
                    size,
                    pnl,
                    strategy,
                    notes,
                ),
            )

    def get_trade_count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM trades").fetchone()
            return int(row[0]) if row else 0
