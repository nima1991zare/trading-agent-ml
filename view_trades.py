#!/usr/bin/env python3
"""
Trade Analysis Tool

View all trades from the SQLite journal with P&L, win rate, and statistics.
"""

import sqlite3
import sys
from pathlib import Path
from datetime import datetime


def print_trades_report(db_path: str = "trading_agent.db"):
    """Print detailed trade report from journal."""
    db_file = Path(db_path)
    if not db_file.exists():
        print(f"No trade journal found at {db_path}")
        return

    try:
        with sqlite3.connect(db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trades ORDER BY timestamp DESC")
            trades = cursor.fetchall()

            if not trades:
                print("No trades in journal.")
                return

            # Print header
            print("\n" + "="*120)
            print("TRADE JOURNAL REPORT")
            print("="*120)
            print(f"Total Trades: {len(trades)}")

            # Calculate statistics
            pnl_values = [row[7] for row in trades]  # pnl is 8th column
            total_pnl = sum(pnl_values)
            wins = len([p for p in pnl_values if p > 0])
            losses = len([p for p in pnl_values if p < 0])
            breakeven = len([p for p in pnl_values if p == 0])
            win_rate = (wins / len(trades)) * 100 if trades else 0

            avg_win = sum([p for p in pnl_values if p > 0]) / wins if wins > 0 else 0
            avg_loss = sum([p for p in pnl_values if p < 0]) / losses if losses > 0 else 0
            max_win = max(pnl_values) if pnl_values else 0
            max_loss = min(pnl_values) if pnl_values else 0

            print(f"Total P&L: {total_pnl:+.4f}")
            print(f"Win Rate: {win_rate:.2f}% ({wins} wins, {losses} losses, {breakeven} breakeven)")
            print(f"Avg Win: {avg_win:+.4f} | Avg Loss: {avg_loss:+.4f}")
            print(f"Max Win: {max_win:+.4f} | Max Loss: {max_loss:+.4f}")
            print("\n" + "-"*120)
            print(f"{'#':<4} {'Timestamp':<20} {'Market':<12} {'Side':<6} {'Entry':<12} {'Exit':<12} {'Size':<12} {'P&L':<12} {'Reason':<20}")
            print("-"*120)

            # Print trades
            for idx, row in enumerate(trades, 1):
                timestamp = row[1]
                market = row[2]
                side = row[3].upper()
                entry = row[4]
                exit_price = row[5]
                size = row[6]
                pnl = row[7]
                notes = row[9]

                pnl_str = f"{pnl:+.4f}"
                color = "✓" if pnl > 0 else "✗" if pnl < 0 else "="
                print(f"{idx:<4} {timestamp:<20} {market:<12} {side:<6} {entry:<12.4f} {exit_price:<12.4f} {size:<12.6f} {pnl_str:<12} {notes[:20]:<20}")

            print("\n" + "="*120)
            print(f"Report generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("="*120 + "\n")

    except sqlite3.Error as e:
        print(f"Database error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    db_path = sys.argv[1] if len(sys.argv) > 1 else "trading_agent.db"
    print_trades_report(db_path)
