import argparse
import os
import sys
from pathlib import Path

from trading_agent.advanced_agent import AdvancedTradingAgent


def parse_args():
    parser = argparse.ArgumentParser(description="Advanced ML trading agent for crypto")
    parser.add_argument("--mode", choices=["paper", "live"], default="paper")
    parser.add_argument("--market", default="BTC/USDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV file with OHLCV data")
    parser.add_argument("--use-csv", action="store_true", help="Load from CSV instead of default data manager")
    return parser.parse_args()


def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parent
    config_path = project_root / args.config

    agent = AdvancedTradingAgent(
        config_path=str(config_path),
        mode=args.mode,
        market=args.market,
        timeframe=args.timeframe,
    )

    print(f"Trading agent started in {args.mode} mode for {args.market} ({args.timeframe})")
    agent.run_loop(use_csv=args.use_csv, csv_path=args.csv)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTrading loop stopped by user.")
        sys.exit(0)
