#!/usr/bin/env python3
"""
Systematic Strategy Entry Point

Implements the 1H systematic crypto strategy for BTC, ETH, SOL.
"""

import argparse
from pathlib import Path
import pandas as pd
from datetime import datetime

from trading_agent.systematic_analyzer import SystematicAnalyzer
from trading_agent.csv_loader import CSVMarketDataLoader


def format_analysis_output(analysis: dict) -> str:
    """Format analysis result for display."""
    output = f"""
{'='*70}
SYMBOL: {analysis['symbol']}
{'='*70}
Bias: {analysis['bias']}
Setup Grade: {analysis.get('grade', 'N/A')}
Reason: {analysis.get('reason', 'N/A')}
"""
    
    if analysis.get('grade') == 'A+':
        output += f"""
Pattern: {analysis.get('pattern', 'N/A')}
RSI: {analysis.get('rsi', 0):.2f}
ATR: {analysis.get('atr', 0):.2f}

PRICE LEVELS:
  Entry: {analysis['entry']:.2f}
  SL: {analysis['sl']:.2f} (Invalidation: {analysis['invalidation']})
  TP1: {analysis['tp1']:.2f} (1.5R - take 50%, move SL to breakeven)
  TP2: {analysis['tp2']:.2f} (2R)
  
Risk/Reward:
  Risk Distance: {analysis['risk_distance']:.2f}
  R:R Ratio: 1R to 1.5R to 2R

Time Stop: Exit if no 1R progress in 6 candles
"""
    else:
        output += f"""
Entry Grade: {analysis.get('grade', 'Skip')}
Conditions not met - No trade recommended.
"""
    
    output += "="*70 + "\n"
    return output


def main():
    parser = argparse.ArgumentParser(description="Systematic 1H Crypto Strategy Analyzer")
    parser.add_argument("--symbols", default="BTC,ETH,SOL", help="Comma-separated symbols (BTC,ETH,SOL)")
    parser.add_argument("--data-dir", default="data", help="Directory with CSV data files")
    parser.add_argument("--timeframe", default="1h", help="Timeframe (1h default)")
    
    args = parser.parse_args()
    symbols = [s.strip() for s in args.symbols.split(",")]
    
    loader = CSVMarketDataLoader(args.data_dir)
    
    # Load BTC data first (needed for all bias checks)
    print("Loading market data...")
    btc_df = loader.load_by_market("BTC/USDT", args.timeframe)
    
    if btc_df.empty:
        print(f"Error: Could not load BTC data from {args.data_dir}")
        print(f"Available files: {loader.list_available_files()}")
        return
    
    # Analyze each symbol
    print(f"\nAnalyzing {len(symbols)} symbols...\n")
    
    results = []
    for symbol in symbols:
        # Load data
        df = loader.load_by_market(f"{symbol}/USDT", args.timeframe)
        
        if df.empty:
            print(f"Warning: No data for {symbol}")
            continue
        
        # Run analysis
        analyzer = SystematicAnalyzer(symbol)
        analysis = analyzer.full_analysis(
            df,
            symbol,
            btc_df=btc_df if symbol != "BTC" else None
        )
        
        results.append(analysis)
        print(format_analysis_output(analysis))
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    a_plus_setups = [r for r in results if r.get('grade') == 'A+']
    print(f"Total Symbols Analyzed: {len(results)}")
    print(f"A+ Setups Found: {len(a_plus_setups)}")
    
    if a_plus_setups:
        print("\nA+ Setups:")
        for setup in a_plus_setups:
            print(f"  - {setup['symbol']}: {setup['bias']} at {setup['entry']:.2f}")
    
    print(f"\nTime: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)


if __name__ == "__main__":
    main()
