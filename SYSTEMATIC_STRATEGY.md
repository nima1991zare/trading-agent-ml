# Systematic 1H Crypto Strategy Implementation

## Overview

This implements a **strict, rule-based 1H systematic strategy** for spot trading:
- **Markets**: BTC, ETH, SOL only
- **Timeframe**: 1H closed candles
- **No leverage** > 3x
- **No hype**, only A+ setups

## Core Rules

### Bias Rules (Entry Filter)

**LONG BIAS** - All must be true:
- Close > EMA 200
- EMA 50 > EMA 200

**SHORT BIAS** - All must be true:
- Close < EMA 200
- EMA 50 < EMA 200

**Otherwise: NO TRADE**

### Long Entry - All Must Be True

1. **Pullback to Support**:
   - Price in EMA50 zone (±0.5x ATR) OR
   - Price in last 1H swing low zone (±0.5x ATR)

2. **Not Overextended**:
   - Price was NOT >1.5x ATR away from EMA50 before pullback

3. **Trigger Pattern** (all must be true):
   - Bullish engulfing OR hammer OR break of micro-swing
   - Close in top 25% of candle range

4. **RSI Confirmation**:
   - RSI 40-55 range
   - RSI rising (higher than previous candle)

5. **Volume Confirmation**:
   - Volume > Volume SMA 20

6. **BTC Alignment**:
   - BTC 1H bias also LONG

### Short Entry - Inverse Logic
- Same structure but:
  - RSI 45-60 and falling
  - Close in bottom 25% of range
  - BTC bias must be SHORT

### Risk Management

**Stop Loss**: Swing ±1.2x ATR

**Take Profit Targets**:
- **TP1**: 1.5R (take 50%, move SL to breakeven)
- **TP2**: 2R (let it ride)

**Time Stop**: Exit if no 1R progress in 6 candles

**Risk Per Trade**: 0.5-1%

**Position Size Formula**:
```
Position Size = Risk$ / (Entry - SL)
```

### Trade Filters - NO TRADE IF:

1. 30min before/after: CPI, FOMC, major economic events
2. BTC ATR > 2x normal (too volatile)
3. Funding rates extremely against direction
4. Already 3 trades today
5. Daily P&L hit -3% (stop trading for the day)

## Output Format

For each symbol:
```
Bias: [Long/Short/No Trade] + reason
Setup Grade: A+ / Skip

If A+:
  Entry: [price]
  SL: [price] (Invalidation: exact description)
  TP1: [price] (1.5R)
  TP2: [price] (2R)
  Pattern: [engulfing/hammer/micro-break]
  R-multiple: 1:1.5:2
  Time Stop: 6 candles
```

## Usage

```bash
# Analyze all 3 symbols (BTC, ETH, SOL)
python systematic_analysis.py

# Analyze specific symbols
python systematic_analysis.py --symbols BTC,ETH

# Use custom data directory
python systematic_analysis.py --data-dir /path/to/data
```

## Data Requirements

CSV files in `data/` directory with format:
- `BTC_USDT_1h.csv`
- `ETH_USDT_1h.csv`
- `SOL_USDT_1h.csv`

Columns required:
- timestamp
- open
- high
- low
- close
- volume

## Indicators Used

- **EMA 50**: Trend filter
- **EMA 200**: Trend filter
- **RSI 14**: Momentum confirmation (must be in range + direction)
- **ATR 14**: Volatility-based risk calculation
- **Volume SMA 20**: Volume confirmation
- **Candlestick Patterns**: Bullish engulfing, hammer, micro-swing break

## Example Analysis

```
======================================================================
SYMBOL: BTC
======================================================================
Bias: Long
Setup Grade: A+
Reason: All conditions aligned
Pattern: bullish engulfing
RSI: 48.50
ATR: 285.34

PRICE LEVELS:
  Entry: 65234.50
  SL: 64916.14 (Invalidation: Swing ±342.41)
  TP1: 65724.12 (1.5R - take 50%, move SL to breakeven)
  TP2: 66213.75 (2R)
  
Risk/Reward:
  Risk Distance: 318.36
  R:R Ratio: 1R to 1.5R to 2R

Time Stop: Exit if no 1R progress in 6 candles
======================================================================
```

## Implementation Notes

1. **Strict Rule Following**: No discretion. If conditions not met, no trade.
2. **A+ Only**: Only enter when all conditions align. Skip everything else.
3. **Risk First**: Always calculate position size from risk, not capital.
4. **Invalidation Clear**: SL is always defined, never moving against direction.
5. **Time Discipline**: 6-candle time stop prevents holding thesis longer than signal.

## Next Steps

1. **Load Real Data**: Place CSV files in `data/` with BTCUSDT_1h, etc.
2. **Run Analysis**: `python systematic_analysis.py`
3. **Paper Trade**: When A+ setups appear, manually trade in paper mode
4. **Track Results**: Log all trades and validate strategy
5. **Go Live**: Only after 50+ paper trades with >50% win rate

## Files

- `trading_agent/systematic_analyzer.py`: Core analysis logic
- `systematic_analysis.py`: Command-line interface
- `SYSTEMATIC_STRATEGY.md`: This file

## Support

For issues:
1. Ensure CSV files have correct column names
2. Verify data has at least 200 candles
3. Check that BTC data loads first (required for bias)
4. Review candlestick patterns visually to confirm logic
