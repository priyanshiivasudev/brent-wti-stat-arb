# Brent-WTI spread mean reversion
Walk-forward z-score strategy. Each year's window/entry/exit is picked on the previous 5 years only.
Run: `pip install pandas numpy statsmodels && python backtest.py` (output in results.txt).
Data: daily EIA spot prices via github.com/datasets/oil-prices, to 2026-12-22.

## Read before quoting the Sharpe
- Out-of-sample 1.62 (1992-2026) at an assumed $0.04/bbl cost; delaying execution one more day gives 0.30.
  Likely cause (not proven here): Brent and WTI spot are priced at different times of day.
- Spot prices are not tradeable. No futures roll, margin or slippage. Next step: synchronous futures settlements.
- P&L is in USD per barrel of spread, not a return on capital.
- The strategy and grid were chosen knowing the history of this spread.
