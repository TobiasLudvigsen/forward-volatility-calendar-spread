# Forward Volatility Calendar Spread Strategy

Systematic options trading strategy based on Forward Factor (FF) signal from the implied volatility term structure.
Developed as part of the HD2 Finance thesis at Copenhagen Business School, 2026.

## Strategy Overview

The strategy buys long call calendar spreads when the implied volatility term structure is in backwardation,
identified by a positive Forward Factor above 0.35. The underlying driver is the Variance Risk Premium,
whereby investors systematically pay a premium for short-term volatility protection.

**Key results (2010-2025):**
- 30-60 DTE: Win rate 59.3% | Mean P&L 17.5% | CAGR 33.9% (Quarter Kelly)
- 30-90 DTE: Win rate 63.5% | Mean P&L 17.0% | CAGR 32.3% (Quarter Kelly)
- 60-90 DTE: Win rate 51.4% | Mean P&L 11.1% | CAGR 20.4% (Quarter Kelly)
- Benchmarks: SPY 13.8% CAGR | Berkshire Hathaway 13.8% CAGR

## Repository Structure
## Required Data

Data must be obtained from WRDS OptionMetrics and placed in the same folder as the scripts. The following files are required:

| File | WRDS Source | Description |
|------|-------------|-------------|
| `IV_data.csv` | OptionMetrics Volatility Surface | Implied volatility for 30, 60 and 91 DTE |
| `option_data.csv` | OptionMetrics Option Prices | Used for liquidity filter (volume >= 100) |
| `security_prices.csv` | OptionMetrics Security Prices | Split-adjusted daily closing prices |

**Required columns:**

`IV_data.csv`: ticker, date, days, impl_volatility, index_flag

`option_data.csv`: ticker, volume

`security_prices.csv`: ticker, date, close

## How to Run

Run the scripts in order:

```bash
python iv_loader.py           # Generates iv_data_30_60.parquet etc.
python iv_decile_test.py      # Decile analysis
python iv_backtest_screener.py # Backtest
```

## Dependencies

```bash
pip install pandas numpy scipy matplotlib yfinance tqdm pyarrow
```

## Reproducibility Note

Results presented in the thesis were generated using an earlier version of the data processing pipeline.
Minor variations in exact decile boundaries and CAGR estimates may occur when rerunning the scripts,
due to quantile tie-breaking in decile assignment and monthly Kelly simulation aggregation.
The core findings regarding Forward Factor predictability,
Spearman rank correlations and monotonicity are robust and consistent across runs.

## Data Availability

Raw data cannot be shared as it is licensed through WRDS OptionMetrics. Access requires a WRDS subscription. See [WRDS](https://wrds-www.wharton.upenn.edu/) for more information.

## Author

Tobias Hagendam Ludvigsen
HD2 Finance, Copenhagen Business School, 2026
