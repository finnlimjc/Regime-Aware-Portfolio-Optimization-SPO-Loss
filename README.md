# Regime-Aware Portfolio Optimization with SPO Loss

## 1. Overview

This project builds a regime-aware tactical asset allocation (TAA) strategy for US sector ETFs. Macroeconomic regimes are detected from the FRED-MD panel, and the regime probabilities weight Fama-French factor premia into a regime-weighted expected excess return for each ETF, which is the input to a portfolio optimization step trained with a Smart Predict-then-Optimize (SPO) loss.

The pipeline has four stages:

1. **Data pipeline**: Download the FRED-MD monthly macroeconomic panel and daily adjusted OHLCV prices for SPY and the nine SPDR sector ETFs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY). The data is then cleaned and made point-in-time.
2. **Regime detection**: Replicates the two-step k-means regime model of Oliveira et al. (2026):
    - FRED-MD series are transformed using their t-codes and reduced with PCA, fitted on expanding or sliding windows so that each month only uses data available at that date.
    - L2 k-means with `k=2` separates outlier months (Regime 0).
    - Spherical k-means with `k=5` splits the remaining months into Regimes 1 to 5.
    - Regime ids are carried across refits by matching labels on overlapping months. Transition matrices propagate the latest regime probabilities `steps` months ahead, to the month the portfolio is held.
3. **Regime-weighted expected excess returns**: On the same window, each ETF's excess return is regressed on the same month's Fama-French five factors, and regime labels are paired with the factor month they measure. The mean factor return in each regime (simple, or exponentially weighted with `premia_span` or `premia_halflife`), weighted by the holding-month regime probabilities, gives each ETF's regime-weighted expected excess return over the holding month. Only the regime probabilities are projected forward: the betas and premia are historical estimates, assumed to hold until the end of the holding month.
4. **Portfolio optimization** (in progress): Turns the regime-weighted expected excess returns and a trailing sample covariance into long-only weights (min-variance, max-Sharpe or mean-variance utility) with cvxpy, using month-end closes for decisions and next month-start opens for execution. The SPO+ loss is still to come.

Point-in-time correctness is applied throughout. Missing values are forward-filled rather than imputed with future data, transformations and standardization only use rows inside each window, and FRED-MD and Fama-French months are only used when they become available.

## 2. Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

## 3. Project Structure

```
.
├── data/                              # Not tracked by git; created by notebook 01
│   ├── raw/
│   │   ├── fred_md.csv                # FRED-MD as downloaded, incl. the t-code row
│   │   └── etf_prices.csv             # Daily adjusted OHLCV, (field, ticker) columns
│   └── processed/
│       ├── fred_md.pkl                # Cleaned FRED-MD panel (Group 6 removed)
│       ├── fred_md_tcodes.pkl         # Transformation code per series
│       ├── fred_md_group_indices.pkl  # PC1 index per FRED-MD variable group
│       └── fama_french_five_factor.csv# Monthly Fama/French 5 factors (2x3), saved manually
├── models/                            # Not tracked by git; pickled RollingKMeans models from notebook 02
├── notebooks/
│   ├── 01_data_pipeline.ipynb         # Download, clean and inspect the datasets
│   ├── 02_taa_regime_model.ipynb      # PCA + two-step k-means regime detection and analysis
│   └── 03_regime_regression_mvo.ipynb # Regime-weighted Fama-French expected excess returns + max-Sharpe backtest (in progress)
├── src/
│   ├── data/
│   │   ├── input.py                   # download_fred_md, download_etf_prices
│   │   ├── process.py                 # load_fred_md, clean_fred_md, load_fama_french
│   │   ├── transformations.py         # t-codes, standardization, monthly resampling, release_schedule, price_timeline, align_to_publication
│   │   └── fred_md_groups.py          # The 8 FRED-MD variable groups (from the FRED-MD appendix)
│   ├── model/
│   │   ├── pca.py                     # StaticPCA, RollingPCA
│   │   ├── kmeans.py                  # BaseKMeans, RollingKMeans, RollingPCAKMeans
│   │   ├── regime_factor.py           # RollingRegimeFactorModel
│   │   ├── fama_french.py             # fit_factor_loadings, regime_factor_premia, expected_excess_returns
│   │   └── time_splits.py             # sliding_window, expanding_window generators
│   ├── evaluation/
│   │   ├── regime_analysis.py         # Group indices, regime averages, heatmap / overlay / boxplot charts
│   │   └── performance.py             # performance_summary, plot_cumulative_returns, plot_weights
│   └── portfolio_optimization/
│       └── mean_variance.py           # min_variance_weights, max_sharpe_weights, mean_variance_weights (cvxpy)
└── requirements.txt
```

## 4. Dataset Preparation

The `data/` directory is git-ignored. Run [notebooks/01_data_pipeline.ipynb](notebooks/01_data_pipeline.ipynb) once to build it, or call the functions directly from the repository root:

```python
from src.data.input import download_fred_md, download_etf_prices
from src.data.process import clean_fred_md

download_fred_md("data/raw/fred_md.csv")
download_etf_prices("data/raw/etf_prices.csv")
clean_fred_md("data/raw/fred_md.csv", remove_group_six=True, data_path="data/processed/fred_md.pkl", tcode_path="data/processed/fred_md_tcodes.pkl")
```

`data/processed/` must exist before `clean_fred_md` writes to it. The download functions create their own directories, but `clean_fred_md` does not.

### 4.1 FRED-MD (macroeconomic panel)

- **Source**: [FRED-MD](https://www.stlouisfed.org/research/economists/mccracken/fred-databases), Federal Reserve Bank of St. Louis (McCracken and Ng, 2016). The URL in `src/data/input.py` is pinned to the **2026-09 vintage**. Update `FRED_MD_URL` to use a newer release.
- **Raw file**: Saved unmodified, including the `Transform:` row of t-codes directly below the header. Dates are in `MM/DD/YYYY` format.
- **Cleaning** (`clean_fred_md`):
    1. Splits off the t-code row and indexes the panel by month-start date.
    2. Drops columns that are entirely NaN, and duplicate dates (keeping the latest).
    3. Forward-fills missing values. This naive method is used because any imputation that uses later observations would leak future data.
    4. Removes Group 6 (interest and exchange rates) to replicate the TAA paper. The full panel is still used in the regime analysis via `remove_group_six=False`.
- **Not stored in the pickle**: t-code transformations and standardization. These are applied per window at model time (`apply_tcodes`, `standardize`) so that every window only uses its own rows.

FRED-MD t-codes (`apply_tcodes`):

| t-code | Transformation |
|---|---|
| 1 | Level |
| 2 | First difference |
| 3 | Second difference |
| 4 | Log |
| 5 | First difference of log |
| 6 | Second difference of log |
| 7 | First difference of percent change |

After transformation, `complete_rows` trims the panel to start at the first month where every series is non-NA (March 1992 for the current vintage).

### 4.2 ETF prices

- **Source**: Yahoo Finance via `yfinance`. The download uses `auto_adjust=True`, so prices are adjusted for dividends and splits.
- **Tickers**: SPY, XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY.
- **Range**: 2000-01-01 to 2026-01-01 (daily).
- **Raw file**: `data/raw/etf_prices.csv` with `(field, ticker)` MultiIndex columns. Read it back with:

```python
daily = pd.read_csv("data/raw/etf_prices.csv", header=[0, 1], index_col=0, skiprows=[2], parse_dates=True)
```

- **Monthly resampling**:
    - `month_end_close`: last close of each month. Used for decisions (signal at the month-end close of month *t*).
    - `month_start_open`: first open of each month. Used for execution (filled at the month-start open of month *t+1*).

  Do not resample a month that has not finished yet, as the last available bar would be labelled as the month-end.

### 4.3 Fama-French factors

- **Source**: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), Fama/French 5 Factors (2x3), monthly. Saved manually as `data/processed/fama_french_five_factor.csv`, with a `YYYYMM` date column and returns in percent.
- **Loading**: `load_fama_french` converts the percentages to decimals and labels each row with the end of the month it covers (`202608` is 2026-08-31). This is the observation date, not the release date.
- **Release timing**: a month's factors are published after its month-end. With a release lag of 1, the September factors are first usable at the 31 Oct close. `align_to_publication` moves them to that date together with the macro row and ETF returns of the same month (Section 4.4).

### 4.4 Aligning the model inputs

Every dataset stays indexed by its **observation date** (the month-end of the month it measures) until the last step. Only `align_to_publication` moves dates, and the model does no date shifting or reindexing.

1. **Load** the macro panel, the Fama-French factors and the daily prices. A FRED-MD row is labelled with the month it measures: the row labelled 1 July holds July data (in the 2026-09 vintage the April 2020 unemployment spike to 14.8% is in the 1 Apr 2020 row), so move it to its observation month-end with `+ pd.offsets.MonthEnd(0)` (1 Jul → 31 Jul). The factors are already labelled by observation month-end.
2. **`release_schedule(macro_panel.index, release_lag)`** returns a frame indexed by `observation_date` with each month's `publication_date` (the month-end close at which it is known) and `decision_date` (the next open). July data is released in mid-August, so with `release_lag=1` the 31 Jul row is published at the 31 Aug close and traded at the 1 Sep open.
    - The dates passed in only choose which months become rows. The timing comes from `release_lag` alone, so the macro and factor indexes give the same publication date for a shared month.
    - Pass `macro_panel.index`: the macro panel must have no NaN rows, and the factors start earlier (1963). If the factors ever end before the macro panel, pass `macro_panel.index.intersection(factors.index)`, since the factors must have no NaN rows either.
    - One schedule is shared by the macro panel, factors and returns. If the macro and factor release lags ever differ, use the larger one, because a month's row is only usable once both are published.
3. **`price_timeline(daily)`** returns a frame indexed by `observation_date` (the month-end close) with each month's `close_price` and calendar-month `close_return`, and the `forward_return` from the next month-start open to the one after (the holding month after that close).
4. **`align_to_publication(macro_panel, factors, close_returns, schedule)`** pairs the macro row, factors and close returns of the same month, so the factors are regressed on the same month's ETF returns. It then indexes all three by `publication_date`. The rows are the schedule's months, so the macro history before the first ETF price is kept, with NaN returns.

`RollingRegimeFactorModel` requires the three frames to share this index and raises otherwise. Its results are dated by `publication_date`, and the `forward_return` of the `price_timeline` row with the same date is the realised holding-month return.

With a release lag of 1, the forecast dated at the 28 Feb close sees January macro and factor data and holds March, so the regime probabilities are forecast `steps=2` months ahead.
