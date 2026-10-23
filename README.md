# Regime-Aware Portfolio Optimization with SPO Loss

## 1. Overview

This project builds a regime-aware tactical asset allocation (TAA) strategy for US sector ETFs. Macroeconomic regimes are detected from the FRED-MD panel, and the regime forecasts are then used as inputs to a portfolio optimization step trained with a Smart Predict-then-Optimize (SPO) loss.

The pipeline has four stages:

1. **Data pipeline**: Download the FRED-MD monthly macroeconomic panel and daily adjusted OHLCV prices for SPY and the nine SPDR sector ETFs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY). The data is then cleaned and made point-in-time.
2. **Regime detection**: Replicates the two-step k-means regime model of Oliveira et al. (2026):
    - FRED-MD series are transformed using their t-codes and reduced with PCA, fitted on expanding or sliding windows so that each month only uses data available at that date.
    - L2 k-means with `k=2` separates outlier months (Regime 0).
    - Spherical k-means with `k=5` splits the remaining months into Regimes 1 to 5.
    - Regime ids are carried across refits by matching labels on overlapping months. Transition matrices give next-month regime probabilities.
3. **Regime-weighted forecast**: On the same window, each ETF's excess return is regressed on the Fama-French five factors. The mean factor return in each regime, weighted by the next-month regime probabilities, gives a forecast of each ETF's next-month excess return.
4. **Portfolio optimization** (in progress): Turns the forecast and a trailing sample covariance into long-only weights (min-variance, max-Sharpe or mean-variance utility) with cvxpy, using month-end closes for decisions and next month-start opens for execution. The SPO+ loss is still to come.

Point-in-time correctness is applied throughout. Missing values are forward-filled rather than imputed with future data, transformations and standardization only use rows inside each window, and FRED-MD releases are lagged by one month to match their publication dates.

## 2. Setup

Requires Python 3.11+ (pinned versions of NumPy 2.4 and SciPy 1.17 do not support older versions).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Dependencies (`requirements.txt`): `numpy`, `pandas`, `yfinance`, `matplotlib`, `scikit-learn`, `scipy`, `cvxpy`.

The notebooks call `os.chdir('..')` in their first cell so that `src.*` imports and the `data/` and `models/` paths resolve from the repository root. Launch Jupyter from the repository root or from `notebooks/`.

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
│   └── 03_regime_regression_mvo.ipynb # Regime-weighted Fama-French forecast + max-Sharpe backtest (in progress)
├── src/
│   ├── data/
│   │   ├── input.py                   # download_fred_md, download_etf_prices
│   │   ├── process.py                 # load_fred_md, clean_fred_md, load_fama_french
│   │   ├── transformations.py         # t-codes, standardization, monthly resampling, price alignment, align_to_release
│   │   └── fred_md_groups.py          # The 8 FRED-MD variable groups (from the FRED-MD appendix)
│   ├── model/
│   │   ├── pca.py                     # StaticPCA, RollingPCA
│   │   ├── kmeans.py                  # BaseKMeans, RollingKMeans, RollingPCAKMeans, RollingRegimeFactorModel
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
- **Release timing**: a month's factors are published after its month-end, so `align_to_release` moves each row forward by `release_lag` month-ends. With the default of 1, the September factors are first usable at the 31 Oct close. Rows that move together, such as the factors and the ETF returns of the same month, stay paired.

### 4.4 Aligning macro data to prices

A FRED-MD row labelled 1 August covers July and is released in mid-August, so it cannot be used at the July month-end close. `align_to_prices` shifts each FRED-MD label forward by one month-end (1 Jul → 31 Jul) and keeps only the dates present in both the panel and the price index. As a result, each release is first used on the earliest month-end at which it was actually available.
