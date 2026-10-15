# Regime-Aware Portfolio Optimization with SPO Loss

## 1. Overview

This project builds a regime-aware tactical asset allocation (TAA) strategy for US sector ETFs. Macroeconomic regimes are detected from the FRED-MD panel, and the regime forecasts are then used as inputs to a portfolio optimization step trained with a Smart Predict-then-Optimize (SPO) loss.

The pipeline has three stages:

1. **Data pipeline**: Download the FRED-MD monthly macroeconomic panel and daily adjusted OHLCV prices for SPY and the nine SPDR sector ETFs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY). The data is then cleaned and made point-in-time.
2. **Regime detection**: Replicates the two-step k-means regime model of Oliveira et al. (2026):
    - FRED-MD series are transformed using their t-codes and reduced with PCA, fitted on expanding or sliding windows so that each month only uses data available at that date.
    - L2 k-means with `k=2` separates outlier months (Regime 0).
    - Spherical k-means with `k=5` splits the remaining months into Regimes 1 to 5.
    - Regime ids are carried across refits by matching labels on overlapping months. Transition matrices give next-month regime probabilities.
3. **Portfolio optimization** (in progress): Uses the next-month regime probabilities to allocate across the ETFs, using month-end closes for decisions and next month-start opens for execution.

Point-in-time correctness is applied throughout. Missing values are forward-filled rather than imputed with future data, transformations and standardization only use rows inside each window, and FRED-MD releases are lagged by one month to match their publication dates.

## 2. Setup

Requires Python 3.11+ (pinned versions of NumPy 2.4 and SciPy 1.17 do not support older versions).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Dependencies (`requirements.txt`): `numpy`, `pandas`, `yfinance`, `matplotlib`, `scikit-learn`, `scipy`.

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
│       └── fred_md_group_indices.pkl  # PC1 index per FRED-MD variable group
├── models/                            # Not tracked by git; pickled RollingKMeans models from notebook 02
├── notebooks/
│   ├── 01_data_pipeline.ipynb         # Download, clean and inspect the datasets
│   ├── 02_taa_regime_model.ipynb      # PCA + two-step k-means regime detection and analysis
│   └── 03_portfolio_optimization.ipynb# Regime-aware portfolio optimization (in progress)
├── src/
│   ├── data/
│   │   ├── input.py                   # download_fred_md, download_etf_prices
│   │   ├── process.py                 # load_fred_md, clean_fred_md
│   │   ├── transformations.py         # t-codes, standardization, monthly resampling, price alignment
│   │   └── fred_md_groups.py          # The 8 FRED-MD variable groups (from the FRED-MD appendix)
│   ├── model/
│   │   ├── pca.py                     # StaticPCA, RollingPCA
│   │   ├── kmeans.py                  # BaseKMeans, RollingKMeans (two-step regime detector)
│   │   └── time_splits.py             # sliding_window, expanding_window generators
│   ├── evaluation/
│   │   └── regime_analysis.py         # Group indices, regime averages, heatmap / overlay / boxplot charts
│   └── portfolio_optimization/        # Portfolio optimization (in progress)
└── requirements.txt
```

### Key components

| Module | Component | Purpose |
|---|---|---|
| `src/model/pca.py` | `StaticPCA` | PCA fitted once on the full sample with `fit`. Descriptive only, as it is not point-in-time. Exposes `loadings`, `explained_variance` and `plot_cumulative_variance`. |
| `src/model/pca.py` | `RollingPCA` | Keeps either a fixed `n_components` or enough components to reach a variance `threshold`. `backtest` standardizes and fits PCA on every expanding/sliding window, storing the window's last-row score (`processed_data`), `explained_variance` and `n_retained` at each window end date. `fit` fits only the latest window, as it would be run live. After either call, `fitted_data` holds the scores of every row in the last window, and `transform` projects new rows using that window's scaler and components. |
| `src/model/kmeans.py` | `RollingKMeans` | Two-step k-means on each window. Exposes `labels`, `probabilities`, `next_probabilities`, `transition_matrices`, centroid norms and plotting helpers. |
| `src/evaluation/regime_analysis.py` | `group_indices`, `regime_averages`, `plot_regime_*` | Gives each regime an economic interpretation by using the PC1 index of each FRED-MD variable group, signed so that an anchor series (e.g. `INDPRO`, `PAYEMS`) loads positively. |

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

### 4.3 Aligning macro data to prices

A FRED-MD row labelled 1 August covers July and is released in mid-August, so it cannot be used at the July month-end close. `align_to_prices` shifts each FRED-MD label forward by one month-end (1 Jul → 31 Jul) and keeps only the dates present in both the panel and the price index. As a result, each release is first used on the earliest month-end at which it was actually available.
