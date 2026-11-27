# Regime-Aware Portfolio Optimization with SPO Loss

## 1. Overview

This project builds a regime-aware tactical asset allocation (TAA) strategy for US sector ETFs. Macroeconomic regimes are detected from the FRED-MD panel, and the regime probabilities weight Fama-French factor premia into a regime-weighted expected return for each ETF, which is the input to a portfolio optimization step trained with a Smart Predict-then-Optimize (SPO) loss.

The pipeline has five stages:

1. **Data pipeline**: Download the FRED-MD monthly macroeconomic panel and daily adjusted OHLCV prices for SPY and the nine SPDR sector ETFs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY). The data is then cleaned and made point-in-time.
2. **Regime detection**: Replicates the two-step k-means regime model of Oliveira et al. (2026):
    - FRED-MD series are transformed using their t-codes and reduced with PCA, fitted on expanding or sliding windows so that each month only uses data available at that date.
    - L2 k-means with `k=2` separates outlier months (Regime 0).
    - Spherical k-means with `k=5` splits the remaining months into Regimes 1 to 5.
    - Each window is refitted from scratch and `backtest` keeps only the label of the window's last month, so the first label appears after `window_size` months (months before it are `-1`) and a month's label is never revised by later windows. The overlay charts forward-fill these monthly labels to daily dates.
    - Regime ids are carried across refits by matching labels on overlapping months: each new cluster takes the id of the previous window's regime it shares the most months with (a one-to-one assignment maximising the overlap). Regime 0 is the smaller L2 cluster of each window, so it is recomputed every window rather than being a fixed cluster. Transition matrices propagate the latest regime probabilities `steps` months ahead, to the month the portfolio is held.
3. **Regime-weighted expected returns**: On the same window, each ETF's excess return (return minus the Fama-French risk-free rate) is regressed on the same month's Fama-French five factors, and regime labels are paired with the factor month they measure. The mean factor return in each regime (simple, or exponentially weighted with `premia_span` or `premia_halflife`), weighted by the holding-month regime probabilities, gives each ETF's regime-weighted expected excess return over the holding month. The risk-free rate is subtracted because the factors are themselves excess returns (the market factor is Mkt − RF), so the betas are the standard Fama-French loadings and the forecast is an expected excess return. Cash still earns zero in the decision. Only the regime probabilities are projected forward: **the betas and premia are historical estimates, assumed to hold until the end of the holding month**.
4. **Portfolio optimization**: Turns the regime-weighted expected returns and a trailing sample covariance into long-only weights (min-variance, max-Sharpe or mean-variance utility) with cvxpy. Each decision uses the data published by a month-end close and is filled at the next month-start open.
5. **SPO+ training**: Replaces the OLS map from factor premia to expected returns, `r_hat = b_0 + B x`, with one trained on the SPO+ loss of the mean-variance decision it leads to, so `b_0` and `B` are chosen for decision quality rather than prediction error. The decision maximises `r_hat'w - (risk_aversion / 2) w'Σw - weight_penalty ||w||² - turnover_cost ||w - w_prev||₁` over long-only weights with `1'w <= max_total_weight`, and the SPO+ fit is a single convex problem in cvxpy, solved through the Lagrange dual of the decision. The features are the regime-blended premia of stage 3, each sample using the premia and regime probabilities of its own window, and `b_0` and `B` are refitted at each decision on an expanding or sliding window of closed trades.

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
├── models/                            # Not tracked by git; pickled regime models from notebook 02
├── notebooks/
│   ├── 01_data_pipeline.ipynb         # Download, clean and inspect the datasets
│   ├── 02_taa_regime_model.ipynb      # PCA + two-step k-means regime detection and analysis
│   ├── 03_regime_regression_mvo.ipynb # Regime-weighted Fama-French expected returns and mean-variance backtests
│   └── 04_spo_plus_mvo.ipynb          # SPO+ trained forecasts vs the OLS betas of notebook 03, with decision diagnostics
├── src/
│   ├── data/
│   │   ├── input.py                   # Download FRED-MD and daily ETF prices
│   │   ├── process.py                 # Load and clean FRED-MD, load the Fama-French factors
│   │   ├── transformations.py         # t-codes, standardization, monthly prices, release and trade timing, backtest dates
│   │   └── fred_md_groups.py          # The 8 FRED-MD variable groups (from the FRED-MD appendix)
│   ├── model/
│   │   ├── pca.py                     # PCA fitted once or on rolling windows
│   │   ├── kmeans.py                  # Two-step k-means regimes, label matching across refits, transition forecasts
│   │   ├── regime_factor.py           # Point-in-time regime factor premia and regime-weighted expected returns
│   │   ├── regime_spo_plus.py         # SPO+ forecasts trained on the regime premia, with the mean-variance decision
│   │   ├── fama_french.py             # Factor betas, regime factor premia and regime-weighted expected returns
│   │   └── time_splits.py             # Sliding and expanding window generators
│   ├── evaluation/
│   │   ├── regime_analysis.py         # Group indices, regime averages, heatmap / overlay / boxplot charts
│   │   └── performance.py             # Performance summary, cumulative return and weight charts
│   └── portfolio_optimization/
│       ├── mean_variance.py           # Min-variance, max-Sharpe and mean-variance weights (cvxpy)
│       ├── covariance.py              # Rolling sample covariance
│       └── spo_plus.py                # SPO+ loss, regret, SPO+ fit and its rolling backtest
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
- **Not stored in the pickle**: t-code transformations must be applied.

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

  Do not resample a month that has not finished yet, as the last available bar would be labelled as the month-end.

### 4.3 Fama-French factors

- **Source**: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), Fama/French 5 Factors (2x3), monthly. Saved manually as `data/processed/fama_french_five_factor.csv`, with a `YYYYMM` date column and returns in percent.
- **Loading**: `load_fama_french` converts the percentages to decimals and labels each row with the end of the month it covers (`202608` is 2026-08-31). This is the observation date, not the release date.
- **Release timing**: a month's factors are published after its month-end. With a release lag of 1, the September factors are first usable at the 31 Oct close. `align_to_publication` moves them to that date together with the macro row and ETF returns of the same month (Section 4.4).

### 4.4 Aligning the model inputs

Every dataset stays indexed by its **observation date** (the month-end of the month it measures) until the last step. Only `align_to_publication` moves dates, and the model does no date shifting or reindexing.

1. **Load** the macro panel, the Fama-French factors and the daily prices. A FRED-MD row is labelled with the month it measures: the row labelled 1 July holds July data (in the 2026-09 vintage the April 2020 unemployment spike to 14.8% is in the 1 Apr 2020 row), so move it to its observation month-end with `+ pd.offsets.MonthEnd(0)` (1 Jul → 31 Jul). The factors are already labelled by observation month-end.
2. **`release_schedule(macro_panel.index, release_lag)`** returns a frame indexed by `observation_date` with each month's `publication_date` and `decision_date` (portfolio adjustments). July data is released in mid-August, so with `release_lag=1` the 31 Jul row is published at the 31 Aug close and traded at the 1 Sep open, where assets are assumed to be held till 1 Oct.
3. **`price_timeline(daily)`** returns a frame indexed by `observation_date` (the month-end close) with each month's `close_price` and calendar-month `close_return`, and the `forward_return` from the next month-start open to the one after (for returns calculation purposes).
4. **`align_to_publication(macro_panel, factors, close_returns, schedule)`** pairs the macro row, factors and close returns of the same month, so the factors are regressed on the same month's ETF returns. It then indexes all three by `publication_date` to reflect the point-in-time perspective.

`RollingRegimeFactorModel` requires the three frames to share this index and raises otherwise. Its results are dated by `publication_date`, and the `forward_return` of the `price_timeline` row with the same date is the realised holding-month return. With a release lag of 1, the forecast dated at the 28 Feb close sees January macro and factor data and holds March, so the regime probabilities are forecast `steps=2` months ahead.

### 4.5 SPO+ timing

The SPO+ models train on the outcome of past trades, so they are indexed by **decision date**, the month start whose first open fills the trade, rather than by publication date. `RollingSPOPlus` and `RollingRegimeSPOPlus` require consecutive month-start dates and raise on month-end input.

1. **`trade_timeline(daily)`** returns a frame indexed by `decision_date` with each trade's `fill_price` (first open of the month), `exit_price` (first open of the next month) and `holding_return`. The last row's `holding_return` is NaN while the trade is still open.
2. **`to_decision_dates(frame)`** moves a frame dated by its publication close to the next day's decision date (28 Feb → 1 Mar), the same rule as `release_schedule`. The regime model and `RollingCovariance` stay on publication dates, and only their outputs are moved when SPO+ reads them.
3. The 1 Mar row then holds the premia and covariance published at the 28 Feb close and the return of the trade filled at the first March open and closed at the first April open, so weights × `holding_return` on the same row is that month's P&L.

A trade is a training sample once it has closed before the decision fills, `exit_date < decision_date`. The 1 Mar trade exits at the 1 Apr open, the same open that fills the 1 Apr trade, whose order is placed before it, so the 1 May decision is the first to train on it. `window_size` therefore counts closed trades: with `window_size=48`, the first trained decision is 49 months after the first trade, and every earlier decision holds equal weight.

## 5. SPO+ Formulation

### 5.1 Decision

With costs $c = -r$ (negative holding returns), forecast costs $\hat c = -\hat r$ and the weights held before the decision $w_0$, the decision on any cost vector is

$$w^*(c) = \arg\min_{w \in S}\; c^\top w + g(w), \qquad S = \{w \ge 0,\; \mathbf 1^\top w \le 1\},$$

$$g(w) = \tfrac{\gamma}{2}\, w^\top \Sigma w + \lambda_1 \lVert w \rVert^2 + \lambda_2 \lVert w - w_0 \rVert_1 = \tfrac12\, w^\top Q w + \lambda_2 \lVert w - w_0 \rVert_1, \qquad Q = \gamma \Sigma + 2 \lambda_1 I,$$

where $\gamma$ is `risk_aversion`, $\lambda_1$ is `weight_penalty` and $\lambda_2$ is `turnover_cost`. Any weight left over is held in cash at a zero return.

### 5.2 SPO+ loss

With $a = c - 2\hat c$, the SPO+ loss of a forecast is

$$\ell_{\text{SPO+}}(\hat c, c) = \max_{w \in S} \left\{ a^\top w - g(w) \right\} + 2 \hat c^\top w^* + g(w^*) - c^\top w^*, \qquad w^* = w^*(c).$$

The oracle decision $w^*$ uses the realised costs only, so it does not depend on the forecast and is computed once per sample.

The inner max is itself an optimisation over $w$. Replacing it with its Lagrange dual gives a minimisation:

$$\max_{w \in S} \left\{ a^\top w - g(w) \right\} = \min_{\phi_1 \ge 0,\; \phi_2 \ge 0,\; \lvert u \rvert \le \lambda_2} \; \tfrac12 \left\lVert L^{-1} \left( y + \phi_1 - \phi_2 \mathbf 1 \right) \right\rVert^2 + \phi_2 + u^\top w_0,$$

$$y = a - u, \qquad Q = L L^\top, \qquad Q^{-1} = L^{-\top} L^{-1}.$$

The dual variables are:

- $\phi_1$ (vector) belongs to $w \ge 0$.
- $\phi_2$ (scalar) belongs to $\mathbf 1^\top w \le 1$.
- $u$ belongs to the turnover term, with $\lvert u \rvert \le \lambda_2$ elementwise.

### 5.3 Training problem

The forecast is the regression $\hat r_i = b_0 + B x_i$, i.e. $\hat c_i = -(b_0 + B x_i)$, where $x_i$ are the features of sample $i$. Substituting the dual into the mean loss over the $n$ closed trades of the window gives one convex quadratic program, solved jointly over the regression and the dual variables of every sample:

$$\min_{b_0,\, B,\;\, \phi_{1,i},\, \phi_{2,i} \ge 0,\;\, \lvert u_i \rvert \le \lambda_2} \; \frac1n \sum_{i=1}^{n} \left[ \tfrac12 \left\lVert L_i^{-1} \left( y_i + \phi_{1,i} - \phi_{2,i} \mathbf 1 \right) \right\rVert^2 + \phi_{2,i} + u_i^\top w_{0,i} + 2 \hat c_i^\top w_i^* + g_i(w_i^*) - c_i^\top w_i^* \right],$$

$$y_i = c_i - 2 \hat c_i - u_i.$$

Each sample has its own covariance $\Sigma_i$ (hence $L_i$), its own previous weights $w_{0,i}$ and its own oracle decision $w_i^*$. The last two terms, $g_i(w_i^*) - c_i^\top w_i^*$, do not depend on $(b_0, B)$, so they only shift the reported loss. This is `fit_spo_plus`. `fit_regime_spo_plus` uses the regime-blended premia $x_i = \sum_k P_k\, E_i[f \mid k]$ as the features.
