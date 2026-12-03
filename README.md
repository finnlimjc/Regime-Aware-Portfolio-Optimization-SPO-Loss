# Regime-Aware Portfolio Optimization with SPO Loss

## 1. Overview

This project builds a regime-aware tactical asset allocation (TAA) strategy for US sector ETFs. Macroeconomic regimes are detected from the FRED-MD panel. The regime probabilities weight Fama-French factor premia into a regime-weighted expected return for each ETF, and that return feeds a mean-variance portfolio decision. The map from premia to expected returns is trained with a Smart Predict-then-Optimize (SPO+) loss, so it is fitted for decision quality rather than prediction error. The decision parameters are chosen by parameter sweeps on the training period (2000 to 2024), and the chosen candidates are then tested on held-out prices (2025 to 2026) against an OLS baseline and an equal-weight portfolio.

The pipeline has seven stages:

1. **Data pipeline**: Download the FRED-MD monthly macroeconomic panel and daily adjusted OHLCV prices for SPY and the nine SPDR sector ETFs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY). The prices are downloaded once and split into a training file (to 31 Dec 2024) and a test file (from 1 Jan 2025). The data is then cleaned and made point-in-time.
2. **Regime detection**: Adapts the two-step k-means regime model of Oliveira et al. (2026):
    - FRED-MD series are transformed using their t-codes, winsorised at 0.5% and 99.5% within each window, and reduced with PCA to 95% of the variance. Everything is fitted on 48-month expanding windows, so each month only uses data available at that date.
    - L2 k-means with `k=2` separates outlier months (Regime 0).
    - Spherical k-means with `k=3` splits the remaining months into Regimes 1 to 3. The paper uses `k=5`. Here, `k=3` was chosen because the regimes stay more stable across k-means seeds ([notebooks/02_taa_regime_model.ipynb](notebooks/02_taa_regime_model.ipynb)).
    - Each window is refitted from scratch, and `backtest` keeps only the label of the window's last month. The first label therefore appears after `window_size` months (months before it are `-1`), and later windows never revise a month's label. The overlay charts forward-fill these monthly labels to daily dates.
    - Regime ids are carried across refits by matching labels on overlapping months. Each new cluster takes the id of the previous window's regime it shares the most months with, using a one-to-one assignment that maximises the overlap. Regime 0 is the smaller L2 cluster of each window, so it is recomputed every window rather than being a fixed cluster. Transition matrices propagate the latest regime probabilities `steps=2` months ahead, to the month the portfolio is held.
3. **Regime-weighted expected returns**: On the same window, each ETF's excess return (return minus the Fama-French risk-free rate) is regressed on the same month's Fama-French five factors, and regime labels are paired with the factor month they measure. Each regime's mean factor return is computed as a simple mean, or exponentially weighted with `premia_span` or `premia_halflife`. Weighting these by the holding-month regime probabilities gives each ETF's regime-weighted expected excess return over the holding month. The risk-free rate is subtracted because the factors are themselves excess returns (the market factor is Mkt − RF). The betas are therefore the standard Fama-French loadings, and the forecast is an expected excess return. Cash still earns zero in the decision. Only the regime probabilities are projected forward: **the betas and premia are historical estimates, assumed to hold until the end of the holding month**.
4. **Portfolio optimization**: Turns the expected returns and a trailing covariance into long-only weights with cvxpy, using min-variance, max-Sharpe or mean-variance utility. The covariance is a 48-month expanding Ledoit-Wolf estimate. Each decision uses the data published by a month-end close and is filled at the next month-start open.
5. **SPO+ training**: Replaces the OLS map from factor premia to expected returns with one trained on the SPO+ loss of the mean-variance decision it leads to. The forecast is still an intercept plus a linear map of the premia, but its coefficients are chosen for the quality of the resulting portfolio. The decision maximises the forecast return of the weights, minus a variance penalty scaled by γ, a squared-weight penalty scaled by λ₁ and a turnover penalty scaled by λ₂ on the change from the previous weights. The weights are long-only and sum to at most 1, with the rest held in cash. The SPO+ fit is a single convex problem in cvxpy, solved through the Lagrange dual of the decision (Section 5). The features are the regime-blended premia of stage 3, and each sample uses the premia and regime probabilities of its own window. The intercept and the map are refitted at each decision on an expanding window of at least 48 closed trades.
6. **Parameter sweeps**: Backtest every permutation of the premia weighting, `include_alpha`, γ, λ₁ and λ₂ on the training prices only. Permutations are scored on Sharpe net of a 10 bp trading cost, and on how stable that Sharpe is across neighbouring permutations (Section 6).
7. **Candidate evaluation**: Backtest the three chosen candidates on the training and test prices together, and compare them with the same decision run on the OLS forecasts of stage 3 and with an equal-weight portfolio (Section 7).

Point-in-time correctness is applied throughout. Missing values are forward-filled rather than imputed with future data. Transformations, winsorising and standardization only use rows inside each window. FRED-MD and Fama-French months are only used once they become available, and SPO+ only trains on trades that have closed before the decision is filled.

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
├── data/                                  # Not tracked by git; created by notebook 01
│   ├── raw/
│   └── processed/
│       └── fama_french_five_factor.csv    # Monthly Fama/French 5 factors (2x3), saved manually
├── models/                                # Not tracked by git
│   ├── sweeps/{coarse,targeted}/          # Sweep checkpoints, one premia/ and one spo/ folder per stage
├── notebooks/
│   ├── 01_data_pipeline.ipynb             # Download, split, clean and inspect the datasets
│   ├── 02_taa_regime_model.ipynb          # PCA + two-step k-means regime detection, seed stability and the choice of k
│   ├── 03_regime_regression_mvo.ipynb     # Regime-weighted Fama-French expected returns and mean-variance backtests
│   ├── 04_spo_plus_mvo.ipynb              # SPO+ trained forecasts vs the OLS betas of notebook 03, with decision diagnostics
│   ├── 05_spo_parameter_sweep.ipynb       # First sweep: coarse and targeted, analysis and why it was abandoned
│   ├── 06_spo_second_sweep.ipynb          # Second sweep: coarse and targeted, stability analysis and the three candidates
│   └── 07_candidate_backtests.ipynb       # Candidates in-sample and out-of-sample, against OLS and equal weight
├── regime_spo_ec2_script/
│   ├── README.md                          # How to run the sweeps on an AWS EC2 instance
│   ├── configs.py                         # Fixed settings and sweep axes shared by the sweeps and notebooks 05 to 07
│   ├── regime_spo_sweep.py                # Load the sweep inputs, run a sweep, evaluate it
│   ├── run_sweep.py                       # Command-line entry point: --stage smoke | coarse | targeted
│   └── model-training-vpc.yaml            # CloudFormation template for the network and the instance
├── src/
│   ├── data/
│   │   ├── input.py                       # Download FRED-MD, USREC and daily prices; split one download into train and test
│   │   ├── process.py                     # Load and clean FRED-MD, load USREC and the Fama-French factors
│   │   ├── transformations.py             # t-codes, standardization, monthly prices, release and trade timing, backtest dates
│   │   └── fred_md_groups.py              # The 8 FRED-MD variable groups (from the FRED-MD appendix)
│   ├── model/
│   │   ├── pca.py                         # PCA fitted once or on rolling windows
│   │   ├── kmeans.py                      # Two-step k-means regimes, label matching across refits, transition forecasts
│   │   ├── regime_factor.py               # Point-in-time regime factor premia and regime-weighted expected returns
│   │   ├── regime_spo_plus.py             # SPO+ forecasts trained on the regime premia, with the mean-variance decision
│   │   ├── fama_french.py                 # Factor betas, regime factor premia and regime-weighted expected returns
│   │   └── time_splits.py                 # Sliding and expanding window generators
│   ├── evaluation/
│   │   ├── regime_analysis.py             # Group indices, regime averages, seed stability, heatmap / overlay / boxplot charts
│   │   ├── performance.py                 # Performance summary, cumulative return and weight charts
│   │   ├── sweep.py                       # Parameter grids, checkpointed parallel sweeps
│   │   └── sweep_analysis.py              # Net returns, neighbour stability, neighbour weight distance, sweep charts
│   └── portfolio_optimization/
│       ├── mean_variance.py               # Min-variance, max-Sharpe and mean-variance weights (cvxpy)
│       ├── covariance.py                  # Rolling sample or Ledoit-Wolf covariance
│       └── spo_plus.py                    # SPO+ loss, regret, SPO+ fit and its rolling backtest
└── requirements.txt
```

## 4. Dataset Preparation

The `data/` directory is git-ignored. Run [notebooks/01_data_pipeline.ipynb](notebooks/01_data_pipeline.ipynb) once to build it. Note that `data/processed/` must exist before `clean_fred_md` writes to it. The download functions create their own directories, but `clean_fred_md` does not.

### 4.1 FRED-MD (macroeconomic panel)

- **Source**: [FRED-MD](https://www.stlouisfed.org/research/economists/mccracken/fred-databases), Federal Reserve Bank of St. Louis (McCracken and Ng, 2016). The URL in `src/data/input.py` is pinned to the **2026-10 vintage**, whose last row is September 2026. Update `FRED_MD_URL` to use a newer release.
- **Raw file**: Saved unmodified, including the `Transform:` row of t-codes directly below the header. Dates are in `MM/DD/YYYY` format.
- **Cleaning** (`clean_fred_md`):
    1. Splits off the t-code row and indexes the panel by month-start date.
    2. Drops columns that are entirely NaN, and duplicate dates (keeping the latest).
    3. Forward-fills missing values. This naive method is used because any imputation that uses later observations would leak future data.
    4. Removes Group 6 (interest and exchange rates) to replicate the TAA paper. The full panel is still used in the regime analysis via `remove_group_six=False`.
- **Not stored in the pickle**: the t-code transformations are applied when the panel is loaded.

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

### 4.2 Prices

- **Source**: Yahoo Finance via `yfinance`. The download uses `auto_adjust=True`, so prices are adjusted for dividends and splits.
- **Tickers**: SPY, XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY. Notebook 01 also downloads 20 single stocks and SHV (a short-term Treasury ETF), which are not yet part of the results.
- **Train and test split**: Each universe is downloaded once, from 2000-01-01 to 2026-12-01, and `split_train_test` writes the rows before 2025-01-01 to the training file and the rest to the test file.
- **Raw files**: `(field, ticker)` MultiIndex columns. Read one back with:

```python
daily = pd.read_csv("data/raw/etf_prices_train.csv", header=[0, 1], index_col=0, skiprows=[2], parse_dates=True)
```

  Do not resample a month that has not finished yet, as the last available bar would be labelled as the month-end.

- **Usage**: The sweeps only read the training file (`load_sweep_inputs()`). Notebook 07 appends the test file (`load_sweep_inputs(is_test_included=True)`). Every model is rolling and point-in-time, so the decisions on training dates are unchanged by the appended rows.

### 4.3 NBER recession indicator

- **Source**: FRED series [USREC](https://fred.stlouisfed.org/series/USREC), loaded with `load_usrec`. It is 1 from the month after each NBER peak through the trough.
- **Usage**: Regime analysis in notebook 02 only (recession overlays and seed stability). The trading pipeline never reads it.

### 4.4 Fama-French factors

- **Source**: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), Fama/French 5 Factors (2x3), monthly. Saved manually as `data/processed/fama_french_five_factor.csv`, with a `YYYYMM` date column and returns in percent.
- **Loading**: `load_fama_french` converts the percentages to decimals and labels each row with the end of the month it covers (`202608` is 2026-08-31). This is the observation date, not the release date.
- **Release timing**: a month's factors are published after its month-end. With a release lag of 1, the September factors are first usable at the 31 Oct close. `align_to_publication` moves them to that date together with the macro row and ETF returns of the same month (Section 4.5).

### 4.5 Aligning the model inputs

Every dataset stays indexed by its **observation date** (the month-end of the month it measures) until the last step. Only `align_to_publication` moves dates, and the model does no date shifting or reindexing.

1. **Load** the macro panel, the Fama-French factors and the daily prices. A FRED-MD row is labelled with the month it measures: the row labelled 1 July holds July data (in the 2026-10 vintage the April 2020 unemployment spike to 14.8% is in the 1 Apr 2020 row), so move it to its observation month-end with `+ pd.offsets.MonthEnd(0)` (1 Jul → 31 Jul). The factors are already labelled by observation month-end.
2. **`release_schedule(macro_panel.index, release_lag)`** returns a frame indexed by `observation_date` with each month's `publication_date` and `decision_date` (portfolio adjustments). July data is released in mid-August, so with `release_lag=1` the 31 Jul row is published at the 31 Aug close and traded at the 1 Sep open, where assets are assumed to be held till 1 Oct.
3. **`price_timeline(daily)`** returns a frame indexed by `observation_date` (the month-end close) with each month's `close_price` and calendar-month `close_return`, and the `forward_return` from the next month-start open to the one after (for returns calculation purposes).
4. **`align_to_publication(macro_panel, factors, close_returns, schedule)`** pairs the macro row, factors and close returns of the same month, so the factors are regressed on the same month's ETF returns. It then indexes all three by `publication_date` to reflect the point-in-time perspective.

`RollingRegimeFactorModel` requires the three frames to share this index and raises otherwise. Its results are dated by `publication_date`, and the `forward_return` of the `price_timeline` row with the same date is the realised holding-month return. With a release lag of 1, the forecast dated at the 28 Feb close sees January macro and factor data and holds March, so the regime probabilities are forecast `steps=2` months ahead.

### 4.6 SPO+ timing

The SPO+ models train on the outcome of past trades, so they are indexed by **decision date**, the month start whose first open fills the trade, rather than by publication date. `RollingSPOPlus` and `RollingRegimeSPOPlus` require consecutive month-start dates and raise on month-end input.

1. **`trade_timeline(daily)`** returns a frame indexed by `decision_date` with each trade's `fill_price` (first open of the month), `exit_price` (first open of the next month) and `holding_return`. The last row's `holding_return` is NaN while the trade is still open.
2. **`to_decision_dates(frame)`** moves a frame dated by its publication close to the next day's decision date (28 Feb → 1 Mar), the same rule as `release_schedule`. The regime model and `RollingCovariance` stay on publication dates, and only their outputs are moved when SPO+ reads them.
3. The 1 Mar row then holds the premia and covariance published at the 28 Feb close and the return of the trade filled at the first March open and closed at the first April open, so weights × `holding_return` on the same row is that month's P&L.

A trade is a training sample once it has closed before the decision fills, `exit_date < decision_date`. The 1 Mar trade exits at the 1 Apr open, the same open that fills the 1 Apr trade, whose order is placed before it, so the 1 May decision is the first to train on it. `window_size` therefore counts closed trades: with `window_size=48`, the first trained decision is 49 months after the first trade, and every earlier decision holds equal weight.

## 5. SPO+ Formulation

### 5.1 Decision

With costs $`c = -r`$ (negative holding returns), forecast costs $`\hat c = -\hat r`$ and the weights held before the decision $`w_0`$, the decision on any cost vector is

```math
w^{\ast}(c) = \arg\min_{w \in S}\; c^\top w + g(w), \qquad S = \lbrace w \ge 0,\; \mathbf 1^\top w \le 1 \rbrace,
```

```math
g(w) = \tfrac{\gamma}{2}\, w^\top \Sigma w + \lambda_1 \lVert w \rVert^2 + \lambda_2 \lVert w - w_0 \rVert_1 = \tfrac12\, w^\top Q w + \lambda_2 \lVert w - w_0 \rVert_1, \qquad Q = \gamma \Sigma + 2 \lambda_1 I,
```

where $`\gamma`$ is `risk_aversion`, $`\lambda_1`$ is `weight_penalty` and $`\lambda_2`$ is `turnover_cost`. Any weight left over is held in cash at a zero return.

### 5.2 SPO+ loss

With $`a = c - 2\hat c`$, the SPO+ loss of a forecast is

```math
\ell_{\text{SPO+}}(\hat c, c) = \max_{w \in S} \left\lbrace a^\top w - g(w) \right\rbrace + 2 \hat c^\top w^{\ast} + g(w^{\ast}) - c^\top w^{\ast}, \qquad w^{\ast} = w^{\ast}(c).
```

The oracle decision $`w^{\ast}`$ uses the realised costs only, so it does not depend on the forecast and is computed once per sample.

The inner max is itself an optimisation over $`w`$. Replacing it with its Lagrange dual gives a minimisation:

```math
\max_{w \in S} \left\lbrace a^\top w - g(w) \right\rbrace = \min_{\phi_1 \ge 0,\; \phi_2 \ge 0,\; \lvert u \rvert \le \lambda_2} \; \tfrac12 \left\lVert L^{-1} \left( y + \phi_1 - \phi_2 \mathbf 1 \right) \right\rVert^2 + \phi_2 + u^\top w_0,
```

```math
y = a - u, \qquad Q = L L^\top, \qquad Q^{-1} = L^{-\top} L^{-1}.
```

The dual variables are:

- $`\phi_1`$ (vector) belongs to $`w \ge 0`$.
- $`\phi_2`$ (scalar) belongs to $`\mathbf 1^\top w \le 1`$.
- $`u`$ belongs to the turnover term, with $`\lvert u \rvert \le \lambda_2`$ elementwise.

### 5.3 Training problem

The forecast is the regression $`\hat r_i = b_0 + B x_i`$, i.e. $`\hat c_i = -(b_0 + B x_i)`$, where $`x_i`$ are the features of sample $`i`$. Substituting the dual into the mean loss over the $`n`$ closed trades of the window gives one convex quadratic program, solved jointly over the regression and the dual variables of every sample:

```math
\min_{b_0,\, B,\;\, \phi_{1,i},\, \phi_{2,i} \ge 0,\;\, \lvert u_i \rvert \le \lambda_2} \; \frac{1}{n} \sum_{i=1}^{n} \ell_i,
```

where the loss of sample $`i`$ is

```math
\ell_i = \tfrac{1}{2} \left\lVert L_i^{-1} \left( y_i + \phi_{1,i} - \phi_{2,i} \mathbf 1 \right) \right\rVert^2 + \phi_{2,i} + u_i^\top w_{0,i} + 2 \hat c_i^\top w_i^{\ast} + g_i(w_i^{\ast}) - c_i^\top w_i^{\ast},
```

```math
y_i = c_i - 2 \hat c_i - u_i.
```

Each sample has its own covariance $`\Sigma_i`$ (hence $`L_i`$), its own previous weights $`w_{0,i}`$ and its own oracle decision $`w_i^{\ast}`$. The last two terms, $`g_i(w_i^{\ast}) - c_i^\top w_i^{\ast}`$, do not depend on $`(b_0, B)`$, so they only shift the reported loss. This is `fit_spo_plus`. `fit_regime_spo_plus` uses the regime-blended premia $`x_i = \sum_k P_k\, E_i[f \mid k]`$ as the features.

## 6. Parameter Sweeps

The sweeps choose the premia weighting (`premia_span`), whether the forecast adds the SPO+ intercept (`include_alpha`) and the decision parameters γ (`risk_aversion`), λ₁ (`weight_penalty`) and λ₂ (`turnover_cost`). The regime, covariance and SPO+ window settings stay fixed at the values in [regime_spo_ec2_script/configs.py](regime_spo_ec2_script/configs.py).

### 6.1 Scoring

- **Data**: training prices only (`load_sweep_inputs()`). The scored decisions run from 2008-03-01, the first decision with 48 closed trades, to 2024-11-01, the last trade that closes within the training prices (201 decisions).
- **Net returns**: every permutation is charged `EVAL_COST = 0.001` (10 bp per unit of turnover), whatever its own λ₂. λ₂ only steers the decision, while `EVAL_COST` is the cost actually paid.
- **Score**: annualised Sharpe of the net monthly returns.
- **Stability**: each permutation is compared with its grid neighbours, the permutations one step away on a single axis.
    - `plateau_score`: mean minus 2 × standard deviation of the Sharpe of the permutation and its neighbours. A high value marks a good and flat region rather than an isolated peak.
    - `neighbour_weight_distance`: mean L1 distance between the weights of a permutation and its neighbours, averaged over the decisions. 0 means the same portfolio, and 2 means two long-only portfolios with no holdings in common. `within_region_distance` keeps the span and alpha fixed, and `span_step_distance` changes only the span.

Each backtest takes about one CPU-minute, so the coarse sweeps were run on EC2 (see [regime_spo_ec2_script/README.md](regime_spo_ec2_script/README.md)), checkpointing each permutation so that an interrupted sweep resumes where it stopped.

### 6.2 Sweep Analysis

[notebooks/06_spo_second_sweep.ipynb](notebooks/06_spo_second_sweep.ipynb) keeps the parameters on the scale of monthly returns:

| Stage | Axes | Permutations | Finished |
|---|---|---|---|
| Coarse (log) | span 12 to 60 in 12-month steps or the simple mean, alpha on/off, γ 1 to 20, λ₁ and λ₂ 0 to 0.005 | 2,160 | 2,016 |
| Targeted (linear) | span 60, 120, 180, 240 or the simple mean, alpha on, γ 0.5 to 2.5, λ₁ 0.002 to 0.01, λ₂ 0.002 to 0.006 | 625 | 607 |

The targeted axes surround the coarse region that scored well on both Sharpe and within-region distance: the simple mean with alpha, γ about 1, and λ₁ and λ₂ of 0.002 to 0.005. Failed permutations cluster where the simple mean meets light penalties on both λ₁ and λ₂. Their missing neighbours flatter the `plateau_score` of the cells next to that corner.

Three candidates were picked from the targeted sweep instead of a single point. All use `include_alpha=True`, and the Sharpe is in-sample, net of `EVAL_COST` (equal weight: 0.713 over the same dates):

| Candidate | Span | γ | λ₁ | λ₂ | Sharpe | `plateau_score` | Distance | Why |
|---|---|---|---|---|---|---|---|---|
| Highest Sharpe | Simple mean | 1.0 | 0.002 | 0.006 | 0.744 | 0.411 | 0.655 | Best Sharpe of the sweep with a top-10 `plateau_score`. Sits at the edge of λ₁ (next to the failed corner) and of λ₂ |
| Interior Simple Mean | Simple mean | 1.5 | 0.004 | 0.004 | 0.673 | 0.321 | 0.632 | Away from every axis edge. Tests whether the simple mean holds up without the edge settings |
| Steadiest Span | 180 | 1.5 | 0.002 | 0.005 | 0.578 | 0.391 | 0.448 | Best Sharpe on span 180, with about half the simple mean's span-step distance. Trades Sharpe for a portfolio that changes less with the settings |

## 7. Results (ETFs)

[notebooks/07_candidate_backtests.ipynb](notebooks/07_candidate_backtests.ipynb) backtests each candidate once on the training and test prices together. Each decision is still trained only on trades that closed before it.

- **In-sample**: the sweep's scoring period, 2008-03-01 to 2024-11-01 (201 decisions).
- **Out-of-sample**: 2024-12-01 (the first trade that closes in the test prices) to 2026-11-01 (24 decisions). The last trade closes at the 1 Dec 2026 open.
- **OLS baseline**: the same decision (same γ, λ₁, λ₂, covariance and regime premia) on the OLS forecasts of `RollingRegimeFactorModel`. Only the map from the regime-blended premia to the forecast differs. The OLS targets excess calendar-month returns, while SPO+ trains on holding returns, so part of the gap comes from the target as well as the loss.

All returns are net of transaction cost at 10bps (0.1%). Sharpe uses a zero risk-free rate and any leftover cash earns zero return.

**In-sample (2008-03 to 2024-11)**

| Strategy | Annual return | Annual volatility | Sharpe | Max drawdown | Avg monthly turnover | Avg invested |
|---|---|---|---|---|---|---|
| SPO+: Highest Sharpe | 12.5% | 18.3% | **0.737** | **−30.8%** | 22.3% | 96.5% |
| OLS: Highest Sharpe | 9.0% | 17.8% | 0.574 | −50.6% | 0.3% | 97.8% |
| SPO+: Interior Simple Mean | 10.9% | 17.9% | 0.670 | −40.8% | 28.2% | 96.8% |
| OLS: Interior Simple Mean | 3.6% | 18.8% | 0.286 | −54.2% | 1.1% | 90.7% |
| SPO+: Steadiest Span | 9.0% | 18.3% | 0.564 | −37.5% | 26.1% | 86.8% |
| OLS: Steadiest Span | 5.0% | 20.8% | 0.342 | −52.5% | 1.1% | 97.2% |
| Equal Weight | 10.9% | 16.5% | 0.713 | −46.9% | 0.0% | 100.0% |

**Out-of-sample (2024-12 to 2026-11)**

| Strategy | Annual return | Annual volatility | Sharpe | Max drawdown | Avg monthly turnover | Avg invested |
|---|---|---|---|---|---|---|
| SPO+: Highest Sharpe | **19.3%** | 24.9% | 0.830 | −15.5% | 0.9% | 100.0% |
| OLS: Highest Sharpe | 12.8% | 10.3% | **1.227** | −6.2% | 0.1% | 99.1% |
| SPO+: Interior Simple Mean | 11.5% | 19.1% | 0.661 | −9.9% | 5.1% | 100.0% |
| OLS: Interior Simple Mean | 10.8% | 10.3% | 1.050 | −5.1% | 0.0% | 100.0% |
| SPO+: Steadiest Span | 14.0% | 22.7% | 0.685 | −12.0% | 6.5% | 100.0% |
| OLS: Steadiest Span | 17.0% | 17.5% | 0.981 | −8.5% | 0.0% | 100.0% |
| Equal Weight | 11.4% | 10.0% | 1.129 | −5.4% | 0.0% | 100.0% |