from src.evaluation.sweep import log_axis

# Regime model configs (same as 02_taa_regime_model)
FOUR_YEARS = 48
VARIANCE_THRESHOLD = 0.95
N_REGIMES = 3
SEED = 42
WINSORIZE = 0.005
PREMIA_WINDOW_TYPE = "expanding"

# Factor model configs (same as 04_spo_plus_mvo)
FACTORS = ["market_risk_premium", "smb", "hml", "rmw", "cma"]
RELEASE_LAG = 1
STEPS = 2
MIN_REGIME_MONTHS = 12
COV_WINDOW_TYPE = "expanding"
COV_WINDOW = 48
COV_LEDOIT_WOLF = True
BACKTEST_START = "2000-01-01"

# SPO+ training configs
SPO_WINDOW_TYPE = "expanding"
SPO_WINDOW = 48

# Sweep configs
EVAL_COST = 0.001 # 10 bp per unit of turnover, charged to every permutation whatever its turnover_cost
N_JOBS = -1 # every logical CPU; on hyperthreaded instances (e.g. c7i) the physical core count gives slightly more throughput
VERBOSE = 10 # joblib progress messages: 0 for none, 10 for one line per finished permutation
STABILITY_K = 2.0 # dispersion penalty k: plateau_score = region mean - k * region std
N_SIDE = 5 # new linear values between each chosen value and its nearer coarse neighbour in the targeted sweep
CHECKPOINT_ROOT = "models/sweeps"

# Sweep axes: ordered lists, as neighbours are defined on their order (see make_grid)
# Second coarse sweep (about 2,160 permutations). The first one's gamma (up to 100) and lambda_2 (up to 0.064, 64 times EVAL_COST) froze the portfolio in mostly cash,
COARSE_AXES = {
    "premia_span": [12, 24, 36, 48, 60, None], # 12-month steps; half-life h is span 2.9h, so a separate half-life axis repeats the spans
    "premia_halflife": [None],
    "include_alpha": [False, True],
    "risk_aversion": log_axis(1, 20, 5),
    "weight_penalty": log_axis(1e-3, 5e-3, 5, include_zero=True), # lambda_1: 0 to 0.005, a guard against concentration
    "turnover_cost": log_axis(1e-3, 5e-3, 5, include_zero=True) # lambda_2: 0 to 0.005, a guard against excessive turnover comparable to EVAL_COST
}
TARGETED_AXES = { # 625 permutations, linear on round values around the region good on both Sharpe and within-region distance (see "Choosing the Targeted Axes" in 06_spo_second_sweep)
    "premia_span": [60, 120, 180, 240, None], # fills the gap between span 60 and the simple mean, the largest span step distance
    "premia_halflife": [None],
    "include_alpha": [True], # also removes the alpha flip, the largest part of the coarse neighbour distance
    "risk_aversion": [0.5, 1.0, 1.5, 2.0, 2.5],
    "weight_penalty": [0.002, 0.004, 0.006, 0.008, 0.01], # distance still fell at 0.005, the edge of the coarse axis
    "turnover_cost": [0.002, 0.003, 0.004, 0.005, 0.006] # from the distance minimum to past the Sharpe maximum
}
SMOKE_AXES = { # 4 permutations, to check a new machine's setup before the coarse sweep
    "premia_span": [None],
    "premia_halflife": [None],
    "include_alpha": [True],
    "risk_aversion": [8.0, 32.0],
    "weight_penalty": [0.0],
    "turnover_cost": [0.0, 0.01]
}

# Input files, relative to the repo root (all gitignored, so copy them to a new machine by hand)
FRED_PATH = "data/processed/fred_md.pkl"
TCODES_PATH = "data/processed/fred_md_tcodes.pkl"
FAMA_FRENCH_PATH = "data/processed/fama_french_five_factor.csv"
ETF_PRICES_PATH = "data/raw/etf_prices_train.csv"
ETF_PRICES_TEST_PATH = "data/raw/etf_prices_test.csv" # out-of-sample prices, only used to evaluate the chosen candidates, never in a sweep
ASSET_PRICES_PATH = "data/raw/asset_prices_train.csv" # the 20 single stocks, used only to evaluate the candidates chosen on the ETFs
ASSET_PRICES_TEST_PATH = "data/raw/asset_prices_test.csv"

PREMIA_KWARGS = dict(
    factor_names=FACTORS,
    min_regime_months=MIN_REGIME_MONTHS,
    window_type=PREMIA_WINDOW_TYPE,
    window_size=FOUR_YEARS,
    threshold=VARIANCE_THRESHOLD,
    n_regimes=N_REGIMES,
    random_state=SEED,
    steps=STEPS,
    winsorize=WINSORIZE
)

# Fixed settings each stage's checkpoints were made with, so a resumed sweep cannot mix results from different settings
PREMIA_CHECKPOINT_CONFIG = {**PREMIA_KWARGS, "release_lag": RELEASE_LAG, "fred_path": FRED_PATH, "fama_french_path": FAMA_FRENCH_PATH}
SPO_CHECKPOINT_CONFIG = {
    **PREMIA_CHECKPOINT_CONFIG,
    "spo_window_type": SPO_WINDOW_TYPE,
    "spo_window": SPO_WINDOW,
    "cov_window_type": COV_WINDOW_TYPE,
    "cov_window": COV_WINDOW,
    "cov_ledoit_wolf": COV_LEDOIT_WOLF,
    "etf_prices_path": ETF_PRICES_PATH
}


# ===============
# First Sweep
# ===============
# Axes and checkpoints of the first sweep, analysed in 05_spo_parameter_sweep. Its gamma and lambda_2 froze the portfolio in mostly cash
FIRST_SWEEP_CHECKPOINT_ROOT = "models/first_sweep/sweeps"
FIRST_COARSE_AXES = {
    "premia_span": log_axis(12, 60, 5, is_integer=True) + [None],
    "premia_halflife": log_axis(12, 60, 5, is_integer=True) + [None],
    "include_alpha": [False, True],
    "risk_aversion": log_axis(1, 100, 5),
    "weight_penalty": log_axis(1e-4, 1e-1, 5, include_zero=True),
    "turnover_cost": log_axis(1e-3, 6.4e-2, 5, include_zero=True)
}
FIRST_TARGETED_AXES = { # 625 permutations, linear on round values around the best coarse Sharpe region (see "Choosing the Targeted Axes" in 05_spo_parameter_sweep)
    "premia_span": [24, 30, 36, 42, 48], # covers the stable spans 27 and 40, and half-life 12 (span 34.6)
    "premia_halflife": [None],
    "include_alpha": [True],
    "risk_aversion": [60.0, 80.0, 100.0, 120.0, 140.0],
    "weight_penalty": [0.0, 0.05, 0.1, 0.15, 0.2],
    "turnover_cost": [0.04, 0.05, 0.06, 0.07, 0.08]
}
