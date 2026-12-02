import os

import pandas as pd

from src.data.process import load_fama_french
from src.data.transformations import align_to_publication, apply_tcodes, complete_rows, price_timeline, release_schedule, trade_timeline
from src.model.regime_factor import RollingRegimePremia
from src.model.regime_spo_plus import RollingRegimeSPOPlus
from src.portfolio_optimization.covariance import RollingCovariance
from src.portfolio_optimization.spo_plus import DecisionParams
from src.evaluation.sweep import make_grid, premia_exclusive, refine_axes, run_sweep
from src.evaluation.sweep_analysis import common_report_dates, neighbour_pairs, neighbour_stability, neighbour_weight_distance, sweep_performance
from regime_spo_ec2_script.configs import BACKTEST_START, COV_LEDOIT_WOLF, COV_WINDOW, COV_WINDOW_TYPE, ETF_PRICES_PATH, ETF_PRICES_TEST_PATH, EVAL_COST, FAMA_FRENCH_PATH, FRED_PATH, N_JOBS, N_SIDE, PREMIA_CHECKPOINT_CONFIG, PREMIA_KWARGS, RELEASE_LAG, SPO_CHECKPOINT_CONFIG, SPO_WINDOW, SPO_WINDOW_TYPE, STABILITY_K, TCODES_PATH, VERBOSE

if os.name == "nt":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count())) #stops loky calling wmic (missing on recent Windows) to count physical cores

def load_sweep_inputs(is_test_included:bool=False, prices_path:str=ETF_PRICES_PATH, test_prices_path:str=ETF_PRICES_TEST_PATH) -> dict:
    """
    Load and align the data every sweep permutation shares, from the files at FRED_PATH, TCODES_PATH, FAMA_FRENCH_PATH and ETF_PRICES_PATH (run from the repo root).
    
    Inputs:
    - is_test_included: whether the out-of-sample prices at test_prices_path are appended after the training prices, to evaluate chosen candidates.
    Every model is rolling and point in time, so the decisions on the training dates do not change. Keep False for sweeps.
    - prices_path: training prices of the assets, ETF_PRICES_PATH by default. Use ASSET_PRICES_PATH for the 20 single stocks.
    - test_prices_path: out-of-sample prices of the same assets, ETF_PRICES_TEST_PATH by default. Use ASSET_PRICES_TEST_PATH for the 20 single stocks.
    
    Outputs:
    - Dict with "aligned_macro" and "aligned_factors" (inputs of RollingRegimePremia.backtest), "aligned_returns" (calendar-month asset returns, the third input
    of RollingRegimeFactorModel.backtest), "holding_returns" (realised returns of each decision) and "covariance_model" (backtested RollingCovariance),
    the last two being the inputs of RollingRegimeSPOPlus.backtest.
    """
    fred = pd.read_pickle(FRED_PATH)
    tcodes = pd.read_pickle(TCODES_PATH)
    macro_panel = complete_rows(apply_tcodes(fred, tcodes))
    macro_panel.index = pd.DatetimeIndex(macro_panel.index + pd.offsets.MonthEnd(0), name="observation_date")
    
    factors = load_fama_french(FAMA_FRENCH_PATH)
    daily = pd.read_csv(prices_path, header=[0, 1], index_col=0, skiprows=[2], parse_dates=True)
    if is_test_included:
        test_daily = pd.read_csv(test_prices_path, header=[0, 1], index_col=0, skiprows=[2], parse_dates=True)
        daily = pd.concat([daily, test_daily])
    
    schedule = release_schedule(macro_panel.index, RELEASE_LAG)
    close_returns = price_timeline(daily)["close_return"]
    holding_returns = trade_timeline(daily)["holding_return"]
    aligned_macro, aligned_factors, aligned_returns = align_to_publication(macro_panel, factors, close_returns, schedule)
    
    covariance_model = RollingCovariance(COV_WINDOW_TYPE, COV_WINDOW, COV_LEDOIT_WOLF).backtest(close_returns.dropna()) #first row of close_returns is NaN
    output = {
        "aligned_macro": aligned_macro, 
        "aligned_factors": aligned_factors, 
        "aligned_returns": aligned_returns, 
        "holding_returns": holding_returns, 
        "covariance_model": covariance_model
    }
    return output

def make_fine_axes(axes:dict[str, list], grid:pd.DataFrame, stability:pd.DataFrame) -> dict[str, list]:
    """
    Linear axes of the targeted sweep around the coarse permutation with the best plateau_score (see refine_axes).
    
    Inputs:
    - axes: the coarse axes, e.g. COARSE_AXES.
    - grid: the coarse grid returned by sweep_regime_spo.
    - stability: the coarse stability table returned by evaluate_sweep, with a plateau_score column on the same index as grid.
    
    Outputs:
    - Refined axes for sweep_regime_spo, with N_SIDE new values between each centre value and its nearer coarse neighbour.
    """
    centre = grid.loc[stability["plateau_score"].idxmax()].to_dict()
    print("centre:", centre)
    return refine_axes(axes, centre, N_SIDE)

def sweep_regime_spo(axes:dict[str, list], inputs:dict, checkpoint_dir:str|None=None, n_jobs:int=N_JOBS, verbose:int=VERBOSE) -> tuple[pd.DataFrame, list]:
    """
    Backtest RollingRegimePremia once per premia setting of axes (stage 1), then RollingRegimeSPOPlus at every permutation of axes (stage 2).
    The regime premia depend only on the premia weighting, so each SPO+ permutation reads the backtested premia model of its (premia_span, premia_halflife).
    
    Inputs:
    - axes: values of each swept parameter, e.g. COARSE_AXES. Must contain premia_span, premia_halflife, include_alpha, risk_aversion, weight_penalty and turnover_cost.
    - inputs: shared data from load_sweep_inputs.
    - checkpoint_dir: folder of this sweep's checkpoints, e.g. f"{CHECKPOINT_ROOT}/coarse". Stage 1 saves to its premia subfolder and stage 2 to its spo subfolder,
    so a rerun loads finished permutations instead of backtesting them again. None does not checkpoint.
    - n_jobs: number of worker processes (see run_sweep).
    - verbose: joblib progress messages (see run_sweep).
    
    Outputs:
    - grid: every permutation of axes, one row per permutation.
    - weights_list: the weights of each permutation in grid row order, or an error message string for a permutation whose backtest raised.
    """
    premia_checkpoint_dir = None if checkpoint_dir is None else os.path.join(checkpoint_dir, "premia")
    spo_checkpoint_dir = None if checkpoint_dir is None else os.path.join(checkpoint_dir, "spo")
    
    premia_axes = {name: axes[name] for name in ["premia_span", "premia_halflife"]}
    premia_grid = make_grid(premia_axes, premia_exclusive)
    premia_models = run_sweep(RollingRegimePremia, premia_grid, lambda row: {**PREMIA_KWARGS, **row}, (inputs["aligned_macro"], inputs["aligned_factors"]), n_jobs=n_jobs, checkpoint_dir=premia_checkpoint_dir, checkpoint_config=PREMIA_CHECKPOINT_CONFIG, verbose=verbose)
    regime_premia = {(row["premia_span"], row["premia_halflife"]): model for row, model in zip(premia_grid.to_dict(orient="records"), premia_models)}
    
    def build_kwargs(row:dict) -> dict:
        params = DecisionParams(row["risk_aversion"], row["weight_penalty"], row["turnover_cost"])
        return dict(params=params, regime_premia=regime_premia[(row["premia_span"], row["premia_halflife"])], include_alpha=row["include_alpha"], window_type=SPO_WINDOW_TYPE, window_size=SPO_WINDOW)
    
    grid = make_grid(axes, premia_exclusive)
    weights_list = run_sweep(RollingRegimeSPOPlus, grid, build_kwargs, (inputs["holding_returns"], inputs["covariance_model"]), collect=lambda model: model.weights, order_by="risk_aversion", n_jobs=n_jobs, checkpoint_dir=spo_checkpoint_dir, checkpoint_config=SPO_CHECKPOINT_CONFIG, verbose=verbose)
    failed = [(row, result) for row, result in enumerate(weights_list) if isinstance(result, str)]
    print(f"{len(grid)} permutations, {len(failed)} failed", failed)
    return grid, weights_list

def evaluate_sweep(axes:dict[str, list], grid:pd.DataFrame, weights_list:list, holding_returns:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Net performance of every permutation, and the grid with its neighbour stability (Sharpe) and neighbour weight distance."""
    report_dates = common_report_dates(weights_list, BACKTEST_START)
    print(f"scored from {report_dates[0].date()} to {report_dates[-1].date()} ({len(report_dates)} decisions)")
    performance = sweep_performance(grid, weights_list, holding_returns, report_dates, EVAL_COST)
    pairs = neighbour_pairs(grid, axes)
    stability = neighbour_stability(performance["Sharpe"], pairs, STABILITY_K)
    stability["neighbour_weight_distance"] = neighbour_weight_distance(weights_list, pairs, report_dates)
    return performance, pd.concat([grid, stability], axis=1)
