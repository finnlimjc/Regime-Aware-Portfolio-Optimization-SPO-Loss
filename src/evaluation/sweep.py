import hashlib
import json
import os
import pickle
from collections.abc import Callable
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

def make_grid(axes:dict[str, list], exclude:Callable[[dict], bool]|None=None) -> pd.DataFrame:
    """
    Every permutation of the axis values, one row per permutation and one column per axis.
    The order of each axis list is the order neighbours are defined on (sweep_analysis.neighbour_pairs): put values in increasing order,
    and place None at the end it is the limit of (e.g. last after the longest span or half-life, since an infinite decay is the simple mean).
    
    Inputs:
    - axes: values of each swept parameter, keyed by parameter name.
    - exclude: function taking one permutation (a dict of axis name -> value) and returning True to drop it, e.g. premia_exclusive. None keeps every permutation.
    Example: axes={"premia_span": [None, 12, 24], "premia_halflife": [None, 6, 12]} has 9 permutations, such as {"premia_span": 12, "premia_halflife": 6}.
    exclude=premia_exclusive drops the 4 where both are set, leaving 5: (None, None), (None, 6), (None, 12), (12, None), (24, None) as (span, halflife).
    
    Outputs:
    - Grid of permutations with a 0..n-1 index, object dtype so None and bool values are kept as they are.
    """
    names = list(axes)
    permutations = [dict(zip(names, values)) for values in product(*axes.values())] # Cartesian product to get every permutation
    if exclude is not None:
        permutations = [permutation for permutation in permutations if not exclude(permutation)]
    
    grid = pd.DataFrame(permutations, columns=names, dtype="object")
    return grid

def premia_exclusive(permutation:dict) -> bool:
    """Exclude rule for make_grid: True when premia_span and premia_halflife are both set, which RollingRegimePremia rejects."""
    return permutation.get("premia_span") is not None and permutation.get("premia_halflife") is not None

def _clean_axis(values:np.ndarray, is_integer:bool, significant:int) -> list:
    """Axis values as readable Python numbers (rounded ints, or floats to significant figures), without duplicates created by the rounding."""
    if is_integer:
        rounded = np.round(values).astype(np.int64).tolist()
    else:
        rounded = [float(f"{value:.{significant}g}") for value in values]
    
    return list(dict.fromkeys(rounded))

def log_axis(low:float, high:float, n:int, include_zero:bool=False, is_integer:bool=False, significant:int=3) -> list:
    """
    Axis values with an equal ratio between neighbours, for the first coarse sweep of a scale parameter (risk_aversion, weight_penalty, turnover_cost, span, half-life).
    An equal ratio makes one neighbour step change the decision by a similar amount anywhere on the axis, so neighbour_stability compares like with like.
    
    Inputs:
    - low, high: first and last values, both > 0.
    - n: number of values from low to high.
    - include_zero: whether 0 is added before low, as the "switched off" end that a log scale cannot reach (e.g. no weight_penalty).
    - is_integer: whether values are rounded to ints, e.g. for span and half-life in months.
    - significant: significant figures kept for float values.
    
    Outputs:
    - Increasing axis values for make_grid.
    """
    values = _clean_axis(np.geomspace(low, high, n), is_integer, significant)
    if include_zero:
        return [0 if is_integer else 0.0] + values
    
    return values

def linear_axis(low:float, high:float, n:int, is_integer:bool=False, significant:int=3) -> list:
    """Axis of n equally spaced values from low to high, mainly used for a targeted sweep inside a region already found stable on a log axis."""
    return _clean_axis(np.linspace(low, high, n), is_integer, significant)

def refine_axis(values:list, centre:Any, n_side:int, significant:int=3) -> list:
    """
    Linear axis around a chosen value of a coarse (log) axis, for the targeted sweep of a stable region.
    The refined axis is equally spaced and symmetric about centre: it puts n_side new values between centre and the nearer coarse neighbour, which it ends on,
    and as many on the other side, without passing the farther neighbour. For a log axis 2, 8, 32 with centre 8 and n_side=2 it is 2, 4, 6, 8, 10, 12, 14.
    
    Inputs:
    - values: the list of values of the one parameter being refined, e.g. axes["risk_aversion"] = [2, 8, 32]. Not the whole axes dict.
    - centre: the value to refine around, e.g. from the best plateau_score permutation.
    - n_side: number of new values between centre and its nearer coarse neighbour (on each side).
    - significant: significant figures kept for float values.
    
    Outputs:
    - Increasing refined axis values. A None or bool centre (e.g. the simple mean or include_alpha) has nothing to refine and is returned alone, fixing the axis.
    """
    if centre is None or isinstance(centre, bool):
        return [centre]
    
    numeric = [value for value in values if value is not None and not isinstance(value, bool)]
    position = numeric.index(centre)
    low = numeric[max(position - 1, 0)] # left neighbour
    high = numeric[min(position + 1, len(numeric) - 1)] # right neighbour
    gaps = np.array([centre - low, high - centre], dtype=np.float64)
    if not (gaps > 0).any():
        return [centre] #centre is the only numeric value, so no refinement is possible
    
    n_steps = n_side + 1 # one step to reach the neighbour, then n_side new values between
    step = gaps[gaps > 0].min() / n_steps
    stepped_values = centre + step * np.arange(-n_steps, n_steps + 1, dtype=np.float64) # n_steps on each side of centre
    
    TOLERANCE = 1e-9
    is_between = (stepped_values >= low - TOLERANCE*step) & (stepped_values <= high + TOLERANCE*step)
    refined_values = stepped_values[is_between] #tolerance so the neighbour reached in n_steps is not lost to float error
    is_integer = all(isinstance(value, int) for value in numeric)
    return _clean_axis(refined_values, is_integer, significant)

def refine_axes(axes:dict[str, list], centre:dict, n_side:int, significant:int=3) -> dict[str, list]:
    """
    Run refine_axis on every axis of the coarse sweep, each around that axis's value in one chosen permutation (usually the best plateau_score row).
    Example: axes={"risk_aversion": [2, 8, 32], "premia_span": [None, 12, 24]}, centre={"risk_aversion": 8, "premia_span": 12}, n_side=2 gives
    {"risk_aversion": [2, 4, 6, 8, 10, 12, 14], "premia_span": [12, 16, 20, 24]}.
    
    Inputs:
    - axes: the coarse axes given to make_grid, as a dict of parameter name -> list of values.
    - centre: the chosen permutation as a dict of parameter name -> value, e.g. the best plateau_score row of the coarse sweep converted to a dict.
    - n_side: number of new values between each centre value and its nearer coarse neighbour (see refine_axis).
    - significant: significant figures kept for float values.
    
    Outputs:
    - Refined axes in the same dict form as axes, ready to pass to make_grid.
    """
    return {name: refine_axis(values, centre[name], n_side, significant) for name, values in axes.items()}

def _checkpoint_path(checkpoint_dir:str, permutation:dict) -> str:
    """
    File that holds the result of one permutation, named after a hash of its axis values so the same permutation maps to the same file across runs and machines.
    Example: {"risk_aversion": 8.0, "premia_span": None} -> "<checkpoint_dir>/3f9c0a1b2d4e5f60.pkl".
    
    Inputs:
    - checkpoint_dir: folder of the checkpoint files of one sweep stage.
    - permutation: one grid row as a dict of axis name -> plain value (number, None or bool), whose repr does not change between runs.
    
    Outputs:
    - Path of the permutation's checkpoint file, which may not exist yet.
    """
    permutation_key = repr(tuple(permutation.items()))
    file_name = hashlib.sha1(permutation_key.encode("utf-8")).hexdigest()[:16] + ".pkl"
    return os.path.join(checkpoint_dir, file_name)

def _save_checkpoint(checkpoint_path:str, permutation:dict, output:Any) -> None:
    """Pickle a permutation and its output to checkpoint_path, writing a temporary file first so an interrupted write never leaves a partial checkpoint."""
    temporary_path = checkpoint_path + ".tmp"
    with open(temporary_path, "wb") as file:
        pickle.dump({"permutation": permutation, "output": output}, file)
    
    os.replace(temporary_path, checkpoint_path)

def _load_checkpoint(checkpoint_path:str, permutation:dict) -> Any:
    """Output stored in checkpoint_path, after checking it was saved for this permutation (a hash collision would otherwise return another permutation's result)."""
    with open(checkpoint_path, "rb") as file:
        checkpoint = pickle.load(file)
    
    if checkpoint["permutation"] != permutation:
        raise ValueError(f"checkpoint {checkpoint_path} holds {checkpoint['permutation']}, not {permutation}")
    
    return checkpoint["output"]

def _check_checkpoint_config(checkpoint_dir:str, config:dict) -> None:
    """
    Guard against resuming a sweep whose fixed (non-swept) settings have changed, which would mix results of two different sweeps.
    The first run writes config to config.json in checkpoint_dir; later runs raise if their config differs from it.
    
    Inputs:
    - checkpoint_dir: folder of the checkpoint files of one sweep stage.
    - config: fixed settings shared by every permutation, e.g. {"window_type": "expanding", "window_size": 48}. Values that JSON cannot hold are compared as their str.
    """
    config_path = os.path.join(checkpoint_dir, "config.json")
    config_as_json = json.loads(json.dumps(config, sort_keys=True, default=str)) #the form it takes once read back from config.json
    if not os.path.exists(config_path):
        with open(config_path, "w") as file:
            json.dump(config_as_json, file, indent=4, sort_keys=True)
        
        return
    
    with open(config_path) as file:
        saved_config = json.load(file)
    
    if saved_config != config_as_json:
        raise ValueError(f"config differs from the one the checkpoints in {checkpoint_dir} were made with. Use a new checkpoint_dir or delete the old one.\nsaved: {saved_config}\nnow: {config_as_json}")

def _run_permutation(model_class:type, kwargs:dict, backtest_inputs:tuple, collect:Callable|None, permutation:dict|None=None, checkpoint_path:str|None=None) -> Any:
    """
    Backtest one permutation and return collect(model), or the error message so one failed permutation does not stop the sweep.
    This is the unit of work that run_sweep sends to each worker process.
    Example: model_class=RollingRegimeSPOPlus, kwargs={"params": params, "regime_premia": premia_model, "include_alpha": True, "window_type": "expanding", "window_size": 48},
    backtest_inputs=(holding_returns, covariance_model), collect=lambda model: model.weights runs RollingRegimeSPOPlus(**kwargs).backtest(holding_returns, covariance_model) and returns its weights.
    
    Inputs:
    - model_class: class with a constructor and a backtest method.
    - kwargs: constructor arguments of this one permutation, as built by run_sweep's build_kwargs.
    - backtest_inputs: tuple unpacked into backtest, shared by every permutation.
    - collect: maps the backtested model to what is returned, e.g. lambda model: model.weights. None returns the model.
    - permutation: the grid row of this permutation, stored in the checkpoint so it can be checked on load. Only used with checkpoint_path.
    - checkpoint_path: file the output is saved to on success (from _checkpoint_path), so a rerun can skip this permutation. None saves nothing.
    
    Outputs:
    - collect(model), or the model itself if collect is None.
    - A string "ErrorType: message" (e.g. "ValueError: ...") if building or backtesting the model raised, which run_sweep passes through for the caller to inspect.
    An error is not checkpointed, so the permutation is retried on the next run.
    """
    try:
        model = model_class(**kwargs).backtest(*backtest_inputs)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    
    output = model if collect is None else collect(model)
    if checkpoint_path is not None:
        _save_checkpoint(checkpoint_path, permutation, output)
    
    return output

def run_sweep(model_class:type, grid:pd.DataFrame, build_kwargs:Callable[[dict], dict], backtest_inputs:tuple, collect:Callable|None=None, order_by:str|None=None, n_jobs:int=-1, checkpoint_dir:str|None=None, checkpoint_config:dict|None=None, verbose:int=0) -> list:
    """
    Backtest model_class at every permutation of a parameter grid, each permutation in its own worker process.
    Decisions within one backtest run in order (each depends on the weights before it), so the sweep is parallelised across permutations instead.
    Shared inputs (backtest_inputs and any object build_kwargs puts in the kwargs) are pickled to the worker once per permutation, which costs far less than a backtest.
    
    Inputs:
    - model_class: class with a constructor and a backtest method, e.g. RollingRegimeSPOPlus or RollingRegimePremia.
    - grid: permutations from make_grid, one row per backtest.
    - build_kwargs: function taking one grid row as a dict and returning the constructor kwargs of model_class as a dict. Runs in the parent process.
    Example: for the row {"risk_aversion": 4, "weight_penalty": 0.01, "turnover_cost": 0.0, "premia_span": 12, "premia_halflife": None, "include_alpha": True}, it returns
    {"params": DecisionParams(4, 0.01, 0.0), "regime_premia": premia_models[(12, None)], "include_alpha": True, "window_type": "expanding", "window_size": 48}.
    For RollingRegimePremia, where the row's columns are already constructor arguments, lambda row: {**premia_kwargs, **row} is enough.
    - backtest_inputs: arguments of backtest shared by every permutation, e.g. (holding_returns, covariance_model) for RollingRegimeSPOPlus.
    - collect: function taking a backtested model and returning what is kept for it, so workers do not send back copies of large shared inputs. None returns the model.
    Example: lambda model: model.weights keeps only the weights of each permutation.
    - order_by: grid column whose lowest values start first, e.g. "risk_aversion" as low risk aversion backtests are the slowest and should not run alone at the end. None keeps the grid order.
    - n_jobs: number of worker processes. The physical core count gives the most throughput, as a second thread per core adds little to this CPU-bound work; -1 uses every logical core.
    - checkpoint_dir: folder where each permutation's output is saved as soon as it finishes, one file per permutation (_checkpoint_path).
    A rerun with the same checkpoint_dir loads the saved outputs and backtests only the missing permutations, so an interrupted sweep resumes where it stopped.
    Use one folder per sweep stage and model, e.g. "models/sweeps/coarse/spo". None keeps everything in memory.
    - checkpoint_config: fixed settings shared by every permutation (not the swept axes), e.g. {"window_type": "expanding", "window_size": 48}.
    Saved with the checkpoints, and a rerun raises if it differs (_check_checkpoint_config). None skips the check. Only used with checkpoint_dir.
    - verbose: joblib progress messages, 0 for none and 10 for one line per finished permutation.
    
    Outputs:
    - collect(model) of each permutation in grid row order, or an error message string for a permutation whose backtest raised.
    """
    permutations = grid.to_dict(orient="records")
    order = np.arange(len(grid))
    if order_by is not None:
        order = np.argsort(grid[order_by].to_numpy(dtype=np.float64), kind="stable")
    
    results = [None] * len(grid)
    checkpoint_paths = [None] * len(grid)
    rows_to_run = order
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        if checkpoint_config is not None:
            _check_checkpoint_config(checkpoint_dir, checkpoint_config)
        
        checkpoint_paths = [_checkpoint_path(checkpoint_dir, permutation) for permutation in permutations]
        is_cached = np.array([os.path.exists(path) for path in checkpoint_paths], dtype=bool)
        for row in np.flatnonzero(is_cached):
            results[row] = _load_checkpoint(checkpoint_paths[row], permutations[row])
        
        rows_to_run = order[~is_cached[order]] #keeps the order_by order among the missing rows
        print(f"{checkpoint_dir}: {is_cached.sum()} cached, {len(rows_to_run)} to run")
    
    kwargs = {row: build_kwargs(permutations[row]) for row in rows_to_run}
    with parallel_config(backend="loky", inner_max_num_threads=1): #one BLAS thread per worker, so the workers do not oversubscribe the cores
        outputs = Parallel(n_jobs=n_jobs, batch_size=1, verbose=verbose)(delayed(_run_permutation)(model_class, kwargs[row], backtest_inputs, collect, permutations[row], checkpoint_paths[row]) for row in rows_to_run)
    
    for row, output in zip(rows_to_run, outputs):
        results[row] = output
    
    return results
