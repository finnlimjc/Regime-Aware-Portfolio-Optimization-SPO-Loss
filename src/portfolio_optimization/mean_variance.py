import numpy as np
import pandas as pd
import cvxpy as cp

def _normalise_long_only(weights:np.ndarray) -> np.ndarray:
    """Clip solver noise below zero and rescale to sum to 1."""
    clipped = np.clip(weights, 0.0, None) #QP solvers can return values marginally below the bound
    return clipped / clipped.sum()

def min_variance_weights(covariance:np.ndarray) -> np.ndarray:
    """Long-only, fully invested minimum-variance weights."""
    weights = cp.Variable(covariance.shape[0])
    variance = cp.quad_form(weights, covariance, assume_PSD=True)
    problem = cp.Problem(cp.Minimize(variance), [cp.sum(weights) == 1.0, weights >= 0.0])
    problem.solve()
    return _normalise_long_only(weights.value)

def max_sharpe_weights(expected_returns:np.ndarray, covariance:np.ndarray) -> np.ndarray:
    """
    Long-only, fully invested tangency portfolio with a zero risk-free rate.
    Solved as the convex reformulation: minimise variance subject to unit expected return, then rescale to sum to 1.
    When no asset has a positive expected return, the Sharpe ratio is maximised by loading up on volatility, so the minimum-variance portfolio is returned instead.
    
    Inputs:
    - expected_returns: forecast return of each asset, shape (n_assets,).
    - covariance: return covariance matrix, shape (n_assets, n_assets).
    
    Outputs:
    - Weights, shape (n_assets,), each in [0, 1] and summing to 1.
    """
    # When no asset has a positive forecast, there is no return to be rewarded for taking risk, least risky portfolio is optimal
    if expected_returns.max() <= 0.0:
        return min_variance_weights(covariance)
    
    scaled_weights = cp.Variable(len(expected_returns))
    variance = cp.quad_form(scaled_weights, covariance, assume_PSD=True)
    problem = cp.Problem(cp.Minimize(variance), [expected_returns @ scaled_weights == 1.0, scaled_weights >= 0.0])
    problem.solve()
    return _normalise_long_only(scaled_weights.value)

def mean_variance_weights(expected_returns:np.ndarray, covariance:np.ndarray, risk_aversion:float, weight_penalty:float=0.0, turnover_penalty:float=0.0, previous_weights:np.ndarray|None=None) -> np.ndarray:
    """
    Long-only, fully invested maximiser of the mean-variance utility less the optional l2 weight penalty and transaction cost:
    
    expected_returns @ weights - (risk_aversion / 2) * weights @ covariance @ weights - weight_penalty * ||weights||^2 - turnover_penalty * ||weights - previous_weights||_1.
    
    Inputs:
    - expected_returns: forecast return of each asset, shape (n_assets,).
    - covariance: return covariance matrix, shape (n_assets, n_assets).
    - risk_aversion: penalty on variance (typical values range between 1 to 4); larger values move the solution towards minimum variance.
    - weight_penalty: l2 penalty on the weights; larger values move the solution towards equal weight.
    - turnover_penalty: transaction fee per unit of turnover. Only applied when previous_weights is given.
    - previous_weights: weights held before this decision, shape (n_assets,).
    
    Outputs:
    - Weights, shape (n_assets,), each in [0, 1] and summing to 1.
    """
    if turnover_penalty != 0.0 and previous_weights is None:
        raise ValueError("Turnover cost can only be applied if previous_weights are provided.")
    
    weights = cp.Variable(len(expected_returns))
    variance = cp.quad_form(weights, covariance, assume_PSD=True)
    utility = expected_returns @ weights - (risk_aversion / 2.0)*variance - weight_penalty*cp.sum_squares(weights)
    if previous_weights is not None:
        utility = utility - turnover_penalty*cp.norm1(weights - previous_weights)
    
    problem = cp.Problem(cp.Maximize(utility), [cp.sum(weights) == 1.0, weights >= 0.0])
    problem.solve()
    return _normalise_long_only(weights.value)

def rolling_mean_variance_weights(expected_returns:pd.DataFrame, covariances:np.ndarray, risk_aversion:float, weight_penalty:float=0.0, turnover_penalty:float=0.0) -> pd.DataFrame:
    """
    mean_variance_weights at each decision date, carrying each decision's weights into the next so turnover_penalty applies to the change from the previous decision.
    Equal weights are held before the first decision, as in RollingSPOPlus. With turnover_penalty=0 every decision is independent.

    Inputs:
    - expected_returns: forecast return of each asset, one row per decision date.
    - covariances: covariance at each decision date in the row order of expected_returns, shape (n_decisions, n_assets, n_assets).
    - risk_aversion: penalty on variance, as in mean_variance_weights.
    - weight_penalty: l2 penalty on the weights, as in mean_variance_weights.
    - turnover_penalty: transaction fee per unit of turnover, as in mean_variance_weights.

    Outputs:
    - Weights with the index and columns of expected_returns, each row in [0, 1] and summing to 1.
    """
    forecasts = expected_returns.to_numpy(dtype=np.float64)
    n_decisions, n_assets = forecasts.shape
    if len(covariances) != n_decisions:
        raise ValueError(f"covariances has {len(covariances)} matrices for {n_decisions} decision dates")

    weights = np.empty((n_decisions, n_assets), dtype=np.float64)
    held = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    for decision in range(n_decisions):
        previous_weights = held if turnover_penalty != 0.0 else None #a zero-cost turnover term still changes the solver path
        held = mean_variance_weights(forecasts[decision], covariances[decision], risk_aversion, weight_penalty, turnover_penalty, previous_weights)
        weights[decision] = held

    return pd.DataFrame(weights, index=expected_returns.index, columns=expected_returns.columns, dtype="float64")
