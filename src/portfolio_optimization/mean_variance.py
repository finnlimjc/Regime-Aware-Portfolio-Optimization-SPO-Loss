import numpy as np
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

def mean_variance_weights(expected_returns:np.ndarray, covariance:np.ndarray, risk_aversion:float) -> np.ndarray:
    """
    Long-only, fully invested maximiser of the mean-variance utility expected_returns @ weights - (risk_aversion / 2) * weights @ covariance @ weights.
    Always feasible, and the forecast enters linearly, which suits decision-focused (SPO+) training.
    
    Inputs:
    - expected_returns: forecast return of each asset, shape (n_assets,).
    - covariance: return covariance matrix, shape (n_assets, n_assets).
    - risk_aversion: penalty on variance (typical values range between 1 to 4); larger values move the solution towards minimum variance.
    
    Outputs:
    - Weights, shape (n_assets,), each in [0, 1] and summing to 1.
    """
    weights = cp.Variable(len(expected_returns))
    variance = cp.quad_form(weights, covariance, assume_PSD=True)
    utility = expected_returns @ weights - (risk_aversion / 2.0) * variance
    problem = cp.Problem(cp.Maximize(utility), [cp.sum(weights) == 1.0, weights >= 0.0])
    problem.solve()
    return _normalise_long_only(weights.value)
