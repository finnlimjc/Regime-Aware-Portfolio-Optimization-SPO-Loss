import numpy as np

def fit_factor_loadings(factor_returns:np.ndarray, excess_returns:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Time-series OLS of each asset's excess return on the same month's factor returns, all assets in one solve.
    The intercept is always fitted so the betas are not biased by forcing the regression through the origin.
    
    Inputs:
    - factor_returns: shape (n_months, n_factors).
    - excess_returns: shape (n_months, n_assets).
    
    Outputs:
    - alphas: intercept of each asset, shape (n_assets,).
    - betas: factor betas, shape (n_assets, n_factors).
    """
    intercept = np.ones((len(factor_returns), 1), dtype=np.float64)
    design = np.hstack((intercept, factor_returns))
    coefficients = np.linalg.lstsq(design, excess_returns, rcond=None)[0]
    return coefficients[0], coefficients[1:].T

def regime_factor_premia(factor_returns:np.ndarray, month_regimes:np.ndarray, n_states:int, min_months:int) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean factor return in each regime.
    
    Inputs:
    - factor_returns: shape (n_months, n_factors).
    - month_regimes: regime of each month, -1 when the month is outside the k-means window, shape (n_months,).
    - n_states: number of regimes, including the outlier regime.
    - min_months: regimes with fewer labelled months use the mean over all labelled months.
    
    Outputs:
    - premia: shape (n_states, n_factors).
    - n_months: number of labelled months in each regime, shape (n_states,).
    """
    pooled = factor_returns[month_regimes >= 0].mean(axis=0)
    premia = np.empty((n_states, factor_returns.shape[1]), dtype=np.float64)
    n_months = np.empty(n_states, dtype=np.int64)
    for regime in range(n_states):
        in_regime = month_regimes == regime
        n_months[regime] = in_regime.sum()
        
        if n_months[regime] < min_months:
            premia[regime] = pooled
        else:
            premia[regime] = factor_returns[in_regime].mean(axis=0)
    
    return premia, n_months

def expected_excess_returns(alphas:np.ndarray, betas:np.ndarray, premia:np.ndarray, next_probabilities:np.ndarray, include_alpha:bool) -> np.ndarray:
    """
    Regime-weighted excess return forecast: mu_i = beta_i' sum_k P_k(t+1) E[r | k], plus a_i when include_alpha is True.
    
    Inputs:
    - alphas: intercept of each asset, shape (n_assets,).
    - betas: factor betas, shape (n_assets, n_factors).
    - premia: mean factor return in each regime, shape (n_states, n_factors).
    - next_probabilities: next-month probability of each regime, shape (n_states,).
    - include_alpha: whether to add the intercept to the factor forecast.
    
    Outputs:
    - Forecast excess return of each asset, shape (n_assets,).
    """
    blended_premia = next_probabilities @ premia
    factor_forecast = betas @ blended_premia
    if include_alpha:
        factor_forecast += alphas
    
    return factor_forecast
