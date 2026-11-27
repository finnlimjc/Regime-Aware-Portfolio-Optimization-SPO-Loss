import numpy as np

def fit_factor_loadings(factor_returns:np.ndarray, excess_returns:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Time-series OLS of each asset's excess return (return minus the risk-free rate) on the same month's factor returns, all assets in one solve.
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

def regime_factor_premia(factor_returns:np.ndarray, month_regimes:np.ndarray, n_states:int, min_months:int, decay:float=1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mean factor return in each regime, optionally exponentially weighted so recent months count more.
    Month m gets weight decay ** age_m, where age_m is the number of calendar months between m and the last month of factor_returns,
    so a regime's months keep their calendar age even when the regime was last seen long ago.
    
    Inputs:
    - factor_returns: consecutive calendar months, shape (n_months, n_factors).
    - month_regimes: regime of each month, -1 when the month is outside the k-means window, shape (n_months,).
    - n_states: number of regimes, including the outlier regime.
    - min_months: regimes with fewer labelled months use the pooled mean over all labelled months. Counts raw months, not weights.
    - decay: weight multiplier per month of age in (0, 1]. 1.0 gives the simple mean. Decay = (1-alpha) or 0.5^(1/halflife)
    
    Outputs:
    - premia: shape (n_states, n_factors).
    - pooled: mean over all labelled months, shape (n_factors,).
    - n_months: number of labelled months in each regime, shape (n_states,).
    """
    # Exponential Decay
    ages = np.arange(len(factor_returns)-1, -1, -1, dtype=np.float64)
    weights = decay ** ages
    
    labelled = month_regimes >= 0
    pooled = np.average(factor_returns[labelled], axis=0, weights=weights[labelled])
    premia = np.empty((n_states, factor_returns.shape[1]), dtype=np.float64)
    n_months = np.empty(n_states, dtype=np.int64)
    for regime in range(n_states):
        in_regime = (month_regimes == regime)
        n_months[regime] = in_regime.sum()
        
        if n_months[regime] < min_months:
            premia[regime] = pooled
        else:
            premia[regime] = np.average(factor_returns[in_regime], axis=0, weights=weights[in_regime])
    
    return premia, pooled, n_months

def regime_expected_returns(alphas:np.ndarray, betas:np.ndarray, premia:np.ndarray, next_probabilities:np.ndarray, include_alpha:bool) -> np.ndarray:
    """
    Regime-weighted expected return: mu_i = beta_i' sum_k P_k(t+steps) E[f | k], plus a_i when include_alpha is True.
    The betas are fitted on past months only and are assumed to hold over the holding month.
    
    Inputs:
    - alphas: intercept of each asset, shape (n_assets,).
    - betas: factor betas, shape (n_assets, n_factors).
    - premia: mean factor return in each regime, shape (n_states, n_factors).
    - next_probabilities: forecast probability of each regime in the holding month, shape (n_states,).
    - include_alpha: whether to add the intercept to the expected return.
    
    Outputs:
    - Regime-weighted expected return of each asset, shape (n_assets,).
    """
    blended_premia = next_probabilities @ premia
    factor_forecast = betas @ blended_premia
    if include_alpha:
        factor_forecast += alphas
    
    return factor_forecast
