from dataclasses import dataclass, astuple

import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.linalg import solve_triangular
from scipy.sparse import block_diag

from src.portfolio_optimization.mean_variance import mean_variance_weights

ALPHA = 2.0 # based on the derivation, this must be 2.0, generalization was not done for other alpha values

@dataclass(frozen=True)
class DecisionParams:
    """
    Scalar parameters of the mean-variance decision, as in mean_variance_weights.
    Unpacking with astuple gives (risk_aversion, weight_penalty, turnover_cost), the argument order of mean_variance_weights.
    
    Inputs:
    - risk_aversion: penalty on variance in the decision.
    - weight_penalty: l2 penalty on the weights in the decision.
    - turnover_cost: transaction fee per unit of turnover in the decision.
    """
    
    risk_aversion:float #gamma
    weight_penalty:float=0.0 #lambda_1
    turnover_cost:float=0.0 #lambda_2
    
    def __post_init__(self) -> None:
        if self.weight_penalty < 0.0 or self.turnover_cost < 0.0:
            raise ValueError("weight_penalty and turnover_cost must be non-negative")

def weight_costs(weights:np.ndarray, covariance:np.ndarray, params:DecisionParams, previous_weights:np.ndarray) -> float:
    """Return-independent part g(w) of the decision objective: (risk_aversion / 2) w'Σw + weight_penalty ||w||^2 + turnover_cost ||w - previous_weights||_1."""
    variance = weights @ covariance @ weights
    concentration = weights @ weights
    turnover = np.abs(weights - previous_weights).sum()
    costs = (params.risk_aversion / 2.0) * variance + params.weight_penalty * concentration + params.turnover_cost * turnover
    return costs

def spo_plus_loss(predicted_returns:np.ndarray, realised_returns:np.ndarray, covariance:np.ndarray, params:DecisionParams, previous_weights:np.ndarray) -> float:
    """
    SPO+ loss of a return forecast for the mean-variance decision, with costs c = -realised_returns and predicted costs c_hat = -predicted_returns:
    l = max_w {(c - 2 c_hat)'w - g(w)} + 2 c_hat'w*(c) + 2g(w*(c)) - z*(c), with z*(c) = c'w*(c) + g(w*(c)).
    Note that the g(w*(c)) term does not depend on the forecast as the optimal (oracle) weight can be calculated using the realized return.
    
    Inputs:
    - predicted_returns: forecast return of each asset, shape (n_assets,).
    - realised_returns: realised return of each asset, shape (n_assets,).
    - covariance, params, previous_weights: decision problem, as in mean_variance_weights.
    
    Outputs:
    - SPO+ loss for one sample, after the model has been trained. This is the loss that is minimised in training, so it is not used in training itself.
    """
    oracle = mean_variance_weights(realised_returns, covariance, *astuple(params), previous_weights)
    oracle_costs = weight_costs(oracle, covariance, params, previous_weights)
    
    adversarial_returns = ALPHA * predicted_returns - realised_returns
    adversarial = mean_variance_weights(adversarial_returns, covariance, *astuple(params), previous_weights)
    adversarial_utility = adversarial_returns @ adversarial - weight_costs(adversarial, covariance, params, previous_weights)
    
    loss = adversarial_utility - ALPHA * predicted_returns @ oracle + realised_returns @ oracle + oracle_costs
    return loss

def spo_regret(predicted_returns:np.ndarray, realised_returns:np.ndarray, covariance:np.ndarray, params:DecisionParams, previous_weights:np.ndarray) -> float:
    """
    Realised utility r'w - g(w) lost by deciding on predicted_returns instead of the realised returns.
    
    Inputs:
    - predicted_returns: forecast return of each asset, shape (n_assets,).
    - realised_returns: realised return of each asset, shape (n_assets,).
    - covariance, params, previous_weights: decision problem, as in mean_variance_weights.
    
    Outputs:
    - Decision regret for one sample, after the model has been trained. Thisis not used in training itself.
    """
    oracle = mean_variance_weights(realised_returns, covariance, *astuple(params), previous_weights)
    chosen = mean_variance_weights(predicted_returns, covariance, *astuple(params), previous_weights)
    oracle_utility = realised_returns @ oracle - weight_costs(oracle, covariance, params, previous_weights)
    chosen_utility = realised_returns @ chosen - weight_costs(chosen, covariance, params, previous_weights)
    return oracle_utility - chosen_utility

def _whitening_matrix(covariance:np.ndarray, params:DecisionParams) -> np.ndarray:
    """L^-1 with L L' = risk_aversion * covariance + 2 * weight_penalty * I, so that y'Q^-1 y = ||L^-1 y||^2."""
    n_assets = covariance.shape[0]
    curvature = params.risk_aversion * covariance + 2.0 * params.weight_penalty * np.eye(n_assets, dtype=np.float64)
    cholesky = np.linalg.cholesky(curvature) #raises when the decision objective is not strictly concave
    return solve_triangular(cholesky, np.eye(n_assets, dtype=np.float64), lower=True) # Solves LX = I which is L^-1

def fit_spo_plus(features:np.ndarray, realised_returns:np.ndarray, covariances:np.ndarray, previous_weights:np.ndarray, params:DecisionParams, oracle_weights:np.ndarray) -> tuple[np.ndarray, float]:
    """
    Loadings B of the linear forecast r_hat_i = B x_i that minimise the mean SPO+ loss over the samples, solved as one convex program.
    The inner max_w {a'w - g(w)} over long-only, fully invested weights is replaced by its Lagrange dual (Slater holds, so there is no duality gap):
    min over phi_1 >= 0, phi_2 free, ||u||_inf <= turnover_cost, and B of the mean over samples of
    0.5 ||L^-1 (a - u + phi_1 - phi_2 1)||^2 + phi_2 + previous_weights'u - 2 r_hat'w* + g(w*) + r'w*,
    where a = -r + 2Bx, 1 is the ones vector, L L' = risk_aversion * covariance + 2 * weight_penalty * I, w* is the oracle decision on the realised returns,
    g(w) = (risk_aversion / 2) w'Σw + weight_penalty ||w||^2 + turnover_cost ||w - previous_weights||_1,
    phi_1 is the dual of w >= 0 (bound_duals), phi_2 is the scalar dual of 1'w <= 1 (budget_duals) but in this case = 1 as we want to be fully invested, and u is the dual of the turnover l1 norm (turnover_duals).
    
    Inputs:
    - features: shape (n_samples, n_features).
    - realised_returns: shape (n_samples, n_assets).
    - covariances: covariance used in each sample's decision, shape (n_samples, n_assets, n_assets).
    - previous_weights: weights held before each sample's decision, shape (n_samples, n_assets).
    - params: decision problem parameters, as in mean_variance_weights.
    - oracle_weights: decision w*(c) on each sample's realised returns, shape (n_samples, n_assets). Passed in so it can be reused across refits.
    
    Outputs:
    - loadings: B, shape (n_assets, n_features).
    - Mean SPO+ loss over the samples at B (should be non-negative).
    """
    n_samples, n_assets = realised_returns.shape
    n_features = features.shape[1]
    
    l_inverse = [_whitening_matrix(covariance, params) for covariance in covariances]
    whitening = block_diag(l_inverse, format="csr") # diagonal matrix of L^-1 for each sample, shape (n_samples * n_assets, n_samples * n_assets)
    
    oracle_costs = [weight_costs(oracle, covariance, params, previous) for oracle, covariance, previous in zip(oracle_weights, covariances, previous_weights)]
    oracle_costs = np.array(oracle_costs, dtype=np.float64)
    constants = oracle_costs + (realised_returns * oracle_weights).sum(axis=1) #g(w*) + r'w* that do not depend on the forecast
    
    # Variables: B and the duals phi_1 (bound_duals), phi_2 (budget_duals), u (turnover_duals)
    loadings = cp.Variable((n_assets, n_features))
    budget_duals = cp.Variable(n_samples) # We want to be fully invested, so phi_2 is free 
    bound_duals = cp.Variable((n_samples, n_assets), nonneg=True)
    turnover_duals = cp.Variable((n_samples, n_assets))
    
    # Inner max_w[(2 r_hat - r)'w - g(w)] = 0.5 ||L^-1 (y + phi_1 - phi_2 1)||^2 + phi_2 + w_0'u, with y = a - u, a = 2 r_hat - r = 2Bx - r
    predictions = features @ loadings.T
    budget_rows = cp.reshape(budget_duals, (n_samples, 1), order="C") @ np.ones((1, n_assets), dtype=np.float64)
    residuals = (ALPHA * predictions - realised_returns - turnover_duals) + bound_duals - budget_rows
    inner_max = 0.5 * cp.sum_squares(whitening @ cp.vec(residuals, order="C")) + cp.sum(budget_duals) + cp.sum(cp.multiply(previous_weights, turnover_duals))
    
    oracle_term = -ALPHA * cp.sum(cp.multiply(predictions, oracle_weights)) #-2r_hat'w*
    mean_loss = (inner_max + oracle_term + constants.sum()) / n_samples
    problem = cp.Problem(cp.Minimize(mean_loss), [cp.abs(turnover_duals) <= params.turnover_cost])
    problem.solve()
    return loadings.value, problem.value

class RollingSPOPlus:
    """
    Point-in-time SPO+ training of the linear forecast r_hat_t = B x_t through the mean-variance decision, refitted on an expanding window of realised decisions.
    Each decision maximises r_hat'w - (risk_aversion / 2) w'Σw - weight_penalty ||w||^2 - turnover_cost ||w - w_prev||_1 over long-only, fully invested weights, where w_prev is the previous decision.
    B minimises the mean SPO+ loss (fit_spo_plus) over every earlier decision whose forward return is realised by the decision date: the forward return of decision s runs from the open after month-end s+1 to the open after s+2, so decision t trains on s <= t - 2.
    backtest runs the decisions in order, since each decision's turnover cost depends on the one before it.
    After backtest, weights and expected_returns (n_dates, n_assets) hold the decision and the forecast B x_t at each date, loadings (n_dates, n_assets, n_features) holds the B used at each date, with the forecast and B NaN on dates without a trained B, and training_info holds train_loss (mean in-sample SPO+ loss, NaN on dates without a trained B) and is_trained (whether the date used a trained B).
    
    Inputs:
    - params: decision problem parameters, as in mean_variance_weights.
    - min_train_samples: decisions with fewer realised training samples have no trained B, so they hold the previous weights (equal weight at the start) and have no forecast.
    """
    
    def __init__(self, params:DecisionParams, min_train_samples:int=48):
        self.params = params
        self.min_train_samples = min_train_samples
        if self.min_train_samples < 1:
            raise ValueError("min_train_samples must be a positive integer")
        self.weights = None
        self.expected_returns = None
        self.loadings = None
        self.training_info = None
    
    def _check_data(self, features:pd.DataFrame, realised_returns:pd.DataFrame, covariances:np.ndarray) -> None:
        if not features.index.equals(realised_returns.index):
            raise ValueError("features and realised_returns must share the same dates")
        if len(covariances) != len(features):
            raise ValueError("covariances must have one entry per date")
        
        month_ends = pd.date_range(features.index[0], periods=len(features), freq="ME")
        if not features.index.equals(month_ends):
            raise ValueError("dates must be consecutive month-ends, so that row t - 2 is the last realised decision")
        if features.isna().any().any() or realised_returns.isna().any().any() or np.isnan(covariances).any():
            raise ValueError("inputs must contain no NaN values")
    
    def backtest(self, features:pd.DataFrame, realised_returns:pd.DataFrame, covariances:np.ndarray) -> "RollingSPOPlus":
        """
        Run the decisions in date order, refitting B on the realised decisions before each one.
        Previous weights are initialized to equal weight before the first decision.
        
        Inputs:
        - features: x_t known at each decision date, shape (n_dates, n_features), on consecutive month-ends.
        - realised_returns: forward return of each asset after each decision, same dates as features.
        - covariances: covariance used in each decision, shape (n_dates, n_assets, n_assets).
        
        Outputs:
        - self, with weights, expected_returns, loadings and training_info populated.
        """
        self._check_data(features, realised_returns, covariances)
        feature_values = features.to_numpy(dtype=np.float64)
        return_values = realised_returns.to_numpy(dtype=np.float64)
        n_dates, n_assets = return_values.shape
        n_features = feature_values.shape[1]
        
        # Preallocate arrays
        weights = np.empty((n_dates, n_assets), dtype=np.float64)
        previous_weights = np.empty((n_dates, n_assets), dtype=np.float64)
        oracle_weights = np.full((n_dates, n_assets), np.nan, dtype=np.float64)
        loadings = np.full((n_dates, n_assets, n_features), np.nan, dtype=np.float64)
        expected_returns = np.full((n_dates, n_assets), np.nan, dtype=np.float64)
        train_losses = np.full(n_dates, np.nan, dtype=np.float64)
        is_trained = np.zeros(n_dates, dtype=bool)
        
        held = np.full(n_assets, 1.0 / n_assets, dtype=np.float64) #equal weight before the first decision
        for decision in range(n_dates):
            previous_weights[decision] = held
            
            # The decision two rows back is the newest one whose forward return is realised, its oracle decision only needs computing once
            n_samples = max(decision - 1, 0)
            if n_samples > 0:
                newest = n_samples - 1
                oracle_weights[newest] = mean_variance_weights(return_values[newest], covariances[newest], *astuple(self.params), previous_weights[newest])
            
            is_trained[decision] = n_samples >= self.min_train_samples
            if is_trained[decision]: #without a trained B, the previous weights are held
                loadings[decision], train_losses[decision] = fit_spo_plus(feature_values[:n_samples], return_values[:n_samples], covariances[:n_samples], previous_weights[:n_samples], self.params, oracle_weights[:n_samples])
                expected_returns[decision] = loadings[decision] @ feature_values[decision]
                held = mean_variance_weights(expected_returns[decision], covariances[decision], *astuple(self.params), held)
            weights[decision] = held
        
        # Populate the dataframes with the backtest results
        dates = features.index
        self.weights = pd.DataFrame(weights, index=dates, columns=realised_returns.columns, dtype="float64")
        self.expected_returns = pd.DataFrame(expected_returns, index=dates, columns=realised_returns.columns, dtype="float64")
        self.loadings = loadings
        train_loss = pd.Series(train_losses, index=dates, dtype="float64")
        trained = pd.Series(is_trained, index=dates, dtype="bool")
        self.training_info = pd.DataFrame({"train_loss":train_loss, "is_trained":trained}, index=dates)
        
        return self
