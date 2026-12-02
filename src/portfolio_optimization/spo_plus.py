from dataclasses import dataclass, astuple

import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.linalg import solve_triangular
from scipy.sparse import block_diag

from src.portfolio_optimization.mean_variance import mean_variance_weights, solve_with_fallback

ALPHA = 2.0 # based on the derivation, this must be 2.0, generalization was not done for other alpha values

@dataclass(frozen=True)
class DecisionParams:
    """
    Scalar parameters of the mean-variance decision, as in mean_variance_weights.
    Unpacking with astuple gives (risk_aversion, weight_penalty, turnover_cost, min_weight, max_total_weight), the argument order of mean_variance_weights.
    
    Inputs:
    - risk_aversion: penalty on variance in the decision.
    - weight_penalty: l2 penalty on the weights in the decision.
    - turnover_cost: transaction fee per unit of turnover in the decision.
    - min_weight: lower bound on each weight in the decision. Default 0.0 (long-only).
    - max_total_weight: upper bound on the sum of the weights in the decision. Default 1.0, so the remainder is held in cash at a zero return.
    """
    
    risk_aversion:float #gamma
    weight_penalty:float=0.0 #lambda_1
    turnover_cost:float=0.0 #lambda_2
    min_weight:float=0.0
    max_total_weight:float=1.0
    
    def __post_init__(self) -> None:
        if self.weight_penalty < 0.0 or self.turnover_cost < 0.0:
            raise ValueError("weight_penalty and turnover_cost must be non-negative")
        if self.max_total_weight <= 0.0:
            raise ValueError("max_total_weight must be positive")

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

def fit_spo_plus(features:np.ndarray, realised_returns:np.ndarray, covariances:np.ndarray, previous_weights:np.ndarray, params:DecisionParams, oracle_weights:np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Intercepts b_0 and loadings B of the linear forecast r_hat_i = b_0 + B x_i that minimise the mean SPO+ loss over the samples, solved as one convex program.
    This is the SPO+ counterpart of the time-series OLS in fit_factor_loadings: the intercept is always fitted, and the squared error is replaced by the SPO+ loss of the decision.
    The inner max_w {a'w - g(w)} over long-only weights with 1'w <= 1 is replaced by its Lagrange dual where a = 2r_hat - r:
    min over phi_1 >= 0, phi_2 >= 0, ||u||_inf <= turnover_cost, b_0 and B of the mean over samples of
    0.5 ||L^-1 (y + phi_1 - phi_2 1)||^2 + phi_2 + previous_weights'u - 2 r_hat'w* + g(w*) + r'w*,
    where y = a - u, 1 is the ones vector, LL' = risk_aversion * covariance + 2 * weight_penalty * I, w* is the oracle decision on the realised returns,
    g(w) = (risk_aversion / 2) w'Σw + weight_penalty ||w||^2 + turnover_cost ||w - previous_weights||_1,
    phi_1 is the dual of w >= 0 (bound_duals), phi_2 is the scalar dual of 1'w <= 1 (budget_duals), and u is the dual of the turnover l1 norm (turnover_duals).
    
    Inputs:
    - features: shape (n_samples, n_features).
    - realised_returns: shape (n_samples, n_assets).
    - covariances: covariance used in each sample's decision, shape (n_samples, n_assets, n_assets).
    - previous_weights: weights held before each sample's decision, shape (n_samples, n_assets).
    - params: decision problem parameters, as in mean_variance_weights.
    - oracle_weights: decision w*(c) on each sample's realised returns, shape (n_samples, n_assets). Passed in so it can be reused across refits.
    
    Outputs:
    - intercepts: b_0, shape (n_assets,).
    - loadings: B, shape (n_assets, n_features).
    - Mean SPO+ loss over the samples at (b_0, B) (should be non-negative).
    """
    n_samples, n_assets = realised_returns.shape
    n_features = features.shape[1]
    
    l_inverse = [_whitening_matrix(covariance, params) for covariance in covariances]
    whitening = block_diag(l_inverse, format="csr") # diagonal matrix of L^-1 for each sample, shape (n_samples * n_assets, n_samples * n_assets)
    
    oracle_costs = [weight_costs(oracle, covariance, params, previous) for oracle, covariance, previous in zip(oracle_weights, covariances, previous_weights)]
    oracle_costs = np.array(oracle_costs, dtype=np.float64)
    constants = oracle_costs + (realised_returns * oracle_weights).sum(axis=1) #g(w*) + r'w* that do not depend on the forecast
    
    # Variables: b_0, B and the duals phi_1 (bound_duals), phi_2 (budget_duals), u (turnover_duals)
    intercepts = cp.Variable(n_assets)
    loadings = cp.Variable((n_assets, n_features))
    budget_duals = cp.Variable(n_samples, nonneg=True)
    bound_duals = cp.Variable((n_samples, n_assets), nonneg=True)
    turnover_duals = cp.Variable((n_samples, n_assets))
    
    # Inner max_w[(2 r_hat - r)'w - g(w)] = 0.5 ||L^-1 (y + phi_1 - phi_2 1)||^2 + phi_2 + w_0'u, with y = 2 r_hat - r - u = 2(b_0 + Bx) - r - u
    intercept_rows = np.ones((n_samples, 1), dtype=np.float64) @ cp.reshape(intercepts, (1, n_assets), order="C")
    predictions = features @ loadings.T + intercept_rows
    budget_rows = cp.reshape(budget_duals, (n_samples, 1), order="C") @ np.ones((1, n_assets), dtype=np.float64)
    residuals = (ALPHA * predictions - realised_returns - turnover_duals) + bound_duals - budget_rows
    inner_max = 0.5 * cp.sum_squares(whitening @ cp.vec(residuals, order="C")) + cp.sum(budget_duals) + cp.sum(cp.multiply(previous_weights, turnover_duals))
    
    oracle_term = -ALPHA * cp.sum(cp.multiply(predictions, oracle_weights)) #-2r_hat'w*
    mean_loss = (inner_max + oracle_term + constants.sum()) / n_samples
    problem = cp.Problem(cp.Minimize(mean_loss), [cp.abs(turnover_duals) <= params.turnover_cost])
    solve_with_fallback(problem)
    return intercepts.value, loadings.value, problem.value

def fit_regime_spo_plus(premia:np.ndarray, next_probabilities:np.ndarray, realised_returns:np.ndarray, covariances:np.ndarray, previous_weights:np.ndarray, params:DecisionParams, oracle_weights:np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Regime-aware SPO+ fit: intercepts b_0 and loadings B of r_hat_i = b_0 + B sum_k P_k,i E_i[f | k] that minimise the mean SPO+ loss (fit_spo_plus).
    The SPO+ counterpart of the OLS betas in RollingRegimeFactorModel, with the same regime-blended premia as features. The constant is always fitted;
    whether the forecast uses it is chosen when forecasting, through regime_expected_returns(intercepts, loadings, premia, next_probabilities, include_alpha).
    
    Inputs:
    - premia: mean factor return of each regime known at each sample's decision, shape (n_samples, n_states, n_factors).
    - next_probabilities: forecast probability of each regime in each sample's holding month, shape (n_samples, n_states).
    - realised_returns, covariances, previous_weights, params, oracle_weights: as in fit_spo_plus.
    
    Outputs:
    - intercepts: b_0, shape (n_assets,).
    - loadings: B, shape (n_assets, n_factors).
    - Mean SPO+ loss over the samples at (b_0, B).
    """
    blended_premia = np.einsum("ns,nsf->nf", next_probabilities, premia) #sample intermediate calculation: 0.7 * premia[n, 0, f] + 0.3 * premia[n, 1, f]
    return fit_spo_plus(blended_premia, realised_returns, covariances, previous_weights, params, oracle_weights)

class RollingSPOPlus:
    """
    Point-in-time SPO+ regression r_hat_t = b_0 + B x_t, trained through the mean-variance decision and refitted on an expanding or sliding window of closed trades.
    It plays the role of a rolling OLS of returns on features, with the squared error replaced by the SPO+ surrogate loss (fit_spo_plus).
    Each decision maximises r_hat'w - (risk_aversion / 2) w'Σw - weight_penalty ||w||^2 - turnover_cost ||w - w_prev||_1 over weights with w >= min_weight and 1'w <= max_total_weight, where w_prev is the previous decision.
    
    Timing: every input is indexed by decision_date, the month start whose first open fills the trade (trade_timeline, to_decision_dates). The 1 Mar row holds the features published
    by the 28 Feb close, the covariance of the 28 Feb close and the holding return of the trade filled at the 1 Mar open and closed at the 1 Apr open (its exit_date).
    A trade is a training sample of a decision once it has closed before that decision fills (exit_date < decision_date), so the 1 Mar trade is first used by the 1 May decision:
    it exits at the 1 Apr open, the same open that fills the 1 Apr trade, whose order is placed before that open.
    Flow of backtest: decisions with fewer than window_size closed trades hold equal weight. At each later decision, the oracle decision w*(r) of each newly closed trade is computed,
    (b_0, B) are refitted on the window of closed trades, and the forecast r_hat_t is decided from w_{t-1}; w_t is then the previous weights of the next decision.
    
    backtest runs the decisions in order, since each decision's turnover cost depends on the one before it.
    After backtest, weights and expected_returns (n_dates, n_assets) hold the decision and the forecast at each date, intercepts (n_dates, n_assets) and loadings (n_dates, n_assets, n_features) hold the (b_0, B) used at each date,
    with the weights, forecast, b_0 and B NaN on dates without a trained model, and training_info holds train_loss (mean in-sample SPO+ loss, NaN on dates without a trained model) and is_trained (whether the date used a trained model).
    
    Inputs:
    - params: decision problem parameters, as in mean_variance_weights.
    - window_type: "expanding" (every closed trade) or "sliding" (the last window_size closed trades).
    - window_size: minimum number of closed trades for an expanding window, or the fixed number of trades of a sliding window.
    Decisions with fewer closed trades have no trained model, so they have no weights or forecast. Equal weight summing to max_total_weight is held until the first trained decision.
    """
    
    def __init__(self, params:DecisionParams, window_type:str="expanding", window_size:int=48):
        self.params = params
        self.window_type = window_type
        self.window_size = window_size
        self._check_inputs()
        self.weights = None
        self.expected_returns = None
        self.intercepts = None
        self.loadings = None
        self.training_info = None
    
    def _check_inputs(self) -> None:
        if self.window_type not in ("expanding", "sliding"):
            raise ValueError("window_type must be 'expanding' or 'sliding'")
        if self.window_size < 1:
            raise ValueError("window_size must be a positive integer")
    
    def _check_data(self, features:pd.DataFrame, holding_returns:pd.DataFrame, covariances:np.ndarray) -> None:
        if not features.index.equals(holding_returns.index):
            raise ValueError("features and holding_returns must share the same dates")
        if len(covariances) != len(features):
            raise ValueError("covariances must have one entry per date")
        if features.isna().any().any() or holding_returns.isna().any().any() or np.isnan(covariances).any():
            raise ValueError("inputs must contain no NaN values")
    
    def _check_month_starts(self, dates:pd.DatetimeIndex) -> None:
        month_starts = pd.date_range(dates[0], periods=len(dates), freq="MS")
        if not dates.equals(month_starts):
            raise ValueError("dates must be consecutive month-start decision dates, e.g. from trade_timeline or to_decision_dates")
    
    def _check_previous_weights(self, features:pd.DataFrame, holding_returns:pd.DataFrame, previous_weights:pd.DataFrame) -> None:
        if not previous_weights.index.equals(features.index) or not previous_weights.columns.equals(holding_returns.columns):
            raise ValueError("previous_weights must share the dates of features and the columns of holding_returns")
        if previous_weights.isna().any().any():
            raise ValueError("inputs must contain no NaN values")
    
    def _load_samples(self, features:pd.DataFrame, holding_returns:pd.DataFrame, covariances:np.ndarray) -> None:
        self._feature_values = features.to_numpy(dtype=np.float64)
        self._return_values = holding_returns.to_numpy(dtype=np.float64)
        self._covariances = covariances
        self._oracle_weights = np.full(self._return_values.shape, np.nan, dtype=np.float64)
    
    def _allocate_results(self, n_rows:int) -> None:
        n_assets = self._return_values.shape[1]
        n_features = self._feature_values.shape[1]
        self._decision_weights = np.full((n_rows, n_assets), np.nan, dtype=np.float64)
        self._forecasts = np.full((n_rows, n_assets), np.nan, dtype=np.float64)
        self._intercepts = np.full((n_rows, n_assets), np.nan, dtype=np.float64)
        self._loadings = np.full((n_rows, n_assets, n_features), np.nan, dtype=np.float64)
        self._train_losses = np.full(n_rows, np.nan, dtype=np.float64)
        self._is_trained = np.zeros(n_rows, dtype=bool)
    
    def _closed_counts(self, dates:pd.DatetimeIndex) -> np.ndarray:
        """Number of trades, counted from the first date, closed before each decision date fills: exit_date < decision_date, with exit_date the next month start."""
        exit_dates = dates + pd.offsets.MonthBegin(1)
        return exit_dates.searchsorted(dates, side="left") #a trade exiting at this open is still open when the order is placed
    
    def _last_window(self, n_samples:int) -> np.ndarray:
        """Row positions of the latest training window when n_samples trades have closed."""
        if n_samples < self.window_size:
            raise ValueError(f"{n_samples} closed trades, fewer than window_size={self.window_size}")
        
        positions = np.arange(n_samples)
        if self.window_type == "sliding":
            return positions[-self.window_size:]
        
        return positions
    
    def _compute_oracles(self, samples:np.ndarray) -> None:
        """Decision w*(c) on the realised returns of each sample, from the weights held before it."""
        for sample in samples:
            self._oracle_weights[sample] = mean_variance_weights(self._return_values[sample], self._covariances[sample], *astuple(self.params), self._previous_weights[sample])
    
    def _fit_samples(self, window_rows:np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """(b_0, B) and mean SPO+ loss trained on window_rows of the loaded samples. Subclasses override this to train on other inputs."""
        return fit_spo_plus(self._feature_values[window_rows], self._return_values[window_rows], self._covariances[window_rows], self._previous_weights[window_rows], self.params, self._oracle_weights[window_rows])
    
    def _forecast(self, decision:int, intercepts:np.ndarray, loadings:np.ndarray) -> np.ndarray:
        """Forecast b_0 + B x of each asset at row decision. Subclasses override this to forecast from other inputs."""
        return intercepts + loadings @ self._feature_values[decision]
    
    def _on_window(self, decision:int, window_rows:np.ndarray) -> np.ndarray:
        """
        Refit (b_0, B) on the window of closed trades, then forecast, decide from the weights held before the decision and store the results.
        
        Inputs:
        - decision: row of the decision, whose _previous_weights row is already set.
        - window_rows: row positions of the closed trades to train on, whose oracle decisions are already computed.
        
        Outputs:
        - weights decided at row decision, shape (n_assets,).
        """
        self._intercepts[decision], self._loadings[decision], self._train_losses[decision] = self._fit_samples(window_rows)
        self._forecasts[decision] = self._forecast(decision, self._intercepts[decision], self._loadings[decision])
        weights = mean_variance_weights(self._forecasts[decision], self._covariances[decision], *astuple(self.params), self._previous_weights[decision])
        self._decision_weights[decision] = weights
        self._is_trained[decision] = True
        return weights
    
    def _wrap_results(self, dates:pd.DatetimeIndex, assets:pd.Index) -> None:
        """Wrap the result arrays into the weights, expected_returns and training_info frames indexed by dates, alongside intercepts and loadings."""
        self.weights = pd.DataFrame(self._decision_weights, index=dates, columns=assets, dtype="float64")
        self.expected_returns = pd.DataFrame(self._forecasts, index=dates, columns=assets, dtype="float64")
        self.intercepts = self._intercepts
        self.loadings = self._loadings
        train_loss = pd.Series(self._train_losses, index=dates, dtype="float64")
        trained = pd.Series(self._is_trained, index=dates, dtype="bool")
        self.training_info = pd.DataFrame({"train_loss":train_loss, "is_trained":trained}, index=dates)
    
    def fit(self, features:pd.DataFrame, holding_returns:pd.DataFrame, covariances:np.ndarray, previous_weights:pd.DataFrame) -> "RollingSPOPlus":
        """
        Train (b_0, B) on the latest window of closed trades only, as done live at a single point in time.
        Expanding windows use every trade, sliding windows the last window_size trades.
        
        Inputs:
        - features: x_s known at each trade's decision date, shape (n_samples, n_features), on consecutive month-start decision dates.
        - holding_returns: holding return of each asset over each trade, same dates as features: trade_timeline(daily)["holding_return"].loc[sample_dates], keeping only trades closed before the decision being made.
        - covariances: covariance used in each trade's decision, shape (n_samples, n_assets, n_assets).
        - previous_weights: weights held before each trade's decision, same dates and columns as holding_returns.
        
        Outputs:
        - self, with intercepts (1, n_assets), loadings (1, n_assets, n_features) and training_info dated by the last sample populated. weights and expected_returns are NaN, since fit makes no decision.
        """
        self._check_data(features, holding_returns, covariances)
        self._check_month_starts(features.index)
        self._check_previous_weights(features, holding_returns, previous_weights)
        self._load_samples(features, holding_returns, covariances)
        self._previous_weights = previous_weights.to_numpy(dtype=np.float64)
        self._allocate_results(1)
        
        # The oracle decision is only needed on the rows trained on
        window_rows = self._last_window(len(features))
        self._compute_oracles(window_rows)
        self._intercepts[0], self._loadings[0], self._train_losses[0] = self._fit_samples(window_rows)
        self._is_trained[0] = True
        
        # Only the latest fit is kept; per-decision results belong to backtest
        self._wrap_results(features.index[-1:], holding_returns.columns)
        
        return self
    
    def backtest(self, features:pd.DataFrame, holding_returns:pd.DataFrame, covariances:np.ndarray) -> "RollingSPOPlus":
        """
        Run the decisions in date order, refitting (b_0, B) before each one on the window of trades closed before it fills.
        Decisions with fewer than window_size closed trades have NaN weights and hold equal weight summing to max_total_weight, the previous weights of every trade before the first trained decision.
        
        Inputs:
        - features: x_t known at each decision date, shape (n_dates, n_features), on consecutive month-start decision dates, e.g. to_decision_dates of the forecasts at the dates of select_backtest_dates(...).
        - holding_returns: holding return of each asset over each trade, same dates as features: trade_timeline(daily)["holding_return"].loc[dates].
        - covariances: covariance used in each decision, shape (n_dates, n_assets, n_assets): RollingCovariance(...).backtest(close_returns).covariances at the publication close before each decision date.
        
        Outputs:
        - self, with weights, expected_returns, intercepts, loadings and training_info populated.
        """
        self._check_data(features, holding_returns, covariances)
        self._check_month_starts(features.index)
        self._load_samples(features, holding_returns, covariances)
        n_dates, n_assets = self._return_values.shape
        
        # Preallocate arrays
        self._allocate_results(n_dates)
        self._previous_weights = np.empty((n_dates, n_assets), dtype=np.float64)
        
        n_closed = self._closed_counts(features.index)
        held = np.full(n_assets, self.params.max_total_weight / n_assets, dtype=np.float64) #equal weight before the first trained decision
        n_oracles = 0
        for decision in range(n_dates):
            self._previous_weights[decision] = held #the decision of the row before
            if n_closed[decision] < self.window_size:
                continue
            
            self._compute_oracles(np.arange(n_oracles, n_closed[decision])) #trades closed since the last decision, whose previous weights are already set
            n_oracles = n_closed[decision]
            held = self._on_window(decision, self._last_window(n_closed[decision]))
        
        # Populate the dataframes with the backtest results
        self._wrap_results(features.index, holding_returns.columns)
        
        return self
