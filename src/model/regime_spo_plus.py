from dataclasses import astuple

import numpy as np
import pandas as pd

from src.data.transformations import select_backtest_dates, to_decision_dates
from src.model.fama_french import regime_expected_returns
from src.model.regime_factor import RollingRegimePremia
from src.portfolio_optimization.covariance import RollingCovariance
from src.portfolio_optimization.mean_variance import mean_variance_weights
from src.portfolio_optimization.spo_plus import DecisionParams, RollingSPOPlus, fit_regime_spo_plus

def _publication_dates(decision_dates:pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Month-end close at which the inputs of each decision date are published, the inverse of to_decision_dates (1 Mar -> 28 Feb)."""
    return decision_dates - pd.offsets.Day(1)

def _covariance_dates(covariance_model:RollingCovariance) -> pd.DatetimeIndex:
    """Decision dates whose publication close has a covariance of a backtested RollingCovariance estimated on a full window."""
    has_covariance = ~np.isnan(covariance_model.covariances).any(axis=(1, 2))
    return covariance_model.dates[has_covariance] + pd.offsets.Day(1)

def _covariances_at(covariance_model:RollingCovariance, decision_dates:pd.DatetimeIndex) -> np.ndarray:
    """Covariance used at each decision date, estimated at its publication close, shape (n_dates, n_assets, n_assets)."""
    return covariance_model.covariances[covariance_model.dates.get_indexer(_publication_dates(decision_dates))]

class RollingRegimeSPOPlus(RollingSPOPlus):
    """
    Regime-aware SPO+ portfolio on a backtested regime model: an SPO+ regression on its point-in-time regime premia (fit_regime_spo_plus) and the mean-variance decision.
    The SPO+ counterpart of RollingRegimeFactorModel: the regime detection (PCA + two-step k-means) and the regime premia E[f | k] are unsupervised and unchanged,
    and only the map from the regime-blended premia of the holding month to the forecast is trained with the SPO+ loss instead of an OLS on the factors:
    mu_t = B sum_k P_k(t+steps) E_t[f | k], plus b_0 when include_alpha is True. b_0 and B are refitted at each decision as in RollingSPOPlus.
    Each sample's features use the premia and regime probabilities of its own window, so no sample sees regimes estimated after its decision date.
    The regime model does not depend on the decision problem or the SPO+ fit, so one backtest can be shared by every model; it is only read, never refitted.
    The regime model and the covariance stay on publication dates; their outputs are moved to decision dates (to_decision_dates) to match holding_returns, whose row t is the trade filled at the open of t.
    
    Inputs:
    - params: decision problem parameters, as in mean_variance_weights.
    - regime_premia: RollingRegimePremia (or RollingRegimeFactorModel) backtested on the macro panel and factors, through the decision date when used in fit.
    - include_alpha: whether the forecast adds the fitted intercept b_0. It is always fitted. Default False.
    - window_type: SPO+ training window, "expanding" (every closed trade) or "sliding" (the last window_size closed trades).
    - window_size: minimum number of closed trades for an expanding SPO+ window, or the fixed number of trades of a sliding one.
    """
    
    def __init__(self, params:DecisionParams, regime_premia:RollingRegimePremia, include_alpha:bool=False, window_type:str="expanding", window_size:int=48):
        self.include_alpha = include_alpha
        self.regime_premia = regime_premia
        super().__init__(params, window_type, window_size)
        self._premia = None
        self._next_probabilities = None
    
    def _regime_inputs(self, dates:pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        """
        Regime premia and holding-month regime probabilities of the backtested regime model at dates.
        
        Inputs:
        - dates: decision dates whose publication close has fitted premia.
        
        Outputs:
        - premia: shape (n_dates, n_states, n_factors).
        - next_probabilities: shape (n_dates, n_states).
        """
        regime_rows = self.regime_premia.next_probabilities.index.get_indexer(_publication_dates(dates))
        premia = self.regime_premia.factor_premia[regime_rows]
        next_probabilities = self.regime_premia.next_probabilities.to_numpy(dtype=np.float64)[regime_rows]
        return premia, next_probabilities
    
    def _fit_samples(self, window_rows:np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        return fit_regime_spo_plus(self._premia[window_rows], self._next_probabilities[window_rows], self._return_values[window_rows], self._covariances[window_rows], self._previous_weights[window_rows], self.params, self._oracle_weights[window_rows])
    
    def _forecast(self, decision:int, intercepts:np.ndarray, loadings:np.ndarray) -> np.ndarray:
        return regime_expected_returns(intercepts, loadings, self._premia[decision], self._next_probabilities[decision], self.include_alpha)
    
    def backtest(self, holding_returns:pd.DataFrame, covariance_model:RollingCovariance) -> "RollingRegimeSPOPlus":
        """
        Run the SPO+ decisions on every decision date with regime premia, a covariance and a closed trade.
        
        Inputs:
        - holding_returns: holding_return of trade_timeline, indexed by decision date.
        - covariance_model: backtested RollingCovariance on publication dates, whose covariance at a close is used in the decision at the next open.
        
        Outputs:
        - self, with the RollingSPOPlus.backtest results at each decision date populated.
        """
        blended_premia = to_decision_dates(self.regime_premia.blended_premia)
        decision_dates = select_backtest_dates(blended_premia.index, _covariance_dates(covariance_model), holding_returns)
        
        self._premia, self._next_probabilities = self._regime_inputs(decision_dates)
        covariances = _covariances_at(covariance_model, decision_dates)
        return super().backtest(blended_premia.loc[decision_dates], holding_returns.loc[decision_dates], covariances)
    
    def fit(self, holding_returns:pd.DataFrame, covariance_model:RollingCovariance, held_weights:pd.DataFrame) -> "RollingRegimeSPOPlus":
        """
        Train (b_0, B) on the latest window of closed past trades and make the decision at the last decision date with premia and a covariance, as done live at a single point in time.
        regime_premia must be backtested rather than fitted on the last window only, because each past sample needs the features of its own window.
        A past trade is a training sample once it has closed before the decision fills (exit_date < decision_date), so later rows of holding_returns are never used.
        
        Inputs:
        - holding_returns, covariance_model: as in backtest.
        - held_weights: weights decided at each past decision date, on consecutive month starts before the decision date, with the columns of holding_returns. Equal weight summing to max_total_weight is assumed before the first and on NaN rows (dates without a trained decision, as in backtest).
        
        Outputs:
        - self, with the RollingSPOPlus.fit results, and expected_returns and weights of the decision date populated.
        """
        blended_premia = to_decision_dates(self.regime_premia.blended_premia)
        covariance_dates = _covariance_dates(covariance_model)
        decision_date = blended_premia.index[blended_premia.index.isin(covariance_dates)][-1:]
        if decision_date[0] <= held_weights.index[-1]:
            raise ValueError("held_weights must end before the last decision date with premia and a covariance")
        
        # The weights held before each past decision are the previous row of held_weights
        n_assets = held_weights.shape[1]
        held_weights = held_weights.fillna(self.params.max_total_weight / n_assets)
        equal_start = pd.DataFrame(self.params.max_total_weight / n_assets, index=held_weights.index[:1], columns=held_weights.columns, dtype="float64")
        previous_weights = pd.DataFrame(np.vstack([equal_start.to_numpy(dtype=np.float64), held_weights.to_numpy(dtype=np.float64)[:-1]]), index=held_weights.index, columns=held_weights.columns, dtype="float64")
        
        # Train on the past trades closed before the decision fills
        exit_dates = held_weights.index + pd.offsets.MonthBegin(1)
        closed_dates = held_weights.index[exit_dates < decision_date[0]]
        sample_dates = select_backtest_dates(closed_dates, covariance_dates, holding_returns)
        self._premia, self._next_probabilities = self._regime_inputs(sample_dates)
        covariances = _covariances_at(covariance_model, sample_dates)
        super().fit(blended_premia.loc[sample_dates], holding_returns.loc[sample_dates], covariances, previous_weights.loc[sample_dates])
        
        # Decision at the latest date, from the weights held before it
        decision_premia, decision_probabilities = self._regime_inputs(decision_date)
        forecast = regime_expected_returns(self.intercepts[0], self.loadings[0], decision_premia[0], decision_probabilities[0], self.include_alpha)
        decision_covariance = _covariances_at(covariance_model, decision_date)[0]
        held = held_weights.iloc[-1].to_numpy(dtype=np.float64)
        weights = mean_variance_weights(forecast, decision_covariance, *astuple(self.params), held)
        self.expected_returns = pd.DataFrame(forecast[None, :], index=decision_date, columns=held_weights.columns, dtype="float64")
        self.weights = pd.DataFrame(weights[None, :], index=decision_date, columns=held_weights.columns, dtype="float64")
        
        return self
