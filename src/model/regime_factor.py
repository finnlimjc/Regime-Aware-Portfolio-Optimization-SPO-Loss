import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data.transformations import align_to_release
from src.model.fama_french import fit_factor_loadings, regime_factor_premia, expected_excess_returns
from src.model.kmeans import RollingPCAKMeans

class RollingRegimeFactorModel(RollingPCAKMeans):
    """
    Point-in-time per-window PCA and two-step k-means (as in RollingPCAKMeans), followed by a regime-weighted Fama-French expected excess return of each asset over the holding month, all on the same window.
    The macro panel and the factors are both passed on their observation months, and each is moved to its own release date (macro_release_lag, factor_release_lag),
    so regime labels and factors are paired by the month they measure even when the two release lags differ.
    
    At each window end date t, using only the macro and factor months released by t:
    1. Time-series OLS of each asset's excess return on the same month's factors: r_i,m - rf_m = a_i + beta_i' f_m + e_i,m.
    2. Regime factor premia: E[f | k] is the mean factor return over the released months the window labels as regime k, optionally exponentially weighted (premia_span or premia_halflife).
    Regimes with fewer than min_regime_months labelled months use the pooled mean over all labelled months.
    3. Regime-Weighted Expected Return: mu_i = beta_i' sum_k P_k(t+steps) E[f | k], plus a_i when include_alpha is True.
    Only the regime probabilities are projected forward (through the transition matrix); the betas and premia are historical estimates assumed to be stable until the end of the holding month.
    With both release lags at 1, the 28 Feb decision sees Jan macro and factors and holds March, so steps=2.
    
    Inputs:
    - factor_names: factor columns of the Fama-French frame to regress on.
    - risk_free: risk-free rate column of the Fama-French frame, subtracted from the asset returns.
    - factor_release_lag: number of month-ends between the end of a factor month and the first close that can use it.
    - macro_release_lag: number of month-ends between the end of a macro month and the first close that can use it. FRED-MD July data is out in mid-Aug, so 1 makes it usable at the 31 Aug close.
    - include_alpha: whether to add the fitted intercept to the expected return. Default False.
    - min_regime_months: regimes with fewer labelled factor months use the mean over all labelled months.
    - min_regression_months: minimum number of released months with every asset return present to fit the regression. Earlier window end dates are left as NaN.
    - premia_span: span of an exponentially weighted regime premium, alpha = 2 / (span + 1). Mutually exclusive with premia_halflife. Puts majority of the weight on the last 48 months.
    - premia_halflife: half-life in months of an exponentially weighted regime premium. Mutually exclusive with premia_span. Both None gives the simple mean.
    - window_type: "expanding" (all history up to each date) or "sliding" (the last window_size rows).
    - window_size: minimum history for an expanding window, or the fixed width of a sliding window, in rows. Default is set to 48 months.
    - n_components: number of PCA components to keep. Mutually exclusive with threshold.
    - threshold: cumulative explained variance in (0, 1] to reach. Mutually exclusive with n_components. Defaults to 0.95 when neither is given.
    - n_regimes: number of spherical regimes r, fixed across windows. Default 5 replicates the paper's elbow choice (Section 4.2).
    - n_init: number of k-means restarts per fit.
    - random_state: seed for k-means initialisation.
    - steps: number of months between the last macro month of the window and the holding month the regime probabilities are forecast for.
    """
    
    def __init__(self, factor_names:list[str], risk_free:str="rf", factor_release_lag:int=1, macro_release_lag:int=1, include_alpha:bool=False, min_regime_months:int=12, min_regression_months:int=48,
                 premia_span:float|None=None, premia_halflife:float|None=None, window_type:str="expanding", window_size:int=48, n_components:int|None=None, threshold:float|None=None,
                 n_regimes:int=5, n_init:int=10, random_state:int=0, steps:int=1):
        self.factor_names = factor_names
        self.risk_free = risk_free
        self.factor_release_lag = factor_release_lag
        self.macro_release_lag = macro_release_lag
        self.include_alpha = include_alpha
        self.min_regime_months = min_regime_months
        self.min_regression_months = min_regression_months
        self.premia_span = premia_span
        self.premia_halflife = premia_halflife
        super().__init__(window_type, window_size, n_components, threshold, n_regimes, n_init, random_state, steps)
    
    def _check_inputs(self) -> None:
        super()._check_inputs()
        if self.factor_release_lag < 0:
            raise ValueError("factor_release_lag must be non-negative")
        if self.macro_release_lag < 0:
            raise ValueError("macro_release_lag must be non-negative")
        if self.min_regime_months < 0:
            raise ValueError("min_regime_months must be non-negative")
        if self.min_regression_months <= len(self.factor_names):
            raise ValueError("min_regression_months must exceed the number of factors")
        if self.premia_span is not None and self.premia_halflife is not None:
            raise ValueError("premia_span and premia_halflife are mutually exclusive")
        if self.premia_span is not None and self.premia_span <= 1:
            raise ValueError("premia_span must be greater than 1")
        if self.premia_halflife is not None and self.premia_halflife <= 0:
            raise ValueError("premia_halflife must be positive")
    
    def _premia_decay(self) -> float:
        """Weight multiplier per month of age of the regime premia (1.0 for a simple mean)."""
        if self.premia_span is not None:
            return 1.0 - 2.0 / (self.premia_span + 1.0)
        if self.premia_halflife is not None:
            return 0.5 ** (1.0 / self.premia_halflife)
        
        return 1.0
    
    def _premia_weighting(self) -> str:
        if self.premia_span is not None:
            return f"EWMA, span {self.premia_span}"
        if self.premia_halflife is not None:
            return f"EWMA, half-life {self.premia_halflife}"
        
        return "simple mean"
    
    def _load_factor_data(self, factors:pd.DataFrame, asset_returns:pd.DataFrame) -> None:
        """
        Keep the factors and asset returns as arrays with their observation and release dates, so each window only reads the months released by its end date.
        
        Inputs:
        - factors: Fama-French frame indexed by observation month-end, with the factor_names and risk_free columns.
        - asset_returns: calendar-month close-to-close returns of each asset, indexed by observation month-end.
        """
        returns = asset_returns.reindex(factors.index) #keeps each return paired with its month's factors
        self._observation_dates = factors.index
        self._release_dates = align_to_release(factors, self.factor_release_lag).index
        self._factor_values = factors[self.factor_names].to_numpy(dtype=np.float64)
        self._excess_returns = returns.sub(factors[self.risk_free], axis=0).to_numpy(dtype=np.float64)
        self._assets = asset_returns.columns
    
    def _allocate_results(self, n_rows:int) -> None:
        n_assets = len(self._assets)
        n_factors = len(self.factor_names)
        n_states = self.n_regimes + 1
        self._alphas = np.full((n_rows, n_assets), np.nan, dtype=np.float64)
        self._betas = np.full((n_rows, n_assets, n_factors), np.nan, dtype=np.float64)
        self._factor_premia = np.full((n_rows, n_states, n_factors), np.nan, dtype=np.float64)
        self._pooled_premia = np.full((n_rows, n_factors), np.nan, dtype=np.float64)
        self._regime_months = np.full((n_rows, n_states), -1, dtype=np.int64)
        self._expected_returns = np.full((n_rows, n_assets), np.nan, dtype=np.float64)
    
    def _wrap_results(self, dates:pd.DatetimeIndex) -> None:
        """
        Reshape the per-window arrays into long frames with one row per (date, asset) and one row per (date, regime), keeping only the window end dates with a fitted factor model.
        
        Inputs:
        - dates: window end date of each row of the arrays.
        """
        fitted = self._regime_months[:, 0] >= 0 #rows skipped by _on_window keep the -1 fill
        fitted_dates = dates[fitted]
        n_fitted = len(fitted_dates)
        n_assets = len(self._assets)
        n_factors = len(self.factor_names)
        
        # One row per (date, asset)
        asset_values = np.column_stack([self._expected_returns[fitted].reshape(-1), self._alphas[fitted].reshape(-1), self._betas[fitted].reshape(-1, n_factors)])
        asset_results = pd.DataFrame(asset_values, columns=["expected_return", "alpha", *self.factor_names], dtype="float64")
        asset_results.insert(0, "date", fitted_dates.repeat(n_assets))
        asset_results.insert(1, "asset", np.tile(self._assets.to_numpy(), n_fitted))
        self._asset_results = asset_results
        
        # One row per (date, regime), with the pooled premium as an extra regime
        regime_names = [f"Regime {regime}" for regime in range(self.n_regimes + 1)] + ["Pooled"]
        n_rows = len(regime_names)
        premia = np.concatenate([self._factor_premia[fitted], self._pooled_premia[fitted, None, :]], axis=1)
        months = np.concatenate([self._regime_months[fitted], self._regime_months[fitted].sum(axis=1, keepdims=True)], axis=1) #pooled covers every labelled month
        regime_results = pd.DataFrame(premia.reshape(-1, n_factors), columns=self.factor_names, dtype="float64")
        regime_results.insert(0, "date", fitted_dates.repeat(n_rows))
        regime_results.insert(1, "regime", np.tile(regime_names, n_fitted))
        regime_results.insert(2, "months", months.reshape(-1))
        self._regime_results = regime_results
    
    def _on_window(self, row:int, window_dates:pd.DatetimeIndex, window_labels:np.ndarray, next_probabilities:np.ndarray) -> None:
        """
        Fit the factor model on the factor months released by the window end date and store the regime-weighted expected excess return at row.
        Rows with fewer than min_regression_months complete months of asset returns are left as NaN.
        
        Inputs:
        - row: position of the window end date in the results.
        - window_dates: month-end dates of the window, at which each row of the macro panel is first usable.
        - window_labels: regime of each month of the window (0 for outliers).
        - next_probabilities: probability of each regime in the holding month, steps months after the last macro month of the window, shape (n_states,).
        """
        # Filter and check that the minimum number of observations is met within the current window
        n_known = self._release_dates.searchsorted(window_dates[-1], side="right") #returns the position after any entries equal to the target
        factor_values = self._factor_values[:n_known]
        excess_returns = self._excess_returns[:n_known]
        has_returns = ~np.isnan(excess_returns).any(axis=1)
        if has_returns.sum() < self.min_regression_months:
            return
        
        # Labels and factors are paired by the month they measure, since the macro and factor release lags can differ
        observation_dates = window_dates - pd.offsets.MonthEnd(self.macro_release_lag)
        labels = pd.Series(window_labels, index=observation_dates, name="regime", dtype="int64")
        month_regimes = labels.reindex(self._observation_dates[:n_known], fill_value=-1).to_numpy(dtype=np.int64)
        
        alphas, betas = fit_factor_loadings(factor_values[has_returns], excess_returns[has_returns])
        premia, pooled, n_months = regime_factor_premia(factor_values, month_regimes, self.n_regimes + 1, self.min_regime_months, self._premia_decay())
        self._alphas[row] = alphas
        self._betas[row] = betas
        self._factor_premia[row] = premia
        self._pooled_premia[row] = pooled
        self._regime_months[row] = n_months
        self._expected_returns[row] = expected_excess_returns(alphas, betas, premia, next_probabilities, self.include_alpha)
    
    def fit(self, data:pd.DataFrame, factors:pd.DataFrame, asset_returns:pd.DataFrame) -> "RollingRegimeFactorModel":
        """
        Fit the PCA, two-step k-means and factor model on the latest window only, as done live at a single point in time.
        Regime ids are carried over from the previous fit or backtest, so repeated fits on growing data reproduce backtest.
        
        Inputs:
        - data: tcode-transformed macro panel indexed by observation month-end (FRED-MD 1 Jul -> 31 Jul). Moved to release dates with macro_release_lag. Must contain no NaN values.
        - factors: Fama-French frame indexed by observation month-end, with the factor_names and risk_free columns.
        - asset_returns: calendar-month close-to-close returns of each asset, indexed by observation month-end.
        
        Outputs:
        - self, with the RollingKMeans.fit results and asset_results and regime_results of the last month populated, dated by release date.
        """
        self._load_factor_data(factors, asset_returns)
        self._allocate_results(1)
        super().fit(align_to_release(data, self.macro_release_lag)) # runs _on_window
        self._wrap_results(self._probabilities.index)
        
        return self
    
    def backtest(self, data:pd.DataFrame, factors:pd.DataFrame, asset_returns:pd.DataFrame) -> "RollingRegimeFactorModel":
        """
        Fit the PCA, two-step k-means and factor model on every window of the data.
        
        Inputs:
        - data: tcode-transformed macro panel indexed by observation month-end (FRED-MD 1 Jul -> 31 Jul). Moved to release dates with macro_release_lag. Must contain no NaN values.
        - factors: Fama-French frame indexed by observation month-end, with the factor_names and risk_free columns.
        - asset_returns: calendar-month close-to-close returns of each asset, indexed by observation month-end.
        
        Outputs:
        - self, with the RollingKMeans.backtest results and asset_results and regime_results at each window end (release) date populated.
        """
        released_data = align_to_release(data, self.macro_release_lag)
        self._load_factor_data(factors, asset_returns)
        self._allocate_results(len(released_data))
        super().backtest(released_data) # runs _on_window
        self._wrap_results(released_data.index)
        
        return self
    
    @property
    def asset_results(self) -> pd.DataFrame:
        """One row per window end date and asset with a fitted factor model: expected_return (regime-weighted expected excess return over the holding month), alpha (included in expected_return only when include_alpha is True) and the beta on each factor."""
        self._check_fitted()
        return self._asset_results
    
    @property
    def regime_results(self) -> pd.DataFrame:
        """One row per window end date and regime with a fitted factor model, plus a Pooled row (the fallback for regimes below min_regime_months): months (labelled factor months) and the premium of each factor."""
        self._check_fitted()
        return self._regime_results
    
    def plot_factor_premia(self) -> plt.Figure:
        """
        Plot the annualised premium of each regime and the pooled premium over time, one panel per factor.
        A simple-mean premium that flattens out as the window grows barely reacts to new months, which premia_span or premia_halflife address.
        
        Outputs:
        - Figure of annualised premia against window end date.
        """
        self._check_backtested()
        regime_names = [f"Regime {regime}" for regime in range(self.n_regimes + 1)]
        weighting = self._premia_weighting()
        
        n_factors = len(self.factor_names)
        fig, axes = plt.subplots(n_factors, 1, figsize=(12, 3 * n_factors), sharex=True, squeeze=False)
        for factor_idx, factor in enumerate(self.factor_names):
            ax = axes[factor_idx, 0]
            annual_premia = self._regime_results.pivot(index="date", columns="regime", values=factor) * 12.0
            for regime in regime_names:
                ax.plot(annual_premia.index, annual_premia[regime], label=regime)
            
            ax.plot(annual_premia.index, annual_premia["Pooled"], color="black", linestyle="--", label="Pooled")
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_title(f"Annualised {factor} Premium per Regime ({weighting})")
            ax.set_ylabel("Premium")
        
        axes[-1, 0].set_xlabel("Date")
        axes[-1, 0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=len(regime_names) + 1)
        plt.tight_layout()
        
        return fig
