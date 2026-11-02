import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from src.model.time_splits import expanding_window, sliding_window

class RollingCovariance:
    """
    Point-in-time return covariance over expanding or sliding windows, with optional Ledoit-Wolf shrinkage.
    Each window only uses rows up to its end date, so the estimate at a decision date has no look-ahead.
    backtest estimates every window and stores the covariance at each window end date.
    fit executes on the latest window, as done live at a single point in time.
    
    Inputs:
    - window_type: "expanding" or "sliding".
    - window_size: minimum history for an expanding window, or the fixed width of a sliding window, in rows. Default is set to 48 months.
    - ledoit_wolf: if True, shrink the sample covariance towards a scaled identity with the Ledoit-Wolf estimator. If False, use the sample covariance.
    """
    
    def __init__(self, window_type:str="expanding", window_size:int=48, ledoit_wolf:bool=False):
        self.window_type = window_type
        self.window_size = window_size
        self.ledoit_wolf = ledoit_wolf
        if self.window_type not in ("expanding", "sliding"):
            raise ValueError("window_type must be 'expanding' or 'sliding'")
        if self.window_size <= 1:
            raise ValueError("window_size must be an integer greater than 1")
        self.covariance = None
        self.covariances = None
        self.dates = None
    
    def _check_data(self, returns:pd.DataFrame) -> None:
        if len(returns) < self.window_size:
            raise ValueError(f"returns has {len(returns)} rows, fewer than window_size={self.window_size}")
        if returns.isna().any().any():
            raise ValueError("returns must contain no NaN values")
    
    def _estimate(self, window:np.ndarray) -> np.ndarray:
        """Covariance matrix of a window of returns, shape (n_assets, n_assets)."""
        if self.ledoit_wolf:
            return LedoitWolf().fit(window).covariance_
        
        return np.cov(window, rowvar=False)
    
    def fit(self, returns:pd.DataFrame) -> "RollingCovariance":
        """
        Estimate the covariance on the latest window only, as done live at a single point in time.
        
        Inputs:
        - returns: asset returns indexed by date. Must contain no NaN values. Expanding windows use every row, sliding windows the last window_size rows.
        
        Outputs:
        - self, with covariance populated.
        """
        self._check_data(returns)
        values = returns.to_numpy(dtype=np.float64)
        window = values if self.window_type == "expanding" else values[-self.window_size:]
        self.covariance = self._estimate(window)
        
        return self
    
    def backtest(self, returns:pd.DataFrame) -> "RollingCovariance":
        """
        Estimate the covariance on every window of the returns.
        
        Inputs:
        - returns: asset returns indexed by date. Must contain no NaN values.
        
        Outputs:
        - self, with covariances populated at each window end date and dates set to the index of returns.
        """
        self._check_data(returns)
        values = returns.to_numpy(dtype=np.float64)
        n_dates, n_assets = values.shape
        covariances = np.full((n_dates, n_assets, n_assets), np.nan, dtype=np.float64)
        
        split_window = expanding_window if self.window_type == "expanding" else sliding_window
        positions = np.arange(n_dates)
        for window_rows in split_window(positions, self.window_size):
            covariances[window_rows[-1]] = self._estimate(values[window_rows])
        
        self.covariances = covariances
        self.dates = returns.index
        self.covariance = covariances[-1]
        
        return self
