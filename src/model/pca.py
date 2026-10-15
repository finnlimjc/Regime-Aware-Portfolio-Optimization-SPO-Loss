import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.model.time_splits import expanding_window, sliding_window

class BasePCA:
    def __init__(self, n_components:int|None=None, threshold:float|None=None):
        self.n_components = n_components
        self.threshold = threshold
        self._check_inputs()
        if self.n_components is None and self.threshold is None:
            self.threshold = 0.95
        
        self._pca = None
        self._scaler = None
        self._columns = None
        self._fitted_data = None
        self._scores = None
        self._explained_variance = None
    
    def _check_inputs(self) -> None:
        if self.n_components is not None and self.threshold is not None:
            raise ValueError("Choose either n_components or threshold, not both")
        if self.n_components is not None and self.n_components <= 0:
            raise ValueError("n_components must be a positive integer or None")
        if self.threshold is not None and (self.threshold <= 0.0 or self.threshold > 1.0):
            raise ValueError("threshold must be in (0, 1]")
    
    def _check_fitted(self) -> None:
        if self._pca is None:
            raise RuntimeError("Call fit before accessing results")
    
    def _check_data(self, data:pd.DataFrame) -> None:
        missing = data.columns[data.isna().any()]
        if len(missing) > 0:
            raise ValueError(f"data contains NaN values in columns: {list(missing)}")
    
    def _make_pca(self, max_components:int) -> PCA:
        if self.threshold is not None:
            pca = PCA(n_components=self.threshold, svd_solver="full") #variance threshold needs the full solver
        else:
            pca = PCA(n_components=min(self.n_components, max_components))
        
        return pca
    
    def _pc_names(self, n_kept:int) -> list[str]:
        return [f"PC{component}" for component in range(1, n_kept + 1)]
    
    def _fit_window(self, window:pd.DataFrame) -> tuple[PCA, StandardScaler, np.ndarray]:
        """
        Standardize a window with its own statistics and fit PCA on it.
        
        Inputs:
        - window: slice of the panel to fit on. Must contain no NaN values or constant columns.
        
        Outputs:
        - pca: PCA fitted on the standardized window.
        - scaler: StandardScaler fitted on the window, kept to standardize new data in transform.
        - window_scores: scores of every row in the window on the fitted components, shape (n_rows, n_components).
        """
        constant = window.columns[window.std() == 0.0]
        assert len(constant) == 0, f"window contains constant columns: {list(constant)}" #constant columns have no variance to standardize
        scaler = StandardScaler()
        standardized = scaler.fit_transform(window.to_numpy(dtype=np.float64))
        
        matrix_max_rank = min(standardized.shape) #rank is the minimum of total rows or columns
        pca = self._make_pca(matrix_max_rank)
        window_scores = pca.fit_transform(standardized)
        
        return pca, scaler, window_scores
    
    def _fit_model(self, window:pd.DataFrame) -> None:
        """Fit the model used by transform on a window and keep the scores of its rows."""
        self._pca, self._scaler, window_scores = self._fit_window(window)
        self._columns = window.columns
        pc_names = self._pc_names(self._pca.n_components_)
        self._fitted_data = pd.DataFrame(window_scores, index=window.index, columns=pc_names, dtype="float64")
    
    def _plot_variance(self, x:np.ndarray|pd.Index, cumulative:np.ndarray, xlabel:str, title:str, marker:str|None=None) -> plt.Figure:
        """Plot cumulative explained variance against x, with the variance threshold if one is set."""
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(x, cumulative, marker=marker)
        if self.threshold is not None:
            ax.axhline(self.threshold, color="red", linestyle="--", label=f"Threshold ({self.threshold:.0%})")
            ax.legend()
        
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Cumulative explained variance")
        ax.set_title(title)
        ax.set_ylim(0.0, 1.05)
        plt.tight_layout()
        
        return fig
    
    def transform(self, data:pd.DataFrame) -> pd.DataFrame:
        """
        Project rows onto the fitted components, standardized with the fitted window's statistics so no information outside that window is used.
        
        Inputs:
        - data: panel indexed by date containing every column used by the fit. Must contain no NaN values in those columns.
        
        Outputs:
        - Scores of each row on each fitted component.
        """
        self._check_fitted()
        selected = data[self._columns]
        self._check_data(selected)
        standardized = self._scaler.transform(selected.to_numpy(dtype=np.float64))
        scores = self._pca.transform(standardized)
        
        return pd.DataFrame(scores, index=data.index, columns=self._pc_names(self._pca.n_components_), dtype="float64")
    
    @property
    def fitted_data(self) -> pd.DataFrame:
        """Scores of every row in the fitted window."""
        self._check_fitted()
        return self._fitted_data
    
    @property
    def processed_data(self) -> pd.DataFrame:
        self._check_fitted()
        return self._scores
    
    @property
    def explained_variance(self) -> pd.DataFrame | pd.Series:
        self._check_fitted()
        return self._explained_variance

class StaticPCA(BasePCA):
    """
    PCA fitted once on the whole panel, with no rolling or expanding window.
    The panel is standardized with full-sample statistics, so scores use information from the entire sample and are not point-in-time.
    
    Inputs:
    - n_components: number of components to keep. Mutually exclusive with threshold.
    - threshold: cumulative explained variance in (0, 1] to reach. Mutually exclusive with n_components. Defaults to 0.95 when neither is given.
    """
    
    def __init__(self, n_components:int|None=None, threshold:float|None=None):
        super().__init__(n_components, threshold)
        self._loadings = None
    
    def fit(self, data:pd.DataFrame) -> "StaticPCA":
        """
        Fit PCA once on the whole panel.
        
        Inputs:
        - data: tcode-transformed panel indexed by date. Must contain no NaN values.
        
        Outputs:
        - self, with fitted_data, processed_data (both the full-sample scores), explained_variance and loadings populated.
        """
        self._check_data(data)
        self._fit_model(data)
        
        pc_names = self._fitted_data.columns
        self._scores = self._fitted_data
        self._explained_variance = pd.Series(self._pca.explained_variance_ratio_, index=pc_names, name="explained_variance", dtype="float64")
        self._loadings = pd.DataFrame(self._pca.components_.T, index=self._columns, columns=pc_names, dtype="float64")
        
        return self
    
    @property
    def loadings(self) -> pd.DataFrame:
        """Loading of each series on each component."""
        self._check_fitted()
        return self._loadings
    
    def plot_cumulative_variance(self) -> plt.Figure:
        """
        Plot the cumulative explained variance of the fitted components.
        """
        self._check_fitted()
        cumulative = self._explained_variance.cumsum()
        components = np.arange(1, len(cumulative) + 1)
        fig = self._plot_variance(components, cumulative.to_numpy(), "Number of components", "Cumulative explained variance (static fit)", marker="o")
        
        return fig

class RollingPCA(BasePCA):
    """
    Point-in-time PCA over expanding or sliding windows of a panel.
    Each window is standardized with its own statistics, then PCA is fitted on it.
    PC signs and rotation are not stable across windows, so scores are only comparable within one window's fit.
    backtest fits every window and stores the last row's score, the explained variance and the number of retained components at each window end date.
    fit executes on the latest window, as done live at a single point in time, and keeps the fitted scores of every row in that window.
    
    Inputs:
    - window_type: "expanding" (all history up to each date) or "sliding" (the last window_size rows).
    - window_size: minimum history for an expanding window, or the fixed width of a sliding window, in rows. Default is set to 48 months.
    - n_components: number of components to keep. Mutually exclusive with threshold.
    - threshold: cumulative explained variance in (0, 1] to reach. Mutually exclusive with n_components. Defaults to 0.95 when neither is given.
    """
    
    def __init__(self, window_type:str="expanding", window_size:int=48, n_components:int|None=None, threshold:float|None=None):
        self.window_type = window_type
        self.window_size = window_size
        super().__init__(n_components, threshold)
    
    def _check_inputs(self) -> None:
        super()._check_inputs()
        if self.window_type not in ("expanding", "sliding"):
            raise ValueError("window_type must be 'expanding' or 'sliding'")
        if self.window_size <= 0:
            raise ValueError("window_size must be a positive integer")
    
    def _last_window(self, n_dates:int) -> np.ndarray:
        """Row positions of the last window of a panel with n_dates rows."""
        if n_dates < self.window_size:
            raise ValueError(f"data has {n_dates} rows, fewer than window_size={self.window_size}")
        
        positions = np.arange(n_dates)
        if self.window_type == "sliding":
            return positions[-self.window_size:]
        
        return positions
    
    def fit(self, data:pd.DataFrame) -> "RollingPCA":
        """
        Fit PCA on the latest window of the panel only, as done live at a single point in time.
        
        Inputs:
        - data: tcode-transformed panel indexed by date. Must contain no NaN values. Expanding windows use every row, sliding windows the last window_size rows.
        
        Outputs:
        - self, with fitted_data (scores of every row in the window), and processed_data, explained_variance and n_retained of the last date populated.
        """
        self._check_data(data)
        window = data.iloc[self._last_window(len(data))]
        self._fit_model(window)
        
        # Only the latest fit is kept; per-window results belong to backtest
        last_date = window.index[-1:]
        self._scores = self._fitted_data.iloc[-1:]
        self._explained_variance = pd.DataFrame(self._pca.explained_variance_ratio_[None, :], index=last_date, columns=self._fitted_data.columns, dtype="float64")
        
        return self
    
    def backtest(self, data:pd.DataFrame) -> "RollingPCA":
        """
        Fit PCA on every window of the panel.
        
        Inputs:
        - data: tcode-transformed panel indexed by date. Must contain no NaN values.
        
        Outputs:
        - self, with processed_data, explained_variance and n_retained populated at each window end date,
        and fitted_data and the model used by transform set to the fit of the last window.
        """
        self._check_data(data)
        dates = data.index
        n_dates = len(dates)
        last_window = self._last_window(n_dates) #raises when data is shorter than window_size
        
        # Preallocate Arrays for scores and explained variance
        max_components = min(len(last_window), data.shape[1])
        scores = np.full((n_dates, max_components), np.nan, dtype=np.float64)
        explained_variance = np.full((n_dates, max_components), np.nan, dtype=np.float64)
        
        split_window = expanding_window if self.window_type == "expanding" else sliding_window
        positions = np.arange(n_dates)
        for window_rows in split_window(positions, self.window_size):
            # Fit PCA on the standardized window
            window = data.iloc[window_rows]
            self._pca, self._scaler, window_scores = self._fit_window(window) #the last window's fit becomes the model for transform
            n_kept = self._pca.n_components_
            
            # Store the score of the last row of the window and the explained variance
            row = window_rows[-1]
            scores[row, :n_kept] = window_scores[-1]
            explained_variance[row, :n_kept] = self._pca.explained_variance_ratio_
        
        # Create DataFrames for the results, keeping only components some window retained
        n_retained = (~np.isnan(explained_variance)).sum(axis=1)
        n_columns = int(n_retained.max())
        pc_names = self._pc_names(n_columns)
        self._scores = pd.DataFrame(scores[:, :n_columns], index=dates, columns=pc_names, dtype="float64")
        self._explained_variance = pd.DataFrame(explained_variance[:, :n_columns], index=dates, columns=pc_names, dtype="float64")
        self._columns = data.columns
        self._fitted_data = pd.DataFrame(window_scores, index=window.index, columns=self._pc_names(self._pca.n_components_), dtype="float64") #window and window_scores still hold the last window
        
        return self
    
    @property
    def n_retained(self) -> pd.Series:
        """
        Number of components retained at each window end date (0 before the first full window).
        """
        self._check_fitted()
        n_retained = self._explained_variance.notna().sum(axis=1)
        return n_retained.rename("n_components")
    
    def plot_n_components(self) -> plt.Figure:
        """
        Plot the number of retained components at each window end date.
        """
        n_retained = self.n_retained
        n_components = n_retained[n_retained > 0] #dates before the first full window have no fit
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.step(n_components.index, n_components.to_numpy(), where="post")
        ax.set_xlabel("Window end date")
        ax.set_ylabel("Number of components")
        
        title = f"Components retained over time ({self.window_type} window)"
        if self.threshold is not None:
            title += f", {self.threshold:.0%} variance threshold"
        ax.set_title(title)
        ax.yaxis.get_major_locator().set_params(integer=True)
        plt.tight_layout()
        
        return fig
    
    def plot_explained_variance(self) -> plt.Figure:
        """
        Plot the total variance explained by all retained components at each window end date.
        """
        self._check_fitted()
        fitted = self._explained_variance.dropna(how="all") #dates before the first full window have no fit
        total = fitted.sum(axis=1) #NaN where a component was not retained, which sum skips
        fig = self._plot_variance(total.index, total.to_numpy(), "Window end date", f"Explained variance over time ({self.window_type} window)")
        
        return fig
