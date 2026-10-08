import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.data.transformations import standardize
from src.model.time_splits import expanding_window, sliding_window

class BasePCA:
    def __init__(self, n_components:int|None=None, threshold:float|None=None):
        self.n_components = n_components
        self.threshold = threshold
        self._check_inputs()
        if self.n_components is None and self.threshold is None:
            self.threshold = 0.95
        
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
        if self._scores is None:
            raise RuntimeError("Call fit before accessing results")
    
    def _check_data(self, data:pd.DataFrame) -> None:
        missing = data.columns[data.isna().any()]
        if len(missing) > 0:
            raise ValueError(f"data contains NaN values in columns: {list(missing)}")

    def _make_pca(self, n_rows:int, n_cols:int) -> PCA:
        if self.threshold is not None:
            pca = PCA(n_components=self.threshold, svd_solver="full") #variance threshold needs the full solver
        else:
            pca = PCA(n_components=min(self.n_components, n_rows, n_cols))
        
        return pca
    
    def _plot_cumulative(self, cumulative:pd.Series, title:str) -> plt.Figure:
        components = np.arange(1, len(cumulative) + 1)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(components, cumulative.to_numpy(), marker="o")
        if self.threshold is not None:
            ax.axhline(self.threshold, color="red", linestyle="--", label=f"Threshold ({self.threshold:.0%})")
            ax.legend()
        
        ax.set_xlabel("Number of components")
        ax.set_ylabel("Cumulative explained variance")
        ax.set_title(title)
        ax.set_ylim(0.0, 1.05)
        plt.tight_layout()
        
        return fig
    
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
        - self, with processed_data, explained_variance and loadings populated.
        """
        self._check_data(data)
        standardized = standardize(data).dropna(axis=1) #constant columns have no variance to standardize
        values = standardized.to_numpy(dtype=np.float64)
        pca = self._make_pca(values.shape[0], values.shape[1])
        scores = pca.fit_transform(values)
        
        pc_names = [f"PC{component}" for component in range(1, pca.n_components_ + 1)]
        self._scores = pd.DataFrame(scores, index=standardized.index, columns=pc_names, dtype="float64")
        self._explained_variance = pd.Series(pca.explained_variance_ratio_, index=pc_names, name="explained_variance", dtype="float64")
        self._loadings = pd.DataFrame(pca.components_.T, index=standardized.columns, columns=pc_names, dtype="float64")
        
        return self
    
    @property
    def loadings(self) -> pd.DataFrame:
        """Loading of each retained series on each component."""
        self._check_fitted()
        return self._loadings
    
    def plot_cumulative_variance(self) -> plt.Figure:
        """
        Plot the cumulative explained variance of the fitted components.
        """
        self._check_fitted()
        cumulative = self._explained_variance.cumsum()
        fig = self._plot_cumulative(cumulative, "Cumulative explained variance (static fit)")
        
        return fig

class RollingPCA(BasePCA):
    """
    Point-in-time PCA over expanding or sliding windows of a panel.
    Each window is standardized with its own statistics, then PCA is fitted on it. The score of the window's last row is kept.
    PC signs and rotation are not stable across windows, so scores are only comparable within one window's fit.
    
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
        self._n_retained = None
    
    def _check_inputs(self) -> None:
        super()._check_inputs()
        if self.window_type not in ("expanding", "sliding"):
            raise ValueError("window_type must be 'expanding' or 'sliding'")
        if self.window_size <= 0:
            raise ValueError("window_size must be a positive integer")
    
    def fit(self, data:pd.DataFrame) -> "RollingPCA":
        """
        Fit PCA on every window of the panel.
        
        Inputs:
        - data: tcode-transformed panel indexed by date. Must contain no NaN values.
        
        Outputs:
        - self, with processed_data, explained_variance and n_retained populated.
        """
        self._check_data(data)
        
        # Preallocate Arrays for scores, explained variance, and number of retained components
        dates = data.index
        n_dates = len(dates)
        max_components = min(n_dates, data.shape[1])
        scores = np.full((n_dates, max_components), np.nan, dtype=np.float64)
        explained_variance = np.full((n_dates, max_components), np.nan, dtype=np.float64)
        n_retained = np.zeros(n_dates, dtype=np.int64)
        
        split_window = expanding_window if self.window_type == "expanding" else sliding_window
        positions = np.arange(n_dates)
        for window_rows in split_window(positions, self.window_size):
            # Prepare Data
            window = data.iloc[window_rows]
            standardized = standardize(window).dropna(axis=1) #constant columns have no variance to standardize
            values = standardized.to_numpy(dtype=np.float64)
            
            # Fit PCA on the window
            pca = self._make_pca(values.shape[0], values.shape[1])
            pca.fit(values)
            n_kept = pca.n_components_
            
            # Store the score of the last row of the window, the explained variance, and the number of retained components
            row = window_rows[-1]
            scores[row, :n_kept] = pca.transform(values[-1:])[0]
            explained_variance[row, :n_kept] = pca.explained_variance_ratio_
            n_retained[row] = n_kept
        
        # Create DataFrames and Series for the results
        n_columns = int(n_retained.max())
        pc_names = [f"PC{component}" for component in range(1, n_columns + 1)]
        self._scores = pd.DataFrame(scores[:, :n_columns], index=dates, columns=pc_names, dtype="float64")
        self._explained_variance = pd.DataFrame(explained_variance[:, :n_columns], index=dates, columns=pc_names, dtype="float64")
        self._n_retained = pd.Series(n_retained, index=dates, name="n_components", dtype="int64")
        
        return self
    
    @property
    def n_retained(self) -> pd.Series:
        """
        Number of components retained at each window end date (0 before the first full window).
        """
        self._check_fitted()
        return self._n_retained
    
    def plot_n_components(self) -> plt.Figure:
        """
        Plot the number of retained components at each window end date.
        """
        self._check_fitted()
        n_components = self._n_retained[self._n_retained > 0] #dates before the first full window have no fit
        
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
        fitted = self._explained_variance[self._n_retained > 0] #dates before the first full window have no fit
        total = fitted.sum(axis=1) #NaN where a component was not retained, which sum skips
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(total.index, total.to_numpy())
        if self.threshold is not None:
            ax.axhline(self.threshold, color="red", linestyle="--", label=f"Threshold ({self.threshold:.0%})")
            ax.legend()
        
        ax.set_xlabel("Window end date")
        ax.set_ylabel("Cumulative explained variance")
        ax.set_title(f"Explained variance over time ({self.window_type} window)")
        ax.set_ylim(0.0, 1.05)
        plt.tight_layout()
        
        return fig