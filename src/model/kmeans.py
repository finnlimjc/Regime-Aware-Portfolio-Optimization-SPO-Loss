import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from src.data.transformations import align_to_release
from src.model.fama_french import expected_excess_returns, fit_factor_loadings, regime_factor_premia
from src.model.pca import StaticPCA
from src.model.time_splits import expanding_window, sliding_window

def _unit_rows(values:np.ndarray) -> np.ndarray:
    """Scale each row of values to unit length (L2 norm = 1). Rows that are all zeros remain all zeros."""
    norms = np.linalg.norm(values, axis=-1, keepdims=True) # (n, 1)
    unit_values = values / np.where(norms == 0.0, 1.0, norms) #Swap zero norms for 1 to avoid division by zero, so the row remains all zeros
    return unit_values

def _fuzzy_probabilities(distances:np.ndarray) -> np.ndarray:
    """
    Cluster membership probabilities from the distances between one observation and each centroid (eq 1).
    Each distance is turned into a closeness (1 minus its share of the total distance), then the closenesses are normalized to sum to 1.
    The nearest centroid gets the highest probability.
    
    Inputs:
    - distances: non-negative distance from the observation to each centroid.
    
    Outputs:
    - Probability of the observation belonging to each cluster. Uniform if the observation is equidistant (zero distance) from all centroids.
    """
    total = distances.sum()
    
    # If all distances are zero, the observation is equidistant from all centroids, so assign equal probability to each cluster.
    if total == 0.0:
        return np.full(len(distances), 1.0 / len(distances), dtype=np.float64)
    
    fraction_of_total_distance = distances / total # A small share of the total distance means the observation is close to that centroid
    closeness = 1.0 - fraction_of_total_distance # Take the complement to get a measure of closeness instead of distance
    probabilities = closeness / closeness.sum() # Normalize to sum to 1, so the probabilities are valid
    
    return probabilities

def _combine_probabilities(outlier_probability:float, regime_probabilities:np.ndarray) -> np.ndarray:
    """
    Merge the L2 outlier probability with the spherical regime probabilities into one distribution over Regimes 0..r (eqs 2-4, 6).
    Multiplying the spherical probabilities by 1 - P(Regime 0) would dilute them too thinly and make them inconsistent with the spherical k-means output.
    Instead, Regime 0 gets a scaled value based on p_max (the largest spherical regime probability) from (eq 2).
    The unnormalized values are then renormalized to sum to 1.
    
    Inputs:
    - outlier_probability: P(Regime 0), the outlier cluster probability from the L2 k-means, in [0, 1]. Capped just below 1 because it goes to infinity there.
    - regime_probabilities: spherical probabilities of Regimes 1..r, shape (n_regimes,), summing to 1.
    
    Outputs:
    - Probabilities ordered Regime 0..r, shape (n_regimes + 1,), summing to 1.
    """
    p_max = regime_probabilities.max()
    p_outlier = min(outlier_probability, 1.0 - 1e-12) #eq 4 goes to infinity at P(Regime 0) = 1
    
    # Convert the outlier probability to information content then scale it to the typical regime probabilities then again to sum to 1
    scaled_outlier = -p_max * np.log2(1.0 - p_outlier)
    unnormalized = np.concatenate(([scaled_outlier], regime_probabilities))
    probabilities = unnormalized / unnormalized.sum()
    return probabilities

def _transition_matrix(labels:np.ndarray, n_states:int) -> np.ndarray:
    """
    Regime transition probabilities (eq 5): P(next regime = j | current regime = i), estimated from consecutive pairs of labels.
    
    Inputs:
    - labels: regime id of each month in the window, shape (n_months,), integers in [0, n_states).
    - n_states: number of regimes, including the outlier regime.
    
    Outputs:
    - Transition matrix, shape (n_states, n_states). Row i is the current regime,
    column j is the next regime, and each row sums to 1 except for NaN rows.
    """
    counts = np.zeros((n_states, n_states), dtype=np.float64) # will divide later so set it to float
    np.add.at(counts, (labels[:-1], labels[1:]), 1.0) # count the number of transitions from regime i to j
    departures = counts.sum(axis=1, keepdims=True) #sum the number of time a regime appears in from
    
    with np.errstate(invalid="ignore", divide="ignore"):
        transition = counts / departures
    return transition

def _forecast_probabilities(probabilities:np.ndarray, transition:np.ndarray) -> np.ndarray:
    """
    Next-month regime probabilities (eq 7): this month's probabilities propagated one step through the transition matrix.
    next[j] = sum over i of probabilities[i] * transition[i, j].
    
    Inputs:
    - probabilities: current regime probabilities, shape (n_states,), summing to 1.
    - transition: transition matrix from _transition_matrix, shape (n_states, n_states).
    
    Outputs:
    - Forecast probabilities of each regime next month, shape (n_states,), summing to 1.
    """
    n_states = len(probabilities)
    persistent = np.where(np.isnan(transition), np.eye(n_states), transition) # a regime that never transitioned is assumed to persist
    return probabilities @ persistent

def _match_labels(previous:np.ndarray, current:np.ndarray, n_regimes:int) -> np.ndarray:
    """
    Map raw spherical clusters to fixed regime ids based on the points they share the most months with in the previous window.
    Overlaps are tallied in a contingency table, then a modified Jonker-Volgenant algorithm picks the one-to-one pairing with the largest total overlap.
    Source: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html
    
    Inputs:
    - previous: regime ids of the previous window per month, shape (n_months,). 0 is the outlier regime, 1..n_regimes are the spherical regimes, and a negative value means no regime.
    - current: raw spherical cluster index of the current window per month, shape (n_months,). 0..n_regimes-1 are the clusters (outliers are mapped later), and -1 means no regime.
    - n_regimes: number of spherical regimes, excluding the outlier regime.
    
    Outputs:
    - Mapping from raw cluster index to regime id, shape (n_regimes,), where mapping[cluster] is a regime id in 1..n_regimes and each id is used once.
    Returns [1, ..., n_regimes] when no month has a regime in both windows (e.g. the first window).
    """
    # Previous labels have outliers as 0, current labels have the first cluster as 0 (outliers are mapped later), both have -1 for no-regime
    both_have_regime_labels = (previous > 0) & (current >= 0)
    if not both_have_regime_labels.any():
        return np.arange(1, n_regimes + 1, dtype=np.int64) # if nothing is shared (first window), return the identity mapping + 1
    
    # Tally the number of months each current cluster shares with each previous regime
    contingency = np.zeros((n_regimes, n_regimes), dtype=np.int64)
    np.add.at(contingency, (current[both_have_regime_labels], previous[both_have_regime_labels] - 1), 1) # -1 to align indices (outliers are -1 and no-regime is -2)
    
    # Map the current clusters to the previous regimes with the largest total overlap, using a modified Jonker-Volgenant algorithm
    clusters, regimes = linear_sum_assignment(contingency, maximize=True)
    mapping = np.empty(n_regimes, dtype=np.int64)
    mapping[clusters] = regimes + 1 # index is the cluster id, value is the regime id (add 1 to align with regime ids, which start at 1)
    return mapping

def _label_agreement(previous:np.ndarray, current:np.ndarray) -> float:
    shared = (previous > 0) & (current > 0)
    if not shared.any():
        return np.nan
    
    return float(np.mean(previous[shared] == current[shared]))

def _to_regime_order(values:np.ndarray, mapping:np.ndarray) -> np.ndarray:
    """
    Reorder a per-cluster array from raw cluster order to regime order.
    
    Inputs:
    - values: one value per raw spherical cluster (e.g. probabilities or centroid norms), shape (n_regimes,).
    - mapping: regime id of each raw cluster from _match_labels, shape (n_regimes,), where mapping[cluster] is in 1..n_regimes.
    
    Outputs:
    - The same values permuted into regime order, shape (n_regimes,), as float64. Position 0 is regime 1 (the outlier regime 0 is not included).
    """
    ordered = np.empty(len(values), dtype=np.float64)
    ordered[mapping - 1] = values # -1 aligns regime ids to indices
    return ordered

class BaseKMeans:
    """
    Two-step k-means regime detector (Oliveira et al., 2026, Sections 3).
    1. L2 k-means with k=2 separates outlier months. The smaller cluster is Regime 0.
    2. Spherical k-means (k-means on unit-length rows, they used cosine similarity, we used L2 norm on the unit vectors, which is equivalent) 
    with k=n_regimes splits the remaining typical months into Regimes 1..n_regimes.
    
    Inputs:
    - n_regimes: number of spherical regimes r. Default 5 replicates the paper's elbow choice (Section 4.2).
    - n_init: number of k-means restarts per fit.
    - random_state: seed for k-means initialisation.
    - na_handling: None raises an error if the data has NaNs; "drop" removes the columns (not rows) containing any NaN before fitting, 
    e.g. the high-order PCs that are missing in windows retaining fewer components.
    """
    def __init__(self, n_regimes:int=5, n_init:int=10, random_state:int=None, na_handling:str|None=None):
        self.n_regimes = n_regimes
        self.n_init = n_init
        self.random_state = random_state
        self.na_handling = na_handling
        self._check_inputs()
        
        self._labels = None
        self._probabilities = None
    
    def _check_inputs(self) -> None:
        if self.n_regimes < 2:
            raise ValueError("n_regimes must be at least 2")
        if self.na_handling not in (None, "drop"):
            raise ValueError("na_handling must be None or 'drop'")
    
    def _check_fitted(self) -> None:
        if self._labels is None:
            raise RuntimeError("Call fit before accessing results")
    
    def _check_data(self, data:pd.DataFrame) -> pd.DataFrame:
        if self.na_handling == "drop":
            return data.dropna(axis=1, how="any")
        
        missing = data.columns[data.isna().any()]
        if len(missing) > 0:
            raise ValueError(f"data contains NaN values in columns: {list(missing)}")
        
        return data
    
    def _fit_outlier_step(self, values:np.ndarray) -> tuple[KMeans, int]:
        """
        Step 1: L2 k-means with k=2 to separate outlier months.
        
        Inputs:
        - values: the dataset.
        
        Outputs:
        - l2_kmeans: the fitted k=2 model.
        - outlier_cluster: index of the smaller cluster, which will be assigned to Regime 0 or the Crisis Regime.
        """
        l2_kmeans = KMeans(n_clusters=2, n_init=self.n_init, random_state=self.random_state).fit(values)
        outlier_cluster = int(np.argmin(np.bincount(l2_kmeans.labels_, minlength=2)))
        
        return l2_kmeans, outlier_cluster
    
    def _fit_regime_step(self, values:np.ndarray) -> KMeans:
        """
        Step 2: Spherical k-means on the unit-length rows of the typical months.
        
        Inputs:
        - values: the dataset with outliers already removed. Rows will be scaled to unit length in the function.
        
        Outputs:
        - The fitted model with n_regimes clusters, in raw cluster order (not yet matched to regime ids).
        """
        return KMeans(n_clusters=self.n_regimes, n_init=self.n_init, random_state=self.random_state).fit(_unit_rows(values))
    
    def _outlier_probability(self, l2_kmeans:KMeans, outlier_cluster:int, observation:np.ndarray) -> float:
        """
        P(Regime 0) for one month: the fuzzy membership (eq 1) of the observation in the L2 k-means outlier cluster.
        Probabilities should be calculated at each point in time.
        
        Inputs:
        - l2_kmeans: the fitted k=2 L2 k-means from the outlier step, retrieved from _fit_outlier_step.
        - outlier_cluster: index of the outlier cluster in l2_kmeans (the smaller cluster), retrieved from _fit_outlier_step.
        - observation: the row of data, shape (n_features,).
        
        Outputs:
        - Probability in [0, 1] that the month belongs to the outlier cluster. 
        """
        processed_observation = observation[None, :] #row reshaped to (1, n_features) as sklearn needs 2D
        l2_distances = l2_kmeans.transform(processed_observation)[0] #returns distance to each of the 2 centroids (d1, d2)
        return float(_fuzzy_probabilities(l2_distances)[outlier_cluster])
    
    def _regime_probabilities(self, spherical_kmeans:KMeans, observation:np.ndarray) -> np.ndarray:
        """
        Spherical regime probabilities for one observation, based on cosine distance to each spherical k-means centroid.
        Observation and centroids are scaled to unit vectors, so their dot product is the cosine similarity. 1 minus it is the cosine distance.
        A smaller angle to a centroid means a smaller distance and therefore a higher probability (eq 1).
        
        Inputs:
        - spherical_kmeans: the fitted regime step from _fit_regime_step.
        - observation: the row of data, shape (n_features,).
        
        Outputs:
        - Probabilities of the observation belonging to each spherical cluster, shape (n_regimes,), summing to 1.
        """
        unit_observation = _unit_rows(observation) # scale vectors into unit vectors
        unit_centroids = _unit_rows(spherical_kmeans.cluster_centers_) # scale centroid vector into unit vector
        cosine_angle = unit_centroids @ unit_observation.T #cosine similarity = dot product of unit vectors
        cosine_distances = 1.0 - cosine_angle # smaller angle = closer to the centroid (smaller distance) = higher probability
        return _fuzzy_probabilities(cosine_distances)
    
    def _month_probabilities(self, l2_kmeans:KMeans, outlier_cluster:int, spherical_kmeans:KMeans, mapping:np.ndarray, observation:np.ndarray) -> np.ndarray:
        """
        Probability of each regime for one month (eqs 1-4, 6).
        
        Inputs:
        - l2_kmeans, outlier_cluster: fitted outlier step and the index of its outlier cluster.
        - spherical_kmeans: fitted regime step.
        - mapping: regime id 1..r of each raw spherical cluster.
        - observation: the month's row of data.
        
        Outputs:
        - Probabilities ordered Regime 0..r, summing to 1.
        """
        outlier_probability = self._outlier_probability(l2_kmeans, outlier_cluster, observation)
        regime_probabilities = _to_regime_order(self._regime_probabilities(spherical_kmeans, observation), mapping)
        probabilities = _combine_probabilities(outlier_probability, regime_probabilities)
        return probabilities
    
    def _draw_transition(self, ax:plt.Axes, transition:np.ndarray, title:str) -> plt.cm.ScalarMappable:
        """
        Draw one transition matrix as an annotated heatmap, with the "from" regime on the x-axis and the "to" regime on the y-axis as in the paper.
        
        Inputs:
        - ax: the matplotlib axis to draw on.
        - transition: square matrix, shape (n_states, n_states), where transition[i, j] is the probability of moving from regime i to regime j. NaN cells are left blank.
        - title: title of the axis.
        
        Outputs:
        - The image drawn on the axis, which the caller can pass to a colorbar. Colors are fixed to the range 0 to 1.
        """
        n_states = transition.shape[0]
        image = ax.imshow(transition.T, cmap="YlGnBu", vmin=0.0, vmax=1.0)
        for from_regime in range(n_states):
            for to_regime in range(n_states):
                value = transition[from_regime, to_regime]
                if np.isnan(value):
                    continue
                text_color = "white" if value > 0.5 else "black"
                ax.text(from_regime, to_regime, f"{value:.4f}", ha="center", va="center", color=text_color, fontsize=9)
        
        ax.set_xticks(range(n_states))
        ax.set_yticks(range(n_states))
        ax.set_xlabel("From Regime")
        ax.set_ylabel("To Regime")
        ax.set_title(title)
        
        return image
    
    @property
    def labels(self) -> pd.Series:
        """Regime of each fitted month (-1 where no fit is available)."""
        self._check_fitted()
        return self._labels
    
    @property
    def probabilities(self) -> pd.DataFrame:
        """Probability of each regime for each fitted month."""
        self._check_fitted()
        return self._probabilities

class RollingKMeans(BaseKMeans):
    """
    Point-in-time two-step k-means over expanding or sliding windows of already processed data (e.g. PCA scores).
    The data is clustered as given: no standardization or dimensionality reduction is applied.
    
    Regime ids 1..n_regimes are carried across windows by matching the labels of the months consecutive windows share,
    so ids keep their meaning even though each window is clustered from scratch.
    
    backtest clusters every window and stores the last month's label, regime probabilities, next-month probabilities, the window's transition matrix and centroid norms at each window end date.
    
    fit clusters only the latest window, as done live at a single point in time, and keeps the labels of every month in that window.
    
    Inputs:
    - window_type: "expanding" (all history up to each date) or "sliding" (the last window_size rows).
    - window_size: minimum history for an expanding window, or the fixed width of a sliding window, in rows. Default is set to 48 months.
    - n_regimes: number of spherical regimes r, fixed across windows. Default 5 replicates the paper's elbow choice (Section 4.2).
    - n_init: number of k-means restarts per fit.
    - random_state: seed for k-means initialisation.
    - na_handling: None raises an error if the data has NaNs; "drop" removes the columns (not rows) containing any NaN before fitting, e.g. the high-order PCs that are missing in windows retaining fewer components.
    """
    
    def __init__(self, window_type:str="expanding", window_size:int=48, n_regimes:int=5, n_init:int=10, random_state:int=0, na_handling:str|None=None):
        self.window_type = window_type
        self.window_size = window_size
        super().__init__(n_regimes, n_init, random_state, na_handling)
        
        self._next_probabilities = None
        self._transition_matrices = None
        self._l2_centroid_norms = None
        self._spherical_centroid_norms = None
        self._label_agreement = None
        self._window_labels = None
    
    def _check_inputs(self) -> None:
        super()._check_inputs()
        if self.window_type not in ("expanding", "sliding"):
            raise ValueError("window_type must be 'expanding' or 'sliding'")
        if self.window_size <= 0:
            raise ValueError("window_size must be a positive integer")
    
    def _check_backtested(self) -> None:
        if self._label_agreement is None:
            raise RuntimeError("Call backtest before accessing per-window results")
    
    def _last_window(self, n_dates:int) -> np.ndarray:
        """Row positions of the last window of a panel with n_dates rows."""
        if n_dates < self.window_size:
            raise ValueError(f"data has {n_dates} rows, fewer than window_size={self.window_size}")
        
        positions = np.arange(n_dates)
        if self.window_type == "sliding":
            return positions[-self.window_size:]
        
        return positions
    
    def _window_values(self, data:pd.DataFrame, window_rows:np.ndarray) -> np.ndarray:
        """Rows of the window to cluster, shape (n_months, n_features). Subclasses override this to transform each window before clustering."""
        return data.iloc[window_rows].to_numpy(dtype=np.float64)
    
    def _on_window(self, row:int, window_dates:pd.DatetimeIndex, window_labels:np.ndarray, next_probabilities:np.ndarray) -> None:
        """Called after each window is clustered, with the row of its end date in the results. Subclasses override this to fit models on the window's regime labels."""
    
    def _carry_regime_ids(self, previous_labels:np.ndarray, is_outlier:np.ndarray, spherical_labels:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Relabel the window's spherical clusters with the regime ids they share the most months with in the previous window.
        
        Inputs:
        - previous_labels: previous window's matched labels at this window's rows (-1 for rows the previous window did not cover, 0 for outliers).
        - is_outlier: whether each row of the window is in the outlier cluster.
        - spherical_labels: raw spherical cluster of each typical row.
        
        Outputs:
        - mapping: regime id 1..r of each raw spherical cluster.
        - window_labels: regime of each row of the window (0 for outliers).
        """
        # Map the spherical clusters to the regime ids they share the most months with in the previous window
        raw_labels = np.full(len(is_outlier), -1, dtype=np.int64)
        raw_labels[~is_outlier] = spherical_labels
        mapping = _match_labels(previous_labels, raw_labels, self.n_regimes)
        
        # Combine the outlier and spherical labels
        window_labels = np.zeros(len(is_outlier), dtype=np.int64)
        window_labels[~is_outlier] = mapping[spherical_labels]
        
        return mapping, window_labels
    
    def _fit_window(self, values:np.ndarray, previous_labels:np.ndarray) -> tuple[KMeans, int, KMeans, np.ndarray, np.ndarray]:
        """
        Two-step clustering of one window, with regime ids carried over from the previous window.
        
        Inputs:
        - values: rows of the window, shape (n_months, n_features).
        - previous_labels: previous window's matched labels at this window's rows (-1 for rows the previous window did not cover, 0 for outliers).
        
        Outputs:
        - l2_kmeans: model from the fitted outlier step
        - outlier_cluster: the index of the outlier cluster.
        - spherical_kmeans: fitted regime step.
        - mapping: regime id 1..r of each raw spherical cluster.
        - window_labels: regime of each row of the window (0 for outliers).
        """
        l2_kmeans, outlier_cluster = self._fit_outlier_step(values)
        is_outlier = l2_kmeans.labels_ == outlier_cluster
        spherical_kmeans = self._fit_regime_step(values[~is_outlier])
        mapping, window_labels = self._carry_regime_ids(previous_labels, is_outlier, spherical_kmeans.labels_)
        
        return l2_kmeans, outlier_cluster, spherical_kmeans, mapping, window_labels
    
    def fit(self, data:pd.DataFrame) -> "RollingKMeans":
        """
        Fit the two-step k-means on the latest window of the data only, as done live at a single point in time.
        Regime ids are carried over from the previous fit or backtest, so repeated fits on growing data keep the same ids as backtest.
        
        Inputs:
        - data: processed panel indexed by date (e.g. PCA scores), clustered as given. Expanding windows use every row, sliding windows the last window_size rows.
        Must contain no NaN values unless na_handling is "drop", which removes the NaN columns.
        
        Outputs:
        - self, with labels and window_labels (regime of every month in the window), and probabilities, next_probabilities and transition_matrices of the last month populated.
        """
        data = self._check_data(data)
        window_rows = self._last_window(len(data))
        dates = data.index[window_rows]
        values = self._window_values(data, window_rows)
        n_states = self.n_regimes + 1
        
        # Two-step clustering of the window, with regime ids carried over from the previous fit
        if self._window_labels is None:
            previous_labels = np.full(len(dates), -1, dtype=np.int64) # Initialize to ensure no overlap (_match_labels will use fallback)
        else:
            previous_labels = self._window_labels.reindex(dates, fill_value=-1).to_numpy(dtype=np.int64) # align position for _match_labels()
        l2_kmeans, outlier_cluster, spherical_kmeans, mapping, window_labels = self._fit_window(values, previous_labels)
        
        # Regime probabilities of the last month, now and next month
        transition = _transition_matrix(window_labels, n_states)
        probabilities = self._month_probabilities(l2_kmeans, outlier_cluster, spherical_kmeans, mapping, values[-1])
        next_probabilities = _forecast_probabilities(probabilities, transition)
        self._on_window(0, dates, window_labels, next_probabilities)
        
        # Only the latest fit is kept; per-window results belong to backtest
        regime_names = [f"Regime {regime}" for regime in range(n_states)]
        last_date = dates[-1:]
        self._window_labels = pd.Series(window_labels, index=dates, name="regime", dtype="int64")
        self._labels = self._window_labels
        self._probabilities = pd.DataFrame(probabilities[None, :], index=last_date, columns=regime_names, dtype="float64")
        self._next_probabilities = pd.DataFrame(next_probabilities[None, :], index=last_date, columns=regime_names, dtype="float64")
        self._transition_matrices = transition[None, :, :]
        self._l2_centroid_norms = None
        self._spherical_centroid_norms = None
        self._label_agreement = None
        
        return self
    
    def backtest(self, data:pd.DataFrame) -> "RollingKMeans":
        """
        Fit the two-step k-means on every window of the data.
        
        Inputs:
        - data: processed panel indexed by date (e.g. PCA scores), clustered as given. Must contain no NaN values unless na_handling is "drop", which removes the NaN columns.
        
        Outputs:
        - self, with labels, probabilities, next_probabilities, transition_matrices, l2_centroid_norms, spherical_centroid_norms and label_agreement populated,
        and window_labels set to the labels of the last window.
        """
        data = self._check_data(data)
        
        # Preallocate arrays for every window end date
        dates = data.index
        n_dates = len(dates)
        n_states = self.n_regimes + 1
        labels = np.full(n_dates, -1, dtype=np.int64)
        probabilities = np.full((n_dates, n_states), np.nan, dtype=np.float64)
        next_probabilities = np.full((n_dates, n_states), np.nan, dtype=np.float64)
        transition_matrices = np.full((n_dates, n_states, n_states), np.nan, dtype=np.float64)
        l2_centroid_norms = np.full((n_dates, 2), np.nan, dtype=np.float64)
        spherical_centroid_norms = np.full((n_dates, self.n_regimes), np.nan, dtype=np.float64)
        label_agreement = np.full(n_dates, np.nan, dtype=np.float64)
        matched_labels = np.full(n_dates, -1, dtype=np.int64) #previous window's matched labels by row position
        
        split_window = expanding_window if self.window_type == "expanding" else sliding_window
        positions = np.arange(n_dates)
        for window_rows in split_window(positions, self.window_size):
            row = window_rows[-1]
            window_values = self._window_values(data, window_rows)
            
            # Two-step clustering of the window, with regime ids carried over from the previous window
            previous_labels = matched_labels[window_rows]
            l2_kmeans, outlier_cluster, spherical_kmeans, mapping, window_labels = self._fit_window(window_values, previous_labels)
            label_agreement[row] = _label_agreement(previous_labels, window_labels)
            matched_labels[window_rows] = window_labels
            
            # Regime probabilities of the last month, now and next month
            transition = _transition_matrix(window_labels, n_states)
            labels[row] = window_labels[-1]
            probabilities[row] = self._month_probabilities(l2_kmeans, outlier_cluster, spherical_kmeans, mapping, window_values[-1])
            next_probabilities[row] = _forecast_probabilities(probabilities[row], transition)
            transition_matrices[row] = transition
            self._on_window(row, dates[window_rows], window_labels, next_probabilities[row])
            
            # Centroid norms
            l2_centroid_norms[row, 0] = np.linalg.norm(l2_kmeans.cluster_centers_[1 - outlier_cluster])
            l2_centroid_norms[row, 1] = np.linalg.norm(l2_kmeans.cluster_centers_[outlier_cluster])
            spherical_centroid_norms[row] = _to_regime_order(np.linalg.norm(spherical_kmeans.cluster_centers_, axis=1), mapping)
        
        # Create Series and DataFrames for the results
        regime_names = [f"Regime {regime}" for regime in range(n_states)]
        self._labels = pd.Series(labels, index=dates, name="regime", dtype="int64")
        self._probabilities = pd.DataFrame(probabilities, index=dates, columns=regime_names, dtype="float64")
        self._next_probabilities = pd.DataFrame(next_probabilities, index=dates, columns=regime_names, dtype="float64")
        self._transition_matrices = transition_matrices
        self._l2_centroid_norms = pd.DataFrame(l2_centroid_norms, index=dates, columns=["Typical", "Outlier (Regime 0)"], dtype="float64")
        self._spherical_centroid_norms = pd.DataFrame(spherical_centroid_norms, index=dates, columns=regime_names[1:], dtype="float64")
        self._label_agreement = pd.Series(label_agreement, index=dates, name="label_agreement", dtype="float64")
        last_window = self._last_window(n_dates)
        self._window_labels = pd.Series(matched_labels[last_window], index=dates[last_window], name="regime", dtype="int64")
        
        return self
    
    @property
    def next_probabilities(self) -> pd.DataFrame:
        """Regime probabilities for the month after each window end date."""
        self._check_fitted()
        return self._next_probabilities
    
    @property
    def transition_matrices(self) -> np.ndarray:
        """In-window transition matrix at each window end date, shaped (dates, from regime, to regime)."""
        self._check_fitted()
        return self._transition_matrices
    
    @property
    def l2_centroid_norms(self) -> pd.DataFrame:
        """Euclidean norm of the typical and outlier L2 centroids at each window end date."""
        self._check_backtested()
        return self._l2_centroid_norms
    
    @property
    def spherical_centroid_norms(self) -> pd.DataFrame:
        """
        Euclidean norm of each spherical regime centroid at each window end date.
        A centroid is the mean of its months' unit vectors, so its norm equals their mean cosine similarity to the centroid direction (1 = all months point the same way).
        """
        self._check_backtested()
        return self._spherical_centroid_norms
    
    @property
    def label_agreement(self) -> pd.Series:
        """Share of typical months shared with the previous window whose regime id is unchanged after matching."""
        self._check_backtested()
        return self._label_agreement
    
    @property
    def window_labels(self) -> pd.Series:
        """Regime of every month in the most recent window (latest fit, or last window of backtest)."""
        self._check_fitted()
        return self._window_labels
    
    def plot_transition_matrix(self, aggregate:str="latest") -> plt.Figure:
        """
        Plot the regime transition matrix and the matrix conditional on a transition occurring (Figure 5).
        
        Inputs:
        - aggregate: "latest" for the last window's matrix, or "average" for the element-wise mean over all fitted windows.
        
        Outputs:
        - Figure with the raw and the normalized transition matrix side by side.
        """
        self._check_fitted()
        fitted = ~np.isnan(self._transition_matrices).all(axis=(1, 2)) #dates before the first full window have all-NaN matrices
        if aggregate == "latest":
            transition = self._transition_matrices[fitted][-1]
        elif aggregate == "average":
            transition = np.nanmean(self._transition_matrices[fitted], axis=0)
        else:
            raise ValueError("aggregate must be 'latest' or 'average'")
        
        # Transition probabilities given that a transition occurs (Section 4.6)
        stay = np.diag(transition)
        with np.errstate(invalid="ignore", divide="ignore"):
            conditional = transition / (1.0 - stay)[:, None]
        np.fill_diagonal(conditional, 0.0)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        raw_image = self._draw_transition(axes[0], transition, f"Regime Transition Matrix ({aggregate})")
        conditional_image = self._draw_transition(axes[1], conditional, f"Normalized Regime Transition Matrix ({aggregate})")
        fig.colorbar(raw_image, ax=axes[0])
        fig.colorbar(conditional_image, ax=axes[1])
        plt.tight_layout()
        
        return fig
    
    def plot_centroids(self, smooth:bool=False, smooth_window:int=6) -> plt.Figure:
        """
        Plot centroid norms over time. Unsmoothed reproduces Figure 7 (L2 and spherical panels); smoothed reproduces Figure 8 (spherical panel only).
        
        Inputs:
        - smooth: if True, plot only the spherical centroid norms after a rolling mean.
        - smooth_window: rolling mean length in months when smooth is True.
        
        Outputs:
        - Figure of centroid norms against window end date.
        """
        self._check_backtested()
        fitted = self._labels.to_numpy() >= 0
        spherical = self._spherical_centroid_norms[fitted]
        if smooth:
            smoothed = spherical.rolling(smooth_window).mean()
            fig, ax = plt.subplots(figsize=(12, 5))
            for regime in smoothed.columns:
                ax.plot(smoothed.index, smoothed[regime].to_numpy(), label=regime)
            ax.set_title(f"Spherical Centroid Norms over Time ({smooth_window}-Month Moving Average)")
            ax.set_xlabel("Date")
            ax.set_ylabel("Centroid norm (mean cosine similarity)")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(smoothed.columns))
            plt.tight_layout()
            
            return fig
        
        l2 = self._l2_centroid_norms[fitted]
        fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
        for cluster in l2.columns:
            axes[0].plot(l2.index, l2[cluster].to_numpy(), label=cluster)
        axes[0].set_title("L2 Centroid Norms over Time")
        axes[0].set_ylabel("Centroid norm")
        axes[0].legend(loc="upper left")
        
        for regime in spherical.columns:
            axes[1].plot(spherical.index, spherical[regime].to_numpy(), label=regime)
        axes[1].set_title("Spherical Centroid Norms over Time")
        axes[1].set_xlabel("Date")
        axes[1].set_ylabel("Centroid norm (mean cosine similarity)")
        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(spherical.columns))
        plt.tight_layout()
        
        return fig

class RollingPCAKMeans(RollingKMeans):
    """
    Point-in-time PCA followed by the two-step k-means, both fitted on the same expanding or sliding window of the raw panel.
    In each window the panel is standardized with the window's own statistics, PCA is fitted on it, and the scores of every row of the window are clustered,
    so all months in a window are clustered in one consistent PC space (unlike clustering the stitched last-row scores of RollingPCA.backtest).
    PC signs and rotation differ across windows, which does not affect regime ids since they are carried over by the months consecutive windows share.
    With a variance threshold the number of components can change across windows, so L2 centroid norms are less comparable over time than spherical centroid norms.
    backtest and fit behave as in RollingKMeans.
    
    Inputs:
    - window_type: "expanding" (all history up to each date) or "sliding" (the last window_size rows).
    - window_size: minimum history for an expanding window, or the fixed width of a sliding window, in rows. Default is set to 48 months.
    - n_components: number of PCA components to keep. Mutually exclusive with threshold.
    - threshold: cumulative explained variance in (0, 1] to reach. Mutually exclusive with n_components. Defaults to 0.95 when neither is given.
    - n_regimes: number of spherical regimes r, fixed across windows. Default 5 replicates the paper's elbow choice (Section 4.2).
    - n_init: number of k-means restarts per fit.
    - random_state: seed for k-means initialisation.
    """
    
    def __init__(self, window_type:str="expanding", window_size:int=48, n_components:int|None=None, threshold:float|None=None, n_regimes:int=5, n_init:int=10, random_state:int=0):
        self.n_components = n_components
        self.threshold = threshold
        super().__init__(window_type, window_size, n_regimes, n_init, random_state, None)
    
    def _check_inputs(self) -> None:
        super()._check_inputs()
        StaticPCA(self.n_components, self.threshold) #raises on invalid PCA settings
    
    def _window_values(self, data:pd.DataFrame, window_rows:np.ndarray) -> np.ndarray:
        """PCA scores of every row of the window, from a PCA fitted on that window only, shape (n_months, n_components)."""
        pca = StaticPCA(self.n_components, self.threshold).fit(data.iloc[window_rows])
        return pca.fitted_data.to_numpy(dtype=np.float64)

class RollingRegimeFactorModel(RollingPCAKMeans):
    """
    Point-in-time per-window PCA and two-step k-means (as in RollingPCAKMeans), followed by a regime-weighted Fama-French forecast of each asset's next-month excess return, all on the same window.
    At each window end date t, using only the factor months released by t:
    1. Time-series OLS of each asset's excess return on the same month's factors: r_i,m - rf_m = a_i + beta_i' f_m + e_i,m.
    2. Regime factor premia: E[f | k] is the mean factor return over the released months the window labels as regime k.
    Regimes with fewer than min_regime_months labelled months use the mean over all labelled months.
    3. Forecast: mu_i = beta_i' sum_k P_k(t+1) E[r | k], plus a_i when include_alpha is True.
    
    Inputs:
    - factor_names: factor columns of the Fama-French frame to regress on.
    - risk_free: risk-free rate column of the Fama-French frame, subtracted from the asset returns.
    - release_lag: number of month-ends between the end of a factor month and the first close that can use it.
    - include_alpha: whether to add the fitted intercept to the forecast. Default False, see above.
    - min_regime_months: regimes with fewer labelled factor months use the mean over all labelled months.
    - min_regression_months: minimum number of released months with every asset return present to fit the regression. Earlier window end dates are left as NaN.
    - window_type: "expanding" (all history up to each date) or "sliding" (the last window_size rows).
    - window_size: minimum history for an expanding window, or the fixed width of a sliding window, in rows. Default is set to 48 months.
    - n_components: number of PCA components to keep. Mutually exclusive with threshold.
    - threshold: cumulative explained variance in (0, 1] to reach. Mutually exclusive with n_components. Defaults to 0.95 when neither is given.
    - n_regimes: number of spherical regimes r, fixed across windows. Default 5 replicates the paper's elbow choice (Section 4.2).
    - n_init: number of k-means restarts per fit.
    - random_state: seed for k-means initialisation.
    """
    
    def __init__(self, factor_names:list[str], risk_free:str="rf", release_lag:int=1, include_alpha:bool=False, min_regime_months:int=12, min_regression_months:int=36, 
                 window_type:str="expanding", window_size:int=48, n_components:int|None=None, threshold:float|None=None, n_regimes:int=5, n_init:int=10, random_state:int=0):
        self.factor_names = factor_names
        self.risk_free = risk_free
        self.release_lag = release_lag
        self.include_alpha = include_alpha
        self.min_regime_months = min_regime_months
        self.min_regression_months = min_regression_months
        super().__init__(window_type, window_size, n_components, threshold, n_regimes, n_init, random_state)
        
        self._release_dates = None
        self._factor_values = None
        self._excess_returns = None
        self._assets = None
        self._alphas = None
        self._betas = None
        self._factor_premia = None
        self._regime_months = None
        self._expected_returns = None
    
    def _check_inputs(self) -> None:
        super()._check_inputs()
        if self.release_lag < 0:
            raise ValueError("release_lag must be non-negative")
        if self.min_regime_months < 0:
            raise ValueError("min_regime_months must be non-negative")
        if self.min_regression_months <= len(self.factor_names):
            raise ValueError("min_regression_months must exceed the number of factors")
    
    def _load_factor_data(self, factors:pd.DataFrame, asset_returns:pd.DataFrame) -> None:
        """
        Move the factors and asset returns to their release dates and keep them as arrays, so each window only reads the months released by its end date.
        
        Inputs:
        - factors: Fama-French frame indexed by observation month-end, with the factor_names and risk_free columns.
        - asset_returns: calendar-month close-to-close returns of each asset, indexed by observation month-end.
        """
        released_factors = align_to_release(factors, self.release_lag)
        released_returns = align_to_release(asset_returns, self.release_lag).reindex(released_factors.index) #keeps each return paired with its month's factors
        self._release_dates = released_factors.index
        self._factor_values = released_factors[self.factor_names].to_numpy(dtype=np.float64)
        self._excess_returns = released_returns.sub(released_factors[self.risk_free], axis=0).to_numpy(dtype=np.float64)
        self._assets = asset_returns.columns
    
    def _allocate_forecasts(self, n_rows:int) -> None:
        n_assets = len(self._assets)
        n_factors = len(self.factor_names)
        n_states = self.n_regimes + 1
        self._alphas = np.full((n_rows, n_assets), np.nan, dtype=np.float64)
        self._betas = np.full((n_rows, n_assets, n_factors), np.nan, dtype=np.float64)
        self._factor_premia = np.full((n_rows, n_states, n_factors), np.nan, dtype=np.float64)
        self._regime_months = np.full((n_rows, n_states), -1, dtype=np.int64)
        self._expected_returns = np.full((n_rows, n_assets), np.nan, dtype=np.float64)
    
    def _wrap_forecasts(self, dates:pd.DatetimeIndex) -> None:
        regime_names = [f"Regime {regime}" for regime in range(self.n_regimes + 1)]
        self._alphas = pd.DataFrame(self._alphas, index=dates, columns=self._assets, dtype="float64")
        self._regime_months = pd.DataFrame(self._regime_months, index=dates, columns=regime_names, dtype="int64")
        self._expected_returns = pd.DataFrame(self._expected_returns, index=dates, columns=self._assets, dtype="float64")
    
    def _on_window(self, row:int, window_dates:pd.DatetimeIndex, window_labels:np.ndarray, next_probabilities:np.ndarray) -> None:
        """
        Fit the factor model on the factor months released by the window end date and store the regime-weighted forecast at row.
        Rows with fewer than min_regression_months complete months of asset returns are left as NaN.
        
        Inputs:
        - row: position of the window end date in the results.
        - window_dates: month-end dates of the window, at which each row of the panel is first usable.
        - window_labels: regime of each month of the window (0 for outliers).
        - next_probabilities: probability of each regime next month, from the window end date, shape (n_states,).
        """
        # Filter and check that the minimum number of observations is met within the current window
        n_known = self._release_dates.searchsorted(window_dates[-1], side="right") #returns the position after any entries equal to the target
        factor_values = self._factor_values[:n_known]
        excess_returns = self._excess_returns[:n_known]
        has_returns = ~np.isnan(excess_returns).any(axis=1)
        if has_returns.sum() < self.min_regression_months:
            return
        
        # Regime labels moved with the same release lag, so each label is paired with the factor month of the same calendar month
        labels = pd.Series(window_labels, index=window_dates, name="regime", dtype="int64")
        released_labels = align_to_release(labels.to_frame(), self.release_lag)["regime"]
        month_regimes = released_labels.reindex(self._release_dates[:n_known], fill_value=-1).to_numpy(dtype=np.int64)
        
        alphas, betas = fit_factor_loadings(factor_values[has_returns], excess_returns[has_returns])
        premia, n_months = regime_factor_premia(factor_values, month_regimes, self.n_regimes + 1, self.min_regime_months)
        self._alphas[row] = alphas
        self._betas[row] = betas
        self._factor_premia[row] = premia
        self._regime_months[row] = n_months
        self._expected_returns[row] = expected_excess_returns(alphas, betas, premia, next_probabilities, self.include_alpha)
    
    def fit(self, data:pd.DataFrame, factors:pd.DataFrame, asset_returns:pd.DataFrame) -> "RollingRegimeFactorModel":
        """
        Fit the PCA, two-step k-means and factor model on the latest window only, as done live at a single point in time.
        Regime ids are carried over from the previous fit or backtest, so repeated fits on growing data reproduce backtest.
        
        Inputs:
        - data: tcode-transformed panel indexed by the month-end at which each row is first usable. Must contain no NaN values.
        - factors: Fama-French frame indexed by observation month-end, with the factor_names and risk_free columns.
        - asset_returns: calendar-month close-to-close returns of each asset, indexed by observation month-end.
        
        Outputs:
        - self, with the RollingKMeans.fit results and alphas, betas, factor_premia, regime_months and expected_returns of the last month populated.
        """
        self._load_factor_data(factors, asset_returns)
        self._allocate_forecasts(1)
        super().fit(data) # runs _on_window
        self._wrap_forecasts(self._probabilities.index)
        
        return self
    
    def backtest(self, data:pd.DataFrame, factors:pd.DataFrame, asset_returns:pd.DataFrame) -> "RollingRegimeFactorModel":
        """
        Fit the PCA, two-step k-means and factor model on every window of the data.
        
        Inputs:
        - data: tcode-transformed panel indexed by the month-end at which each row is first usable. Must contain no NaN values.
        - factors: Fama-French frame indexed by observation month-end, with the factor_names and risk_free columns.
        - asset_returns: calendar-month close-to-close returns of each asset, indexed by observation month-end.
        
        Outputs:
        - self, with the RollingKMeans.backtest results and alphas, betas, factor_premia, regime_months and expected_returns at each window end date populated.
        """
        self._load_factor_data(factors, asset_returns)
        self._allocate_forecasts(len(data))
        super().backtest(data) # runs _on_window
        self._wrap_forecasts(data.index)
        
        return self
    
    @property
    def alphas(self) -> pd.DataFrame:
        """Fitted intercept of each asset at each window end date, whether or not it is included in the forecast."""
        self._check_fitted()
        return self._alphas
    
    @property
    def betas(self) -> np.ndarray:
        """Factor betas at each window end date, shaped (dates, assets, factors)."""
        self._check_fitted()
        return self._betas
    
    @property
    def factor_premia(self) -> np.ndarray:
        """Mean factor return in each regime at each window end date, shaped (dates, regimes, factors)."""
        self._check_fitted()
        return self._factor_premia
    
    @property
    def regime_months(self) -> pd.DataFrame:
        """Number of labelled factor months in each regime at each window end date (-1 where no forecast is available)."""
        self._check_fitted()
        return self._regime_months
    
    @property
    def expected_returns(self) -> pd.DataFrame:
        """Regime-weighted next-month excess return forecast of each asset at each window end date."""
        self._check_fitted()
        return self._expected_returns
