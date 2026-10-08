import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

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
    The last month's label, regime probabilities, next-month probabilities, the window's transition matrix and centroid norms are stored at each window end date.
    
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
    
    def _check_inputs(self) -> None:
        super()._check_inputs()
        if self.window_type not in ("expanding", "sliding"):
            raise ValueError("window_type must be 'expanding' or 'sliding'")
        if self.window_size <= 0:
            raise ValueError("window_size must be a positive integer")
    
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
    
    def fit(self, data:pd.DataFrame) -> "RollingKMeans":
        """
        Fit the two-step k-means on every window of the data.
        
        Inputs:
        - data: processed panel indexed by date (e.g. PCA scores), clustered as given. Must contain no NaN values unless na_handling is "drop", which removes the NaN columns.
        
        Outputs:
        - self, with labels, probabilities, next_probabilities, transition_matrices, l2_centroid_norms, spherical_centroid_norms and label_agreement populated.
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
        
        values = data.to_numpy(dtype=np.float64)
        split_window = expanding_window if self.window_type == "expanding" else sliding_window
        positions = np.arange(n_dates)
        for window_rows in split_window(positions, self.window_size):
            row = window_rows[-1]
            
            # Two-step clustering of the window
            l2_kmeans, outlier_cluster = self._fit_outlier_step(values[window_rows])
            is_outlier = l2_kmeans.labels_ == outlier_cluster
            typical_rows = window_rows[~is_outlier]
            spherical_kmeans = self._fit_regime_step(values[typical_rows])
            
            # Carry regime ids over from the previous window
            previous_labels = matched_labels[window_rows]
            mapping, window_labels = self._carry_regime_ids(previous_labels, is_outlier, spherical_kmeans.labels_)
            label_agreement[row] = _label_agreement(previous_labels, window_labels)
            matched_labels[window_rows] = window_labels
            
            # Regime probabilities of the last month, now and next month
            transition = _transition_matrix(window_labels, n_states)
            labels[row] = window_labels[-1]
            probabilities[row] = self._month_probabilities(l2_kmeans, outlier_cluster, spherical_kmeans, mapping, values[row])
            next_probabilities[row] = _forecast_probabilities(probabilities[row], transition)
            transition_matrices[row] = transition
            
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
        
        return self
    
    @property
    def next_probabilities(self) -> pd.DataFrame:
        """Regime probabilities for the month after each window end date (eq 7)."""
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
        self._check_fitted()
        return self._l2_centroid_norms
    
    @property
    def spherical_centroid_norms(self) -> pd.DataFrame:
        """
        Euclidean norm of each spherical regime centroid at each window end date.
        A centroid is the mean of its months' unit vectors, so its norm equals their mean cosine similarity to the centroid direction (1 = all months point the same way).
        """
        self._check_fitted()
        return self._spherical_centroid_norms
    
    @property
    def label_agreement(self) -> pd.Series:
        """Share of typical months shared with the previous window whose regime id is unchanged after matching."""
        self._check_fitted()
        return self._label_agreement
    
    def plot_transition_matrix(self, aggregate:str="latest") -> plt.Figure:
        """
        Plot the regime transition matrix and the matrix conditional on a transition occurring (Figure 5).
        
        Inputs:
        - aggregate: "latest" for the last window's matrix, or "average" for the element-wise mean over all fitted windows.
        
        Outputs:
        - Figure with the raw and the normalized transition matrix side by side.
        """
        self._check_fitted()
        fitted = self._labels.to_numpy() >= 0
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
        self._check_fitted()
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
