import numpy as np
from collections.abc import Iterator

def sliding_window(y:np.ndarray, window:int) -> Iterator[np.ndarray]:
    """Yield fixed-width training windows of y."""
    n_obs = len(y) + 1
    for t in range(window, n_obs):
        yield y[t-window:t]

def expanding_window(y:np.ndarray, min_window:int) -> Iterator[np.ndarray]:
    """Yield growing training windows of y starting from min_window."""
    n_obs = len(y) + 1
    for t in range(min_window, n_obs):
        yield y[:t]