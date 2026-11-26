import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.dates import date2num
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from sklearn.metrics import adjusted_rand_score

from src.data.fred_md_groups import *
from src.model.kmeans import _match_labels
from src.model.pca import StaticPCA

FRED_MD_GROUPS = {
    "output_income": OUTPUT_INCOME_VARIABLES,
    "labor_market": LABOR_MARKET_VARIABLES,
    "housing": HOUSING_VARIABLES,
    "consumption_orders_inventories": CONSUMPTION_ORDERS_INVENTORIES_VARIABLES,
    "money_credit": MONEY_CREDIT_VARIABLES,
    "interest_exchange_rates": INTEREST_EXCHANGE_RATE_VARIABLES,
    "prices": PRICES_VARIABLES,
    "stock_market": STOCK_MARKET_VARIABLES
}

# Reference series per group: the sign of each group's PC1 is set so its anchor loads positively
GROUP_ANCHORS = {
    "output_income": "INDPRO",                              # Industrial Production: Total Index
    "labor_market": "PAYEMS",                               # All Employees: Total nonfarm
    "housing": "HOUST",                                     # Housing Starts: Total New Privately Owned
    "consumption_orders_inventories": "DPCERA3M086SBEA",    # Real personal consumption expenditures
    "money_credit": "M2REAL",                               # Real M2 Money Stock
    "interest_exchange_rates": "FEDFUNDS",                  # Effective Federal Funds Rate
    "prices": "CPIAUCSL",                                   # CPI : All Items
    "stock_market": "S&P 500"                               # S&P 500
}

# Names of the USREC recessions since 2000, keyed by the first flagged month (the month after the NBER peak)
RECESSION_NAMES = {
    "2001-04": "Dot-com Bust",
    "2008-01": "Global Financial Crisis",
    "2020-03": "COVID-19"
}

def _run_starts(values:np.ndarray) -> np.ndarray:
    """
    Index where each run begins. A run is an unbroken stretch of equal values, e.g. [3, 3, 5, 5, 5, 3] has three runs starting at [0, 2, 5].
    A new run begins wherever a value differs from the one before it. The first entry has no previous value to differ from, but it always begins a run, so 0 is added by hand.
    
    Inputs:
    - values: 1D array, e.g. daily regime labels or the monthly recession flags.
    
    Outputs:
    - Start index of each run in order, beginning with 0.
    """
    run_end_idx = np.flatnonzero(values[1:] != values[:-1])
    run_start_idx = run_end_idx + 1
    return np.concatenate(([0],  run_start_idx))

def _present_groups(groups:dict, data:pd.DataFrame) -> dict:
    """Keep only the columns found in data, dropping groups that are left empty."""
    present_groups = {}
    for group, columns in groups.items():
        present = [column for column in columns if column in data.columns]
        if present:
            present_groups[group] = present
    return present_groups

def _fitted_labels(indices:pd.DataFrame, labels:pd.Series) -> pd.Series:
    """Regime labels restricted to the months present in indices, excluding months with no fit (-1)."""
    shared_dates = labels.index.intersection(indices.index)
    fitted_labels = labels.loc[shared_dates]
    return fitted_labels[fitted_labels >= 0] # Exclude months with no fit

def group_indices(data:pd.DataFrame, groups:dict=FRED_MD_GROUPS, anchors:dict=GROUP_ANCHORS, save_path:str|None=None) -> pd.DataFrame:
    """
    Summarise each FRED-MD variable group by the 1st principal component of its series.
    Each group is standardized with full-sample statistics (StaticPCA), so the indices carry look-ahead and are for interpretation only.
    
    Inputs:
    - data: tcode-transformed panel indexed by date. Must contain no NaN values.
    - groups: group name -> list of series. Groups with no series in data (e.g. Group 6 when removed) are skipped.
    - anchors: group name -> reference series. Each index is signed so that its anchor has a positive loading.
    - save_path: destination pkl for the indices.
    
    Outputs:
    - Frame indexed like data with one "{group}_index" column per group present in data.
    """
    present_groups = _present_groups(groups, data)
    
    dates = data.index
    n_groups = len(present_groups)
    economic_indices = np.empty((len(dates), n_groups), dtype=np.float64)
    for group_idx, (group, columns) in enumerate(present_groups.items()):
        pca = StaticPCA(n_components=1).fit(data[columns])
        loadings = pca.loadings["PC1"] # (n_features, ) with index as the varibles names
        anchor = anchors[group]
        if anchor not in loadings.index:
            raise ValueError(f"anchor '{anchor}' of group '{group}' is not among its fitted series")
        
        # Anchor loading sign to the sign of the representative variable
        sign = 1.0 if loadings[anchor] >= 0.0 else -1.0
        economic_indices[:, group_idx] = sign * pca.processed_data["PC1"].to_numpy()
    
    index_names = [f"{group}_index" for group in present_groups]
    group_index_frame = pd.DataFrame(economic_indices, index=dates, columns=index_names, dtype="float64")
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        group_index_frame.to_pickle(save_path)
    
    return group_index_frame

def regime_averages(indices:pd.DataFrame, labels:pd.Series) -> pd.DataFrame:
    """
    Average each group economic index over the months assigned to each regime.
    
    Inputs:
    - indices: group indices from group_indices.
    - labels: regime of each month, e.g. RollingKMeans.labels (-1 where no fit is available, which is excluded).
    
    Outputs:
    - Frame with one row per regime ("Regime k") and one column per group index.
    """
    fitted_labels = _fitted_labels(indices, labels)
    
    # Average the PC1 (common factor for each group) score within each regime
    eligible_dates = fitted_labels.index
    averages = indices.loc[eligible_dates].groupby(fitted_labels).mean().sort_index()
    averages.index = [f"Regime {regime}" for regime in averages.index]
    return averages.astype("float64")

def plot_regime_heatmap(averages:pd.DataFrame) -> plt.Figure:
    """
    Plot the average group economic index of each regime as a heatmap.
    
    Inputs:
    - averages: output of regime_averages.
    
    Outputs:
    - Figure with group economic indices on the y axis and regimes on the x axis.
    """
    values = averages.T.to_numpy(dtype=np.float64)
    limit = np.nanmax(np.abs(values)) # Set the colour scale to the largest absolute value ignoring NaNs
    n_indices, n_regimes = values.shape
    
    fig, ax = plt.subplots(figsize=(10, 7))
    image = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto") #negative red, positive blue
    for index_idx in range(n_indices):
        for regime_idx in range(n_regimes):
            value = values[index_idx, regime_idx]
            if np.isnan(value):
                continue
            text_color = "white" if abs(value) > limit / 2 else "black"
            ax.text(regime_idx, index_idx, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=9)
    
    ax.set_xticks(range(n_regimes))
    ax.set_xticklabels(averages.index)
    ax.set_yticks(range(n_indices))
    ax.set_yticklabels(averages.columns)
    ax.set_title("Average Group Index by Regime")
    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    
    return fig

def plot_regime_overlay(prices:pd.Series, labels:pd.Series) -> plt.Figure:
    """
    Plot a price series with each regime shaded in the background.
    
    Inputs:
    - prices: price series indexed by date, e.g. the SPY close.
    - labels: regime of each month, e.g. RollingKMeans.labels. -1 (no fit) is left unshaded, 0 is the outlier regime.
    
    Outputs:
    - Figure with the price and a coloured band per regime.
    """
    dates = prices.index
    n_bars = len(dates)
    daily_labels = labels.reindex(dates, method="ffill").fillna(-1).astype("int64") # Each monthly label holds until the next one
    regimes = daily_labels.to_numpy()
    
    # Contiguous runs of the same regime; each run ends where the next begins so no gaps appear
    run_starts = _run_starts(regimes)
    run_ends = np.append(run_starts[1:], n_bars - 1)
    
    palette = plt.get_cmap("tab10")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates, prices.to_numpy(), color="black", linewidth=1.0)
    for start_bar, end_bar in zip(run_starts, run_ends):
        regime = regimes[start_bar]
        if regime < 0:
            continue
        color = "grey" if regime == 0 else palette(regime - 1)
        ax.axvspan(dates[start_bar], dates[end_bar], color=color, alpha=0.3, linewidth=0)
    
    shown_regimes = np.unique(regimes[regimes >= 0])
    legend_handles = []
    for regime in shown_regimes:
        color = "grey" if regime == 0 else palette(regime - 1)
        name = "Outlier" if regime == 0 else f"Regime {regime}"
        legend_handles.append(Patch(facecolor=color, alpha=0.3, label=name))
    
    ax.set_ylabel(prices.name if prices.name else "Price")
    ax.set_title("Price with Regime Overlay")
    ax.legend(handles=legend_handles, loc="upper left")
    plt.tight_layout()
    
    return fig

def recession_periods(indicator:pd.Series, names:dict=RECESSION_NAMES) -> pd.DataFrame:
    """
    Turn a monthly recession indicator into one row per recession.
    
    Inputs:
    - indicator: month-start indexed 0/1 series, e.g. from src.data.process.load_usrec.
    - names: a key-value pair ("YYYY-MM") -> "recession name", written at the top of each recession band. Recessions not listed get an empty name.
    
    Outputs:
    - Frame with start (first recession month), end (last day of the last recession month) and name columns.
    """
    flags = indicator.to_numpy()
    n_months = len(flags)
    run_starts = _run_starts(flags)
    last_idxs_for_each_run = np.append(run_starts[1:]-1, n_months-1) #append the last index of the final run
    is_recession = flags[run_starts] == 1
    
    months = indicator.index
    starts = months[run_starts[is_recession]]
    ends = months[last_idxs_for_each_run[is_recession]] + pd.offsets.MonthEnd(0)
    recession_names = [names.get(start.strftime("%Y-%m"), "") for start in starts]
    periods = pd.DataFrame({
        "start": pd.Series(starts, dtype="datetime64[ns]"),
        "end": pd.Series(ends, dtype="datetime64[ns]"),
        "name": pd.Series(recession_names, dtype="string")
    })
    return periods

def plot_regime_recessions(prices:pd.Series, labels:pd.Series, indicator:pd.Series, names:dict=RECESSION_NAMES, exclude_outlier:bool=False) -> plt.Figure:
    """
    Plot a price series once per regime, shading only the months in that regime, with recessions hatched on top.
    Each panel title counts the regime's months and how many of the recession months it covers over the plotted span.
    
    Inputs:
    - prices: price series indexed by date, e.g. the SPY close.
    - labels: regime of each month, e.g. RollingKMeans.labels. -1 (no fit) is never shaded, 0 is the outlier regime.
    - indicator: month-start indexed 0/1 recession series, e.g. from src.data.process.load_usrec.
    - names: a key-value pair ("YYYY-MM") -> "recession name", written at the top of each recession band.
    - exclude_outlier: whether to drop Regime 0 (the outlier regime) from the plot.
    
    Outputs:
    - Figure with one panel per regime sharing the date axis.
    """
    dates = prices.index
    n_bars = len(dates)
    daily_labels = labels.reindex(dates, method="ffill").fillna(-1).astype("int64") # Each monthly label holds until the next one
    regimes = daily_labels.to_numpy()
    run_starts = _run_starts(regimes)
    run_ends = np.append(run_starts[1:], n_bars - 1)
    
    shown_regimes = np.unique(regimes[regimes >= 0])
    if exclude_outlier:
        shown_regimes = shown_regimes[shown_regimes != 0]
    
    recessions = recession_periods(indicator, names)
    is_visible = (recessions["end"] >= dates[0]) & (recessions["start"] <= dates[-1])
    visible_recessions = recessions[is_visible]
    
    # Monthly counts over the plotted span
    label_months = labels.index.to_period("M")
    in_span = (label_months >= dates[0].to_period("M")) & (label_months <= dates[-1].to_period("M"))
    span_labels = labels[in_span]
    monthly_regimes = span_labels.to_numpy()
    is_recession_month = indicator.reindex(span_labels.index).fillna(0).to_numpy() == 1
    n_recession_months = int(is_recession_month.sum())
    
    palette = plt.get_cmap("tab10")
    n_regimes = len(shown_regimes)
    
    fig, axes = plt.subplots(n_regimes, 1, figsize=(12, 2.8 * n_regimes), sharex=True, squeeze=False)
    for ax, regime in zip(axes[:, 0], shown_regimes):
        color = "grey" if regime == 0 else palette(regime - 1)
        name = "Outlier" if regime == 0 else f"Regime {regime}"
        ax.plot(dates, prices.to_numpy(), color="black", linewidth=1.0)
        for start_bar, end_bar in zip(run_starts, run_ends):
            if regimes[start_bar] != regime:
                continue
            ax.axvspan(dates[start_bar], dates[end_bar], color=color, alpha=0.35, linewidth=0)
        
        for recession in visible_recessions.itertuples():
            ax.axvspan(recession.start, recession.end, facecolor="none", edgecolor="black", hatch="///", linewidth=0)
            ax.text(recession.start, 0.97, recession.name, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        
        in_regime = monthly_regimes == regime
        n_regime_months = int(in_regime.sum())
        n_overlap = int((in_regime & is_recession_month).sum())
        ax.set_title(f"{name}: {n_regime_months} months, {n_overlap} of {n_recession_months} recession months", fontsize=10)
        ax.set_ylabel(prices.name if prices.name else "Price")
        legend_handles = [Patch(facecolor=color, alpha=0.35, label=name), Patch(facecolor="none", edgecolor="black", hatch="///", label="NBER recession")]
        ax.legend(handles=legend_handles, loc="center left", fontsize=8)
    
    plt.tight_layout()
    
    return fig

def plot_regime_return_distributions(prices:pd.Series, labels:pd.Series, n_cols:int=2, exclude_outlier:bool=False) -> plt.Figure:
    """
    Plot the monthly return distribution of each regime as its own kernel density estimate (KDE) panel, with the skew and excess kurtosis of each regime in a text box.
    Each month-end return takes the regime of its month (labels are month-start), as in plot_regime_overlay. The dashed line marks each regime's mean monthly return.
    
    Inputs:
    - prices: month-end price series indexed by date, e.g. the SPY close from month_end_close. Returns are the percentage change between consecutive month-ends.
    - labels: regime of each month indexed by month start, e.g. RollingKMeans.labels. -1 (no fit) months are excluded, 0 is the outlier regime.
    - n_cols: number of panel columns in the grid.
    - exclude_outlier: whether to drop Regime 0 (the outlier regime) from the plot.
    
    Outputs:
    - Figure with one KDE panel per regime on a shared monthly return axis. Skew is the sample skewness and excess kurtosis is the kurtosis minus 3 (0 for a normal distribution), both computed by pandas.
    """
    monthly_returns = prices.pct_change().dropna()
    monthly_labels = labels.reindex(monthly_returns.index, method="ffill").fillna(-1).astype("int64")
    regimes = monthly_labels.to_numpy()
    returns = monthly_returns.to_numpy()
    
    shown_regimes = np.unique(regimes[regimes >= 0])
    if exclude_outlier:
        shown_regimes = shown_regimes[shown_regimes != 0]
    
    palette = plt.get_cmap("tab10")
    n_regimes = len(shown_regimes)
    n_rows = int(np.ceil(n_regimes / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows), sharex=True, squeeze=False)
    flat_axes = axes.ravel()
    for ax, regime in zip(flat_axes, shown_regimes):
        name = "Outlier" if regime == 0 else f"Regime {regime}"
        color = "grey" if regime == 0 else palette(regime - 1)
        in_regime = regimes == regime
        regime_returns = pd.Series(returns[in_regime], dtype="float64")
        n_months = len(regime_returns)
        skewness = regime_returns.skew()
        excess_kurtosis = regime_returns.kurt()
    
        sns.kdeplot(x=regime_returns, fill=True, color=color, alpha=0.3, linewidth=1.8, ax=ax)
        ax.axvline(regime_returns.mean(), color=color, linestyle="--", linewidth=1.2)
        ax.text(0.02, 0.97, f"Skew: {skewness:.2f}\nExcess kurtosis: {excess_kurtosis:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=9, bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "grey"})
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        ax.set_title(f"{name} ({n_months} months), KDE", fontsize=10)
        ax.set_xlabel(f"{prices.name} monthly return" if prices.name else "Monthly return")
        ax.set_ylabel("Density")
    
    for ax in flat_axes[n_regimes:]:
        ax.set_visible(False)
    fig.suptitle("Monthly Return Distribution by Regime (Kernel Density Estimate)")
    plt.tight_layout()
    
    return fig

def align_regime_ids(labels:pd.Series, reference:pd.Series, n_regimes:int) -> pd.Series:
    """
    Renumber regimes 1..n_regimes of one run to the reference run's regimes they share the most months with, so runs with different seeds can be compared regime by regime.
    -1 (no fit) and 0 (outlier) keep their ids, as every run defines them the same way.
    
    Inputs:
    - labels: regime of each month from one run, e.g. RollingKMeans.labels.
    - reference: regime of each month from the reference run.
    - n_regimes: number of spherical regimes, excluding the outlier regime.
    
    Outputs:
    - labels with regimes 1..n_regimes renumbered to the reference ids.
    """
    values = labels.to_numpy()
    previous = reference.reindex(labels.index, fill_value=-1).to_numpy()
    is_regime = values > 0
    clusters = np.where(is_regime, values-1, -1) # _match_labels takes raw cluster indices 0..n_regimes-1
    mapping = _match_labels(previous, clusters, n_regimes)
    
    aligned = values.copy()
    aligned[is_regime] = mapping[clusters[is_regime]]
    return pd.Series(aligned, index=labels.index, name=labels.name, dtype="int64")

def align_seed_labels(raw_labels:pd.DataFrame, reference_seed:int, n_regimes:int) -> pd.DataFrame:
    """
    Renumber every seed's regimes to the reference seed's ids with align_regime_ids, picking the reference by seed rather than by column position.
    E.g. raw_labels with columns [1, 2, ..., 10, 42] and reference_seed=42 aligns all eleven runs to the run with random_state=42.
    
    Inputs:
    - raw_labels: one column per seed of unaligned regime labels (e.g. RollingKMeans.labels), indexed by month. The reference run must be one of the columns.
    - reference_seed: column whose regime ids every other seed is renumbered to.
    - n_regimes: number of spherical regimes, excluding the outlier regime.
    
    Outputs:
    - Frame like raw_labels with aligned regime ids. The reference column is unchanged.
    """
    if reference_seed not in raw_labels.columns:
        raise ValueError(f"reference_seed {reference_seed} is not a column of raw_labels: {list(raw_labels.columns)}")
    
    reference = raw_labels[reference_seed]
    aligned_labels = {seed: align_regime_ids(raw_labels[seed], reference, n_regimes) for seed in raw_labels.columns}
    return pd.concat(aligned_labels, axis=1)

def _fitted_seed_labels(seed_labels:pd.DataFrame) -> pd.DataFrame:
    """Months where every seed has a fit (all runs share the same windows, so the -1 months are the same)."""
    is_fitted = (seed_labels >= 0).all(axis=1)
    return seed_labels[is_fitted]

def seed_stability(seed_labels:pd.DataFrame, reference_seed:int, indicator:pd.Series) -> pd.DataFrame:
    """
    Compare the regime labels of runs that differ only in their k-means seed against a reference run.
    
    Inputs:
    - seed_labels: one column per seed of regime labels aligned with align_seed_labels, indexed by month. Months without a fit (-1) are excluded.
    - reference_seed: the column the other seeds are compared to.
    - indicator: month-start indexed 0/1 recession series, e.g. from src.data.process.load_usrec.
    
    Outputs:
    - Frame with one row per seed: adjusted_rand (agreement with the reference that ignores regime ids, 1 is identical),
    label_agreement (share of months in the same aligned regime as the reference), outlier_agreement (share of months where both runs agree on outlier or not),
    recession_in_outlier (share of recession months labelled as outliers), and the number of months in each regime.
    """
    fitted = _fitted_seed_labels(seed_labels)
    reference = fitted[reference_seed].to_numpy()
    is_recession = indicator.reindex(fitted.index).fillna(0).to_numpy() == 1
    regimes = np.unique(fitted.to_numpy())
    
    n_seeds = fitted.shape[1]
    metrics = np.empty((n_seeds, 4), dtype=np.float64)
    counts = np.empty((n_seeds, len(regimes)), dtype=np.int64)
    for seed_idx, seed in enumerate(fitted.columns):
        labels = fitted[seed].to_numpy()
        metrics[seed_idx, 0] = adjusted_rand_score(reference, labels)
        metrics[seed_idx, 1] = np.mean(labels == reference)
        metrics[seed_idx, 2] = np.mean((labels == 0) == (reference == 0))
        metrics[seed_idx, 3] = np.mean(labels[is_recession] == 0)
        counts[seed_idx] = (labels[:, None] == regimes[None, :]).sum(axis=0)
    
    seeds = pd.Index(fitted.columns, name="seed")
    metric_columns = ["adjusted_rand", "label_agreement", "outlier_agreement", "recession_in_outlier"]
    count_columns = ["outlier_months" if regime == 0 else f"regime_{regime}_months" for regime in regimes]
    metric_frame = pd.DataFrame(metrics, index=seeds, columns=metric_columns, dtype="float64")
    count_frame = pd.DataFrame(counts, index=seeds, columns=count_columns, dtype="int64")
    return pd.concat([metric_frame, count_frame], axis=1)

def seed_stability_summary(stability_by_k:dict[int,pd.DataFrame], metric_columns:list[str]) -> pd.DataFrame:
    """
    Summarise seed_stability metrics per k as mean, std, min, 25%, 50%, 75% and max over the seeds.

    Inputs:
    - stability_by_k: seed_stability output per number of regimes, keyed by k, e.g. {5: stability_k5, 3: stability_k3}. Each frame has one row per seed.
    - metric_columns: metrics to summarise, e.g. ["adjusted_rand", "label_agreement"]. Other columns, such as the regime month counts, are ignored.

    Outputs:
    - Frame with one row per (metric, k) pair, metric as the outer index level and k as the inner one, with columns mean, std, min, 25%, 50%, 75%, max.
    """
    summaries = {n_regimes:stability[metric_columns].describe().T for n_regimes, stability in stability_by_k.items()}
    summary = pd.concat(summaries, names=["k", "metric"])
    summary = summary.swaplevel().sort_index(level="metric", sort_remaining=False)
    return summary[["mean", "std", "min", "25%", "50%", "75%", "max"]]

def regime_seed_agreement(seed_labels:pd.DataFrame, reference_seed:int) -> pd.DataFrame:
    """
    For each regime of the reference run, how often the other seeds put its months in the same aligned regime.
    
    Inputs:
    - seed_labels: one column per seed of regime labels aligned with align_seed_labels, indexed by month. Months without a fit (-1) are excluded.
    - reference_seed: the column whose regimes are checked.
    
    Outputs:
    - Frame with one row per reference regime: months in the reference, and the mean, min and max over the other seeds of the share of those months they label the same.
    """
    fitted = _fitted_seed_labels(seed_labels)
    reference = fitted[reference_seed].to_numpy()
    others = fitted.drop(columns=reference_seed).to_numpy()
    regimes = np.unique(reference)
    
    n_regimes = len(regimes)
    n_months = np.empty(n_regimes, dtype=np.int64)
    agreement = np.empty((n_regimes, 3), dtype=np.float64)
    for regime_idx, regime in enumerate(regimes):
        in_regime = reference == regime
        same_share = (others[in_regime] == regime).mean(axis=0) # one share per other seed
        n_months[regime_idx] = int(in_regime.sum())
        agreement[regime_idx] = [same_share.mean(), same_share.min(), same_share.max()]
    
    regime_names = pd.Index(["Outlier" if regime == 0 else f"Regime {regime}" for regime in regimes], name="regime")
    agreement_frame = pd.DataFrame(agreement, index=regime_names, columns=["mean_agreement", "min_agreement", "max_agreement"], dtype="float64")
    agreement_frame.insert(0, "n_months", pd.Series(n_months, index=regime_names, dtype="int64"))
    return agreement_frame

def plot_seed_labels(seed_labels:pd.DataFrame, indicator:pd.Series, names:dict=RECESSION_NAMES) -> plt.Figure:
    """
    Plot the aligned regime of every month as one row of coloured cells per seed, with recessions hatched on top.
    A column with one colour throughout is a month every seed agrees on.
    
    Inputs:
    - seed_labels: one column per seed of regime labels aligned with align_seed_labels, indexed by month start. Months without a fit (-1) are excluded.
    - indicator: month-start indexed 0/1 recession series, e.g. from src.data.process.load_usrec.
    - names: first recession month ("YYYY-MM") -> name, written above each recession band.
    
    Outputs:
    - Figure with months on the x axis and seeds on the y axis.
    """
    fitted = _fitted_seed_labels(seed_labels)
    dates = fitted.index
    values = fitted.T.to_numpy(dtype=np.int64)
    n_seeds = values.shape[0]
    
    palette = plt.get_cmap("tab10")
    max_regime = int(values.max())
    colors = ["grey" if regime == 0 else palette(regime - 1) for regime in range(max_regime + 1)]
    first_day = date2num(dates[0])
    last_day = date2num(dates[-1] + pd.offsets.MonthBegin(1)) # the last cell covers its whole month
    
    recessions = recession_periods(indicator, names)
    is_visible = (recessions["end"] >= dates[0]) & (recessions["start"] <= dates[-1])
    visible_recessions = recessions[is_visible]
    
    fig, ax = plt.subplots(figsize=(12, 0.4 * n_seeds + 2))
    ax.imshow(values, aspect="auto", interpolation="nearest", cmap=ListedColormap(colors), vmin=-0.5, vmax=max_regime + 0.5, extent=(first_day, last_day, n_seeds, 0))
    for recession in visible_recessions.itertuples():
        ax.axvspan(recession.start, recession.end, facecolor="none", edgecolor="black", hatch="///", linewidth=0)
        ax.text(recession.start, 1.01, recession.name, transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=8)
    
    ax.xaxis_date()
    ax.set_yticks(np.arange(n_seeds) + 0.5)
    ax.set_yticklabels([f"seed {seed}" for seed in fitted.columns])
    legend_handles = [Patch(facecolor=colors[regime], label="Outlier" if regime == 0 else f"Regime {regime}") for regime in range(max_regime + 1)]
    legend_handles.append(Patch(facecolor="none", edgecolor="black", hatch="///", label="NBER recession"))
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax.set_title("Aligned Regime by Seed", pad=16)
    plt.tight_layout()
    
    return fig

def plot_regime_boxplots(indices:pd.DataFrame, labels:pd.Series, n_cols:int=2, exclude_outlier:bool=False) -> plt.Figure:
    """
    Plot the distribution of each group economic index within each regime as box plots, one panel per index.
    Each regime is labelled with its number of months, so thin regimes can be read with caution.
    
    Inputs:
    - indices: group indices from group_indices.
    - labels: regime of each month, e.g. RollingKMeans.labels (-1 where no fit is available, which is excluded).
    - n_cols: number of panel columns in the grid.
    - exclude_outlier: whether to drop Regime 0 (the outlier regime) from the plot.
    
    Outputs:
    - Figure with one box plot panel per group index and regimes on the x axis. The dashed line marks the full-sample mean of 0.
    """
    fitted_labels = _fitted_labels(indices, labels)
    if exclude_outlier:
        fitted_labels = fitted_labels[fitted_labels != 0]
    regimes = np.sort(fitted_labels.unique())
    sizes = fitted_labels.value_counts()
    tick_labels = [f"Regime {regime} (n={sizes[regime]})" for regime in regimes]
    
    n_indices = indices.shape[1]
    n_rows = int(np.ceil(n_indices / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 3.5 * n_rows), squeeze=False)
    flat_axes = axes.ravel()
    for index_idx, column in enumerate(indices.columns):
        ax = flat_axes[index_idx]
        values = indices.loc[fitted_labels.index, column]
        by_regime = [values[fitted_labels == regime].to_numpy() for regime in regimes]
        ax.boxplot(by_regime)
        ax.axhline(0.0, color="grey", linestyle="--", linewidth=0.8)
        ax.set_xticklabels(tick_labels, rotation=30, ha="right")
        ax.set_title(column)
    
    for ax in flat_axes[n_indices:]:
        ax.set_visible(False)
    plt.tight_layout()
    
    return fig
