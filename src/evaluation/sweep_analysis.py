import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from src.evaluation.performance import performance_summary

DIVERGING_COLORS = ["#e34948", "#f0efec", "#2a78d6"] #red (worse) -> neutral gray -> blue (better)
SEQUENTIAL_COLORS = ["#86b6ef", "#2a78d6", "#0d366b"] #light blue (low) -> dark blue (high)
ALPHA_COLORS = {False: "#f47230", True: "#257de0"} #orange and blue, the first two slots of a colourblind-checked categorical palette
ALPHA_LABELS = {False: "Without alpha", True: "With alpha"}
BOX_WIDTH = 0.35
BOX_SPACING = 1.15 #distance between the centres of a group's two boxes in box widths, so a small gap separates them
MEAN_MARKER = dict(marker="D", markersize=5, markerfacecolor="white", markeredgecolor="#222222")
MIN_OPACITY = 0.05
MAX_OPACITY = 0.95
OPACITY_EXPONENT = 4 #higher fades more of the low and middle ranked points

def _is_successful(permutation:int, weights:object) -> bool:
    """True if weights is a DataFrame. Otherwise warn that this permutation is skipped, showing weights (the error message from run_sweep), and return False."""
    is_successful = isinstance(weights, pd.DataFrame)
    if not is_successful:
        warnings.warn(f"Permutation {permutation} failed and is skipped: {weights}", stacklevel=3) #point at the caller of the public function
    
    return is_successful

def net_returns(weights:pd.DataFrame, realised:pd.DataFrame, cost:float) -> pd.Series:
    """
    Portfolio return net of a fixed cost per unit of turnover, on the dates of weights and used after backtest is completed (post-backtest adjustment).
    
    Inputs:
    - weights: decision weights indexed by decision date, one column per asset, without NaN rows.
    - realised: holding return of each trade on the same dates and columns.
    - cost: charge per unit of turnover, e.g. 0.001 for 10 bp.
    
    Outputs:
    - Net return at each date of weights.
    """
    gross = (weights * realised.loc[weights.index]).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1) #first row diff is NaN, which sum treats as 0
    turnover_cost = turnover * cost
    return gross - turnover_cost

def common_report_dates(weights_list:list[pd.DataFrame], start:str|None=None) -> pd.DatetimeIndex:
    """
    Decision dates at which every successful permutation has trained weights, so a sweep is scored on the same dates for all of them.
    A row is trained when it has no NaN in any column, so dates before a model is trained (e.g. before SPO+ has enough samples) are dropped.
    
    Inputs:
    - weights_list: one entry per permutation in grid row order. A successful permutation is a DataFrame indexed by decision date with one column per asset.
    A failed permutation is any other object (the error message from run_sweep) and is skipped with a warning. The first successful entry sets the starting index.
    - start: earliest date to keep, inclusive, compared against the index, e.g. "2020-04-30". None keeps every common date.
    
    Outputs:
    - DatetimeIndex of the common trained dates, in the index order of the first successful permutation, filtered to dates >= start.
    Example: permutation A is trained on 2020-01-31 to 2020-06-30, permutation B on 2020-03-31 to 2020-12-31, plus one failed entry, and start="2020-04-30".
    The result is 2020-04-30, 2020-05-31 and 2020-06-30. Raises IndexError when no permutation succeeded.
    """
    dates = None
    for permutation, weights in enumerate(weights_list):
        if not _is_successful(permutation, weights):
            continue
        
        if dates is None:
            dates = weights.index
        
        trained = weights.index[weights.notna().all(axis=1)]
        dates = dates.intersection(trained)
    
    if dates is None:
        raise IndexError("No permutation succeeded, so there are no report dates.")
    
    if start is not None:
        dates = dates[dates >= start]
    
    return dates

def sweep_performance(grid:pd.DataFrame, weights_list:list[pd.DataFrame], realised:pd.DataFrame, report_dates:pd.DatetimeIndex, cost:float) -> pd.DataFrame:
    """
    Net performance of every permutation of a sweep over the same report dates.
    
    Inputs:
    - grid: permutations from make_grid.
    - weights_list: weights of each permutation in grid row order, or a non-DataFrame (the error message from run_sweep) for a failed permutation.
    - realised: holding return of each trade indexed by decision date.
    - report_dates: dates to score on, e.g. from common_report_dates.
    - cost: charge per unit of turnover, as in net_returns.
    
    Outputs:
    - grid with the performance_summary columns of the net returns and the average monthly turnover appended. Failed permutations are NaN and raise a warning.
    """
    n_permutations = len(grid)
    returns = np.full((len(report_dates), n_permutations), np.nan, dtype=np.float64)
    turnover = np.full(n_permutations, np.nan, dtype=np.float64)
    
    for permutation, weights in enumerate(weights_list):
        if not _is_successful(permutation, weights):
            continue
        
        report_weights = weights.loc[report_dates]
        returns[:, permutation] = net_returns(report_weights, realised, cost).to_numpy(dtype=np.float64)
        turnover[permutation] = report_weights.diff().abs().sum(axis=1).iloc[1:].mean()
    
    summary = performance_summary(pd.DataFrame(returns, index=report_dates, columns=grid.index, dtype="float64"))
    summary["Avg monthly turnover"] = turnover
    return pd.concat([grid, summary], axis=1)

def _neighbour_permutation_idxs_after(positions:np.ndarray, permutation:int, n_steps:int) -> np.ndarray:
    """Indices of the permutations after permutation whose axis positions are all within n_steps of its own."""
    positions_after = positions[permutation + 1:]
    largest_gap = np.abs(positions_after - positions[permutation]).max(axis=1)
    is_neighbour = largest_gap <= n_steps
    neighbour_idxs_in_positions_after = np.flatnonzero(is_neighbour)
    neighbour_permutation_idxs = neighbour_idxs_in_positions_after + permutation + 1
    return neighbour_permutation_idxs

def neighbour_pairs(grid:pd.DataFrame, axes:dict[str, list], n_steps:int=1) -> np.ndarray:
    """
    After a parameter sweep you have a score for every permutation, such as net Sharpe. 
    The best score alone can mislead, because one permutation can do well by luck.
    This finds which permutations are each other's close alternatives, 
    meaning they are at most n_steps positions apart on every parameter, diagonals included.
    
    Inputs:
    - grid: permutations from make_grid, one row per permutation and one column per axis. 
    A permutation index is its row number in grid, counted from 0 (0..n-1), not its index label.
    - axes:  e.g. {"premia_span": [12, 24, None], "premia_halflife": [6, 12, None]}.
    Every grid value must appear in its axis list (matched by identity or equality, so None works), otherwise ValueError is raised.
    - n_steps: largest difference in axis position between neighbours on any one axis.
    
    Outputs:
    - Pairs of permutation indices, shape (n_pairs, 2), lower index first, ordered by the lower index and then by the higher one.
    Example: the axes above with exclude=premia_exclusive give the grid rows 0 (12, None), 1 (24, None), 2 (None, 6), 3 (None, 12), 4 (None, None) as (span, halflife).
    With n_steps=1 the result is [[0, 1], [1, 3], [1, 4], [2, 3], [3, 4]], where index 0 starts from the first eligible pair, span 12 and halflife None not span=12 and halflife=6.
    """
    n_permutations = len(grid)
    positions = np.empty((n_permutations, len(axes)), dtype=np.int64)
    for axis_idx, (name, axis_values) in enumerate(axes.items()):
        for permutation, value in enumerate(grid[name]):
            positions[permutation, axis_idx] = axis_values.index(value)
    
    # Compare each permutation with the permutations after it only, so each pair is found once
    neighbour_permutation_idxs_after_each_permutation = [_neighbour_permutation_idxs_after(positions, permutation, n_steps) for permutation in range(n_permutations)]
    n_neighbours_after_each_permutation = np.array([len(permutation_idxs) for permutation_idxs in neighbour_permutation_idxs_after_each_permutation], dtype=np.int64)
    lower_permutation_idxs_of_pairs = np.repeat(np.arange(n_permutations), n_neighbours_after_each_permutation)
    upper_permutation_idxs_of_pairs = np.concatenate(neighbour_permutation_idxs_after_each_permutation)
    pairs_of_permutation_idxs = np.column_stack([lower_permutation_idxs_of_pairs, upper_permutation_idxs_of_pairs])
    return pairs_of_permutation_idxs

def _neighbour_lists(pairs:np.ndarray, n_permutations:int) -> list[np.ndarray]:
    """Neighbour row positions of each permutation, from pairs listed once."""
    both_ways = np.concatenate([pairs, pairs[:, ::-1]], axis=0)
    return [both_ways[both_ways[:, 0] == permutation, 1] for permutation in range(n_permutations)]

def neighbour_stability(scores:pd.Series, pairs:np.ndarray, k:float=2.0) -> pd.DataFrame:
    """
    How much a score changes between each permutation and its grid neighbours, to find stable regions rather than isolated peaks.
    NaN scores (failed permutations) are ignored as neighbours.
    
    Inputs:
    - scores: one score per permutation in grid row order, higher is better, e.g. the Sharpe column of sweep_performance.
    - pairs: neighbour pairs from neighbour_pairs.
    - k: weight of the dispersion penalty in plateau_score, default set to 2.0.
    
    Outputs:
    - One row per permutation with score, n_neighbours, the neighbour mean, std, min, 25th, 50th and 75th percentiles and max,
    and plateau_score (mean of the permutation and its neighbours minus k times their std). A high plateau_score marks a permutation in a good and flat region.
    """
    values = scores.to_numpy(dtype=np.float64)
    n_permutations = len(values)
    neighbours = _neighbour_lists(pairs, n_permutations)
    PERCENTILES = [25, 50, 75]
    columns = ["n_neighbours", "neighbour_mean", "neighbour_std", "neighbour_min", "neighbour_p25", "neighbour_p50", "neighbour_p75", "neighbour_max", "plateau_score"]
    stats = np.full((n_permutations, len(columns)), np.nan, dtype=np.float64)
    for permutation in range(n_permutations):
        neighbour_scores = values[neighbours[permutation]]
        neighbour_scores = neighbour_scores[~np.isnan(neighbour_scores)]
        stats[permutation, 0] = len(neighbour_scores)
        if len(neighbour_scores) == 0 or np.isnan(values[permutation]):
            continue
        
        region = np.append(neighbour_scores, values[permutation])
        stats[permutation, 1] = neighbour_scores.mean()
        stats[permutation, 2] = neighbour_scores.std(ddof=1)
        stats[permutation, 3] = neighbour_scores.min()
        stats[permutation, 4:7] = np.percentile(neighbour_scores, PERCENTILES)
        stats[permutation, 7] = neighbour_scores.max()
        stats[permutation, 8] = region.mean() - k*region.std(ddof=1)
    
    stability = pd.DataFrame(stats, index=scores.index, columns=columns, dtype="float64")
    stability.insert(0, "score", values)
    return stability

def neighbour_weight_distance(weights_list:list, pairs:np.ndarray, report_dates:pd.DatetimeIndex) -> pd.Series:
    """
    How much the decisions change between each permutation and its grid neighbours: the mean over neighbours of the time-averaged L1 distance between their weights.
    0 means the neighbours hold the same portfolio; 2 means fully different long-only portfolios.
    
    Inputs:
    - weights_list: weights of each permutation in grid row order, or a non-DataFrame for a failed permutation (its pairs are ignored with a warning).
    - pairs: neighbour pairs from neighbour_pairs.
    - report_dates: dates to compare the weights on.
    
    Outputs:
    - Mean neighbour weight distance of each permutation, NaN without a successful neighbour.
    """
    n_permutations = len(weights_list)
    n_pairs = len(pairs)
    distances = np.full(n_pairs, np.nan, dtype=np.float64)
    for pair_idx, (first, second) in enumerate(pairs):
        is_first_successful = _is_successful(first, weights_list[first])
        is_second_successful = _is_successful(second, weights_list[second]) #checked separately so both failures are warned
        if not (is_first_successful and is_second_successful):
            continue
        
        first_weights = weights_list[first].loc[report_dates].to_numpy(dtype=np.float64)
        second_weights = weights_list[second].loc[report_dates].to_numpy(dtype=np.float64)
        distances[pair_idx] = np.abs(first_weights - second_weights).sum(axis=1).mean()
    
    # Each pair's distance counts towards both of its permutations
    distances_by_lower_permutation = pd.DataFrame({"permutation_idx": pairs[:, 0], "distance": distances}, dtype="float64")
    distances_by_upper_permutation = pd.DataFrame({"permutation_idx": pairs[:, 1], "distance": distances}, dtype="float64")
    distances_by_either_permutation = pd.concat([distances_by_lower_permutation, distances_by_upper_permutation])
    
    mean_distance_of_paired_permutations = distances_by_either_permutation.groupby("permutation_idx")["distance"].mean()
    mean_distance = mean_distance_of_paired_permutations.reindex(range(n_permutations)) #NaN for permutations in no pair
    return mean_distance.rename("neighbour_weight_distance").rename_axis(None) #drop the groupby key as the index name

def plot_sweep_heatmap(table:pd.DataFrame, x:str, y:str, value:str, fixed:dict|None=None, aggregate:str="mean", is_higher_better:bool=True) -> plt.Figure:
    """
    Heatmap of a sweep score over two axes, to see whether good values form a flat region or sit next to much worse ones.
    The colour scale diverges from the median shown, so blue cells are better than it and red cells worse.
    
    Inputs:
    - table: sweep_performance output (or any frame with the grid columns and value).
    - x, y: grid columns for the heatmap columns and rows, in the order they appear in table (the axes order).
    - value: column to show, e.g. "Sharpe".
    - fixed: {column: value} kept fixed, e.g. {"include_alpha": True}. None keeps every row.
    - aggregate: how the remaining axes are combined in each cell, e.g. "mean", "min" (worst case) or "max".
    - is_higher_better: whether a higher value is better (Sharpe) and shown blue. False shows lower values blue, e.g. for "neighbour_weight_distance".

    Outputs:
    - Figure of value against x and y, with each cell annotated.
    """
    rows = table
    if fixed is not None:
        for column, fixed_value in fixed.items():
            rows = rows[rows[column].map(lambda cell: cell is fixed_value or cell == fixed_value)]
    
    x_labels = rows[x].map(str).astype("object")
    y_labels = rows[y].map(str).astype("object")
    cells = rows[value].groupby([y_labels, x_labels], sort=False).agg(aggregate).unstack()
    cells = cells.reindex(index=pd.unique(y_labels), columns=pd.unique(x_labels))
    values = cells.to_numpy(dtype=np.float64)
    
    centre = np.nanmedian(values)
    spread = max(np.nanmax(np.abs(values - centre)), 1e-12) #equal arms so the colour step means the same above and below the median
    norm = TwoSlopeNorm(vcenter=centre, vmin=centre - spread, vmax=centre + spread)
    colors = DIVERGING_COLORS if is_higher_better else DIVERGING_COLORS[::-1]
    cmap = LinearSegmentedColormap.from_list("sweep_diverging", colors)
    
    fig, ax = plt.subplots(figsize=(1.4 * values.shape[1] + 3, 0.6 * values.shape[0] + 2))
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    n_rows, n_cols = values.shape
    for row in range(n_rows):
        for col in range(n_cols):
            if not np.isnan(values[row, col]):
                ax.text(col, row, f"{values[row, col]:.3f}", ha="center", va="center", color="#222222", fontsize=9)
    
    ax.set_xticks(np.arange(n_cols), labels=cells.columns)
    ax.set_yticks(np.arange(n_rows), labels=cells.index)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    fixed_text = "" if fixed is None else "\n" + ", ".join(f"{column}={fixed_value}" for column, fixed_value in fixed.items())
    ax.set_title(f"{value} ({aggregate} over other axes){fixed_text}")
    fig.colorbar(image, ax=ax, label=value)
    plt.tight_layout()
    
    return fig

def plot_boxes_by_alpha(table:pd.DataFrame, group:str, value:str, x_label:str, y_label:str, title:str, y_max:float, is_percentage:bool=False) -> plt.Figure:
    """
    Box plot of a sweep value, with one box without alpha and one with alpha for each group on the horizontal axis. Diamonds mark the means.

    Inputs:
    - table: one row per value shown, with the include_alpha, group and value columns, e.g. one row per permutation.
    - group: column whose values make up the horizontal axis, e.g. "premia_span". None is a group like any other value.
    - value: numeric column shown in the boxes, e.g. "avg_invested". NaN values (e.g. failed permutations) are left out.
    - x_label, y_label: labels of the horizontal and vertical axes.
    - title: title of the chart.
    - y_max: top of the vertical axis, which starts at 0. Leave room above the highest boxes for the legend.
    - is_percentage: whether the vertical axis shows fractions as percentages, e.g. 0.4 as 40%.

    Outputs:
    - Figure with the groups in the order they first appear in table.
    """
    group_labels_of_rows = table[group].map(str) #str, so a None group can be matched like any other
    group_labels_of_axis = pd.unique(group_labels_of_rows)
    n_groups = len(group_labels_of_axis)
    is_alpha_included = table["include_alpha"].to_numpy(dtype=bool)
    is_present = table[value].notna().to_numpy(dtype=bool)

    fig, ax = plt.subplots(figsize=(11, 5))
    for alpha_idx, is_alpha in enumerate([False, True]):
        is_of_alpha_setting = is_present & (is_alpha_included == is_alpha)
        is_in_boxes = [is_of_alpha_setting & (group_labels_of_rows == group_label).to_numpy(dtype=bool) for group_label in group_labels_of_axis]
        values_of_boxes = [table.loc[is_in_box, value].to_numpy(dtype=np.float64) for is_in_box in is_in_boxes]
        box_positions = np.arange(n_groups) + (alpha_idx - 0.5) * BOX_WIDTH * BOX_SPACING

        color = ALPHA_COLORS[is_alpha]
        box_style = dict(facecolor=color, edgecolor=color, alpha=0.75)
        median_style = dict(color="#222222", linewidth=1.5)
        line_style = dict(color=color)
        outlier_style = dict(marker="o", markersize=4, markerfacecolor=color, markeredgecolor="none", alpha=0.6)
        ax.boxplot(values_of_boxes, positions=box_positions, widths=BOX_WIDTH, patch_artist=True, showmeans=True, meanprops=MEAN_MARKER, boxprops=box_style, medianprops=median_style, whiskerprops=line_style, capprops=line_style, flierprops=outlier_style)

    legend_handles = [Patch(facecolor=ALPHA_COLORS[is_alpha], alpha=0.75, label=ALPHA_LABELS[is_alpha]) for is_alpha in [False, True]]
    mean_handle = ax.plot([], [], linestyle="none", label="Mean", **MEAN_MARKER)[0] #empty line, only for the legend entry
    ax.legend(handles=legend_handles + [mean_handle], loc="upper left", ncol=3, frameon=False)
    ax.set_xticks(np.arange(n_groups), labels=group_labels_of_axis)
    ax.set_xlabel(x_label)
    ax.set_ylim(0, y_max)
    if is_percentage:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))

    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    return fig

def plot_stability_scatter(stability:pd.DataFrame, x:str="plateau_score", y:str="neighbour_weight_distance", color:str="score") -> go.Figure:
    """
    Interactive scatter of every permutation of a sweep, to pick one that is both good and stable: hovering a point shows all of its columns.
    With the defaults, the best permutations sit at the bottom right: a high plateau_score (a good and flat Sharpe region)
    and a low neighbour_weight_distance (neighbours that hold similar portfolios). Points with a higher color value (Sharpe) are darker, more opaque and drawn on top.
    
    Inputs:
    - stability: one row per permutation with the grid columns and the x, y and color columns, e.g. the grid with neighbour_stability
    and neighbour_weight_distance appended (the second output of evaluate_sweep in 05_spo_parameter_sweep), not sweep_performance alone.
    - x, y: columns for the horizontal and vertical axes.
    - color: numeric column that shades the markers, by default score (the Sharpe in the second output of evaluate_sweep).
    
    Outputs:
    - Plotly figure with one marker per permutation, labelled by its index in the hover text. Rows with NaN in x or y (e.g. failed permutations) are left out.
    """
    is_plotted = stability[x].notna() & stability[y].notna()
    points = stability[is_plotted].sort_values(color, na_position="first") #later points are drawn on top, so high values are not buried
    n_points = len(points)
    n_columns = len(points.columns)
    
    # One hover line per column, under a header line naming the permutation
    hover_text = np.empty(n_points, dtype=object)
    for point_idx, (permutation, row) in enumerate(zip(points.index, points.to_dict(orient="records"))):
        hover_lines = np.empty(n_columns + 1, dtype=object)
        hover_lines[0] = f"<b>permutation {permutation}</b>"
        
        for column_idx, (column, value) in enumerate(row.items()):
            is_float = isinstance(value, float)
            cell_text = f"{value:.4g}" if is_float else str(value) #int, bool and None are shown as they are
            hover_lines[column_idx + 1] = f"{column}: {cell_text}"
        
        hover_text[point_idx] = "<br>".join(hover_lines)
    
    colorscale = [[position, hex_color] for position, hex_color in zip(np.linspace(0, 1, len(SEQUENTIAL_COLORS)), SEQUENTIAL_COLORS)]
    color_rank = points[color].rank(pct=True).fillna(0.0) #rank rather than value, so outliers do not change how many points stand out
    opacity = MIN_OPACITY + (MAX_OPACITY - MIN_OPACITY) * color_rank**OPACITY_EXPONENT
    marker = dict(size=8, opacity=opacity, color=points[color], colorscale=colorscale, showscale=True, colorbar=dict(title=color), line=dict(width=0))
    scatter = go.Scatter(x=points[x], y=points[y], mode="markers", marker=marker, hovertext=hover_text, hovertemplate="%{hovertext}<extra></extra>")
    fig = go.Figure(scatter)
    fig.update_layout(template="plotly_white", title=f"{y} against {x} ({len(points)} permutations)", xaxis_title=x, yaxis_title=y, width=800, height=550)
    
    return fig
