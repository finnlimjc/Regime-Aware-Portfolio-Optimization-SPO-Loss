import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data.fred_md_groups import *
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

def _present_groups(groups:dict, data:pd.DataFrame) -> dict:
    """Keep only the columns found in data, dropping groups that are left empty."""
    present_groups = {}
    for group, columns in groups.items():
        present = [column for column in columns if column in data.columns]
        if present:
            present_groups[group] = present
    return present_groups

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
    shared_dates = labels.index.intersection(indices.index)
    fitted_labels = labels.loc[shared_dates]
    fitted_labels = fitted_labels[fitted_labels >= 0] # Exclude months with no fit
    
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
