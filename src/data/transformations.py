import numpy as np
import pandas as pd

def _apply_tcode(series:pd.Series, tcode:int) -> pd.Series:
    """
    FRED-MD t-codes (McCracken and Ng, 2016): 1 level, 2 diff, 3 second diff, 4 log,
    5 diff log, 6 second diff log, 7 diff of percent change.
    
    Source: https://fraser.stlouisfed.org/title/working-papers-federal-reserve-bank-st-louis-9029/fred-md-a-monthly-database-macroeconomic-research-716800?page=28
    """
    if tcode == 1:
        out = series
    elif tcode == 2:
        out = series.diff()
    elif tcode == 3:
        out = series.diff().diff()
    elif tcode == 4:
        out = np.log(series)
    elif tcode == 5:
        out = np.log(series).diff()
    elif tcode == 6:
        out = np.log(series).diff().diff()
    elif tcode == 7:
        out = series.pct_change().diff()
    else:
        raise ValueError(f"Unknown FRED-MD t-code: {tcode}")
    
    return out

def apply_tcodes(window:pd.DataFrame, tcodes:pd.Series) -> pd.DataFrame:
    """
    Apply the FRED-MD transformation codes to a window of the panel.
    
    Source: FRED-MD t-codes (McCracken and Ng, 2016): 1 level, 2 diff, 3 second diff, 4 log,
    5 diff log, 6 second diff log, 7 diff of percent change.
    
    Inputs:
    - window: slice of the cleaned panel (expanding or sliding). Only its own rows are used.
    - tcodes: t-code per column of window.
    
    Outputs:
    - Transformed window with the same index and columns. NaNs introduced by differencing are kept.
    """
    transformed = pd.DataFrame(index=window.index, columns=window.columns, dtype="float64")
    for column in window.columns:
        transformed[column] = _apply_tcode(window[column], int(tcodes[column]))
    
    return transformed

def month_end_close(daily:pd.DataFrame) -> pd.DataFrame:
    closes = daily["Close"].resample("ME").last()
    return closes

def month_start_open(daily:pd.DataFrame) -> pd.DataFrame:
    opens = daily["Open"].resample("MS").first()
    return opens

def align_to_prices(fred_md_panel:pd.DataFrame, prices:pd.DataFrame) -> pd.DataFrame:
    """
    Keep only the rows of a FRED-MD panel whose dates are also price month-ends. No dates are shifted:
    the panel must already be indexed by the month-end close at which each row is first usable.
    A FRED-MD row labelled 1 Jul holds July data and is released in mid-Aug, so move it to 31 Jul (+ MonthEnd(0)) and then
    to 31 Aug with align_to_release(panel, 1) before calling this.
    
    Inputs:
    - fred_md_panel: FRED-MD panel indexed by the month-end at which each row is first usable.
    - prices: month-end prices whose index defines the dates to keep.
    
    Outputs:
    - Panel restricted to dates present in both panel and prices so no NaN rows are introduced.
    """
    shared_dates = fred_md_panel.index.intersection(prices.index)
    return fred_md_panel.loc[shared_dates]

def complete_rows(panel:pd.DataFrame) -> pd.DataFrame:
    """
    Drop the rows before the first row where every column is non-NA, while later NaNs are kept.
    
    Inputs:
    - panel: A dataframe sorted and indexed by date in ascending order.
    
    Outputs:
    - Panel starting at the first fully non-NA row.
    """
    all_present = panel.notna().all(axis=1)
    first_complete = all_present.idxmax() #first True
    if not all_present.any():
        raise ValueError("No row has all columns non-NA")
    trimmed = panel.loc[first_complete:]
    
    return trimmed

def standardize(window:pd.DataFrame) -> pd.DataFrame:
    """
    Demean and scale each column using the statistics of the window only.
    
    Inputs:
    - window: slice of the (transformed) panel. Statistics ignore NaNs and never see data outside it.
    
    Outputs:
    - Standardized window with the same index and columns.
    """
    mean = window.mean()
    std = window.std(ddof=1).replace(0.0, np.nan) #constant columns would divide by zero
    standardized = (window - mean) / std
    
    return standardized

def align_to_release(panel:pd.DataFrame, release_lag:int=1) -> pd.DataFrame:
    """
    Re-index a month-end panel from its observation month to the first month-end close at which it is published.
    The Fama-French row for September is not out by mid-Oct, so with release_lag=1 it is first usable at the 31 Oct close.
    Rows that move together (e.g. factors and the ETF returns of the same month) stay paired, and .loc[:t] only returns data known at t.
    
    Inputs:
    - panel: frame indexed by observation month-end.
    - release_lag: number of month-ends between the end of the observation month and the first close that can use it.
    
    Outputs:
    - Panel with the same rows and columns, indexed by release month-end.
    """
    if release_lag < 0:
        raise ValueError(f"release_lag must be non-negative, got {release_lag}")
    if not panel.index.is_month_end.all():
        raise ValueError("panel must be indexed by month-end dates")
    
    released = panel.copy()
    released.index = released.index + pd.offsets.MonthEnd(release_lag) # 2026-08-31 -> 2026-10-31 for release_lag=2
    
    return released
