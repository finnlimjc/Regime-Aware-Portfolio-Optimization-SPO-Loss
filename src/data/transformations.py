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

def standardize(window:pd.DataFrame) -> pd.DataFrame:
    """
    Demean and scale each column using the statistics of the window only.
    
    Inputs:
    - window: slice of the (transformed) panel. Statistics ignore NaNs and never see data outside it.
    
    Outputs:
    - Standardized window with the same index and columns.
    """
    mean = window.mean()
    std = window.std(ddof=0).replace(0.0, np.nan) #constant columns would divide by zero
    standardized = (window - mean) / std
    
    return standardized