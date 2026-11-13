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

def release_schedule(observation_dates:pd.DatetimeIndex, release_lag:int=1) -> pd.DataFrame:
    """
    Timeline of each observation month: when it is published and when it is first traded on.
    Data is published at a month-end close and traded at the next open. With release_lag=1 the January row (31 Jan)
    is published at the 28 Feb close, and its decision_date is 1 Mar, the open that starts the March holding month.
    
    Inputs:
    - observation_dates: month-end dates of the months the data covers.
    - release_lag: month-ends between the end of the observation month and its publication.
    
    Outputs:
    - Frame indexed by observation_date with columns publication_date and decision_date, one row per observation month.
    """
    if release_lag < 0:
        raise ValueError(f"release_lag must be non-negative, got {release_lag}")
    if not observation_dates.is_month_end.all():
        raise ValueError("observation_dates must be month-end dates")
    
    publication_dates = observation_dates + pd.offsets.MonthEnd(release_lag) # 2026-08-31 -> 2026-10-31 for release_lag=2
    decision_dates = publication_dates + pd.offsets.Day(1)
    schedule = pd.DataFrame({"publication_date":publication_dates, "decision_date":decision_dates}, index=pd.DatetimeIndex(observation_dates, name="observation_date"), dtype="datetime64[ns]")
    
    return schedule

def align_to_publication(macro_panel:pd.DataFrame, factors:pd.DataFrame, close_returns:pd.DataFrame, schedule:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Pair the macro panel, factors and close returns by the month they measure, then index all three by the month-end close at which that month is published.
    With release_lag=1 the January macro row, January factors and January asset returns all land on the 28 Feb row, so the factors are regressed on the same month's
    returns and .loc[:t] only returns data published by t.
    
    Inputs:
    - macro_panel: tcode-transformed macro panel indexed by observation month-end (FRED-MD 1 Jul -> 31 Jul).
    - factors: Fama-French frame indexed by observation month-end.
    - close_returns: calendar-month close-to-close returns indexed by observation month-end (the close_return of price_timeline).
    - schedule: release_schedule of the observation months to keep. In our case, the schedule of the macro_panel.
    
    Outputs:
    - macro_panel, factors and close_returns with identical publication_date indexes. Months missing from an input are NaN rows (e.g. ETF returns before 2000).
    """
    observation_dates = schedule.index
    publication_dates = pd.DatetimeIndex(schedule["publication_date"], name="publication_date")
    
    # Align the index to schedule and replace it with publication_date
    aligned_macro = macro_panel.reindex(observation_dates).set_axis(publication_dates)
    aligned_factors = factors.reindex(observation_dates).set_axis(publication_dates)
    aligned_returns = close_returns.reindex(observation_dates).set_axis(publication_dates)
    
    return aligned_macro, aligned_factors, aligned_returns

def price_timeline(daily:pd.DataFrame) -> pd.DataFrame:
    """
    One-shot price table with one row per calendar month, indexed by observation_date, the month-end close of that month (e.g. 2026-02-28).
    The close_return of a row measures its own month, and is paired with the macro and factor rows of the same month by align_to_publication.
    The forward_return of a row is the month after its close: a forecast dated by publication_date (28 Feb) is filled at the first March open
    (release_schedule calls 1 Mar the decision_date) and held to the first April open, so the 28 Feb row's forward_return is its realised return.
    
    Inputs:
    - daily: daily OHLC prices with the field in the first column level and the ticker in the second.
    
    Outputs:
    - Frame with (field, ticker) columns, shown for the 28 Feb row:
        - close_price: 28 Feb close.
        - close_return: return over February (31 Jan close to 28 Feb close).
        - fill_price: first March open.
        - next_fill_price: first April open.
        - forward_return: first March open to first April open, the March holding month.
    """
    close_price = month_end_close(daily)
    close_return = close_price.pct_change()
    
    open_price = month_start_open(daily)
    open_price.index = open_price.index - pd.offsets.Day(1) #the 1 Mar open moves to 28 Feb: the first fill after the 28 Feb decision
    fill_price = open_price.reindex(close_price.index)
    next_fill_price = open_price.shift(-1).reindex(close_price.index)
    forward_return = next_fill_price / fill_price - 1.0
    
    columns = {"close_price":close_price, "close_return":close_return, "fill_price":fill_price, "next_fill_price":next_fill_price, "forward_return":forward_return}
    timeline = pd.concat(columns, axis=1)
    timeline.index.name = "observation_date"
    
    return timeline

def trade_timeline(daily:pd.DataFrame) -> pd.DataFrame:
    """
    One-shot trade table with one row per monthly trade, indexed by decision_date, the month start whose first open fills the trade (e.g. 2026-03-01).
    A trade is decided on the information published by the close before decision_date (to_decision_dates), filled at its first open and closed at the
    first open of the next month, when the next trade is filled. Its holding_return is therefore only known after the next decision, on the row after next.
    
    Inputs:
    - daily: daily OHLC prices with the field in the first column level and the ticker in the second.
    
    Outputs:
    - Frame with (field, ticker) columns, shown for the 1 Mar row:
        - fill_price: first March open.
        - exit_price: first April open.
        - holding_return: first March open to first April open, NaN on the last row while the trade is open.
    """
    fill_price = month_start_open(daily)
    exit_price = fill_price.shift(-1)
    holding_return = exit_price / fill_price - 1.0
    
    columns = {"fill_price":fill_price, "exit_price":exit_price, "holding_return":holding_return}
    timeline = pd.concat(columns, axis=1)
    timeline.index.name = "decision_date"
    
    return timeline

def to_decision_dates(frame:pd.DataFrame) -> pd.DataFrame:
    """Re-index a frame dated by month-end publication close to the decision_date of release_schedule, the next day's open (28 Feb -> 1 Mar)."""
    if not frame.index.is_month_end.all():
        raise ValueError("frame must be indexed by month-end dates")
    decision_dates = pd.DatetimeIndex(frame.index + pd.offsets.Day(1), name="decision_date")
    return frame.set_axis(decision_dates)

def select_backtest_dates(forecast_dates:pd.DatetimeIndex, covariance_dates:pd.DatetimeIndex, forward_returns:pd.DataFrame, start:str|None=None) -> pd.DatetimeIndex:
    """
    Forecast dates that can be traded and scored: with a covariance, a finished holding month and, optionally, on or after start.
    All three inputs share one dating: publication dates with price_timeline, or decision dates (to_decision_dates) with trade_timeline.
    
    Inputs:
    - forecast_dates: dates with an expected return.
    - covariance_dates: dates with a covariance estimated on a full window.
    - forward_returns: forward_return of price_timeline or holding_return of trade_timeline. A forecast dated t is scored on the row at t, so dates after the last complete row have no realised return yet.
    - start: first date to keep, e.g. BACKTEST_START. None keeps every date.
    
    Outputs:
    - Backtest dates, a subset of forecast_dates.
    """
    last_realised = forward_returns.dropna().index[-1] #last close whose holding month has a realised return
    is_backtest = (forecast_dates <= last_realised) & forecast_dates.isin(covariance_dates)
    if start is not None:
        is_backtest &= forecast_dates >= start
    
    return forecast_dates[is_backtest]
