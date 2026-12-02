import os
import pandas as pd
import yfinance as yf

FRED_MD_URL = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2026-10-md.csv"
USREC_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC"
ETF_TICKERS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]

def download_fred_md(save_path:str=None) -> pd.DataFrame:
    """
    Download the monthly FRED-MD macroeconomic panel up to 2026-09 and save it unmodified. Dates are in MM/DD/YYYY format.
    
    Source: Federal Reserve Bank of St. Louis, FRED-MD (McCracken and Ng, 2016, J. Bus. Econ. Stat. 34(4)).
    https://www.stlouisfed.org/research/economists/mccracken/fred-databases
    The file keeps the "Transform:" row (t-codes) directly below the header.
    
    Inputs:
    - save_path: destination CSV path.
    
    Outputs:
    - Raw frame as read from the CSV, t-code row included.
    """
    raw = pd.read_csv(FRED_MD_URL)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        raw.to_csv(save_path, index=False)
    
    return raw

def download_usrec(save_path:str=None) -> pd.DataFrame:
    """
    Download the monthly NBER-based US recession indicator (USREC) and save it unmodified. Dates are in YYYY-MM-DD format.
    
    Source: Federal Reserve Bank of St. Louis, FRED series USREC.
    https://fred.stlouisfed.org/series/USREC
    A month is flagged 1 from the month after the NBER peak through the trough, and 0 otherwise.
    
    Inputs:
    - save_path: destination CSV path.
    
    Outputs:
    - Raw frame as read from the CSV, with observation_date and USREC columns.
    """
    raw = pd.read_csv(USREC_URL)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        raw.to_csv(save_path, index=False)
    
    return raw

def download_etf_prices(save_path:str=None, tickers:list=ETF_TICKERS, start:str="2000-01-01", end:str='2026-01-01') -> pd.DataFrame:
    """
    Download the full daily OHLCV history from Yahoo Finance for the sector ETFs and save it.
    Prices are adjusted for dividends (auto_adjust=True).
    
    Inputs:
    - save_path: destination CSV path.
    - tickers: ETF tickers to download.
    - start: first date to download (YYYY-MM-DD).
    - end: last date to download (YYYY-MM-DD).
    
    Outputs:
    - Daily frame with (field, ticker) MultiIndex columns: Open, High, Low, Close, Volume.
    """
    daily = yf.download(tickers, start=start, end=end, interval="1d", auto_adjust=True, progress=False)
    daily = daily.sort_index(axis=1)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        daily.to_csv(save_path)
    
    return daily

def split_train_test(daily:pd.DataFrame, test_start:str, train_path:str=None, test_path:str=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split one download into training and test prices and save each in the format of download_etf_prices.
    
    Inputs:
    - daily: daily frame from download_etf_prices, covering both periods.
    - test_start: first date of the test period (YYYY-MM-DD), e.g. '2025-01-01'. Earlier rows are training rows.
    - train_path: destination CSV path of the training prices.
    - test_path: destination CSV path of the test prices.
    
    Outputs:
    - train: rows dated before test_start.
    - test: rows dated on or after test_start.
    """
    is_test = daily.index >= test_start
    train = daily.loc[~is_test]
    test = daily.loc[is_test]
    for frame, save_path in ((train, train_path), (test, test_path)):
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            frame.to_csv(save_path)
    
    return train, test
