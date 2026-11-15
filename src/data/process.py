import pandas as pd

from src.data.fred_md_groups import INTEREST_EXCHANGE_RATE_VARIABLES

def load_fred_md(path:str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load the raw FRED-MD csv into a date-indexed float frame and a t-code series.
    
    Source: FRED-MD, Federal Reserve Bank of St. Louis (McCracken and Ng, 2016).
    https://www.stlouisfed.org/research/economists/mccracken/fred-databases
    
    Inputs:
    - path: raw csv written by src.data.input.download_fred_md.
    
    Outputs:
    - data: month-start indexed frame, one float64 column per series.
    - tcodes: FRED-MD transformation code (1 to 7) per series.
    """
    raw = pd.read_csv(path)
    
    # Extract and drop the t-code row
    tcode_row = raw[raw["sasdate"].str.strip().str.lower() == "transform:"]
    tcodes = tcode_row.drop(columns="sasdate").iloc[0].astype("int64")
    tcodes.name = "tcode"
    body = raw.drop(index=tcode_row.index)
    
    # Convert the date column to datetime and set it as the index
    dates = pd.to_datetime(body["sasdate"], format="%m/%d/%Y")
    data = body.drop(columns="sasdate").astype("float64")
    data.index = pd.DatetimeIndex(dates, name="date")
    
    return data, tcodes

def clean_fred_md(raw_path:str, remove_group_six:bool=True,data_path:str=None, tcode_path:str=None) -> pd.DataFrame:
    """
    Clean the raw FRED-MD panel and save both the data and t-codes as pkl. Missing values are left in.
    
    Inputs:
    - raw_path: raw csv from src.data.input.download_fred_md.
    - remove_group_six: whether to drop the interest rate and exchange rate variables (Group 6) to replicate the TAA paper.
    - data_path: destination pkl for the cleaned panel.
    - tcode_path: destination pkl for the t-code series.
    
    Outputs:
    - Cleaned month-start indexed frame (no transformations applied).
    """
    data, tcodes = load_fred_md(raw_path)
    data = data.dropna(how="all", axis=1) # Drop columns that are all NaN
    data = data[~data.index.duplicated(keep="last")].sort_index() # Drop duplicate dates and use the latest data
    data = data.ffill() # Forward-fill missing values (naive method)
    
    if remove_group_six:
        data = data.drop(columns=INTEREST_EXCHANGE_RATE_VARIABLES)
    tcodes = tcodes.loc[data.columns]
    
    if data_path:
        data.to_pickle(data_path)
    if tcode_path:
        tcodes.to_pickle(tcode_path)
    
    return data

def load_usrec(path:str) -> pd.Series:
    """
    Load the raw USREC csv into a month-start indexed recession indicator, matching the FRED-MD date convention.
    
    Inputs:
    - path: raw csv written by src.data.input.download_usrec.
    
    Outputs:
    - bool series named USREC, True in recession months and False otherwise.
    """
    raw = pd.read_csv(path)
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw["observation_date"], format="%Y-%m-%d"), name="date")
    return raw["USREC"].astype("bool")

def load_fama_french(path:str) -> pd.DataFrame:
    """
    Load the monthly Fama-French five-factor csv into a month-end indexed frame of decimal returns.
    Each row covers a calendar month, so YYYYMM 202608 is labelled 2026-08-31. The label is the end of the observation period, not the release date.
    
    Source: Kenneth R. French Data Library, Fama/French 5 Factors (2x3).
    https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
    
    Inputs:
    - path: processed csv with a YYYYMM date column and factor returns in percent.
    
    Outputs:
    - Month-end indexed frame of float64 decimal returns (market_risk_premium, smb, hml, rmw, cma, rf).
    """
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype={"date": "string"}) #file starts with a BOM
    dates = pd.to_datetime(raw["date"], format="%Y%m") + pd.offsets.MonthEnd(0) # 2026-08-01 -> 2026-08-31
    factors = raw.drop(columns="date").astype("float64") / 100.0
    factors.index = pd.DatetimeIndex(dates, name="date")
    
    return factors.sort_index()