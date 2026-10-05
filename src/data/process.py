import pandas as pd

# Remove Group 6 Variables (interest rates and exchange rates) to replicate the TAA paper
# Source: https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/fred-md_appendix0324.zip?sc_lang=en&hash=C8B84CF979313F21D9034FE68134E8EF
INTEREST_EXCHANGE_RATE_VARIABLES = [
    'FEDFUNDS', 'CP3Mx', 'TB3MS', 'TB6MS', 'GS1',
    'GS5', 'GS10', 'AAA', 'BAA', 'COMPAPFFx',
    'TB3SMFFM', 'TB6SMFFM', 'T1YFFM', 'T5YFFM', 'T10YFFM',
    'AAAFFM', 'BAAFFM', 'TWEXAFEGSMTHx', 'EXSZUSx', 'EXJPUSx',
    'EXUSUKx', 'EXCAUSx'
]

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