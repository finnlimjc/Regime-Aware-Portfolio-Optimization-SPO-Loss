import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def performance_summary(returns:pd.DataFrame, periods_per_year:int=12) -> pd.DataFrame:
    """
    Annualised performance statistics of each strategy.
    
    Inputs:
    - returns: periodic simple returns indexed by date, one column per strategy.
    - periods_per_year: number of return periods in a year (12 for monthly).
    
    Outputs:
    - One row per strategy with annualised return (geometric), annualised volatility, Sharpe ratio (zero risk-free rate) and maximum drawdown.
    """
    n_periods = len(returns)
    growth = (1.0 + returns).cumprod()
    annual_return = growth.iloc[-1] ** (periods_per_year / n_periods) - 1.0
    annual_volatility = returns.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(periods_per_year)
    drawdown = growth / growth.cummax() - 1.0
    
    summary = pd.DataFrame({
        "Annual return": annual_return,
        "Annual volatility": annual_volatility,
        "Sharpe": sharpe,
        "Max drawdown": drawdown.min()
    }, dtype="float64")
    return summary

def plot_cumulative_returns(returns:pd.DataFrame) -> plt.Figure:
    """Growth of $1 invested in each strategy."""
    growth = (1.0 + returns).cumprod()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    for strategy in growth.columns:
        ax.plot(growth.index, growth[strategy].to_numpy(), label=strategy)
    ax.set_title("Growth of $1")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio value")
    ax.legend(loc="upper left")
    plt.tight_layout()
    
    return fig

def plot_weights(weights:pd.DataFrame) -> plt.Figure:
    """Stacked area chart of portfolio weights over time."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(weights.index, weights.to_numpy().T, labels=weights.columns, step="post")
    ax.set_title("Portfolio Weights")
    ax.set_xlabel("Date")
    ax.set_ylabel("Weight")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(weights.columns))
    plt.tight_layout()
    
    return fig
