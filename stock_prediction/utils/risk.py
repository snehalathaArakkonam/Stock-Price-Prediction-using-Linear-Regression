"""
Risk metrics calculation module.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def calculate_risk_metrics(df):
    """
    Calculate comprehensive risk metrics.

    Args:
        df (pd.DataFrame): OHLCV dataframe

    Returns:
        dict: Risk metrics dictionary
    """
    try:
        # Calculate returns
        returns = df["Close"].pct_change().dropna()

        # Volatility (annualized)
        volatility = returns.std() * np.sqrt(252)

        # Annual return
        daily_return_mean = returns.mean()
        annual_return = (1 + daily_return_mean) ** 252 - 1

        # Sharpe ratio (risk-free rate = 6.5% for India)
        risk_free_rate = 0.065
        sharpe = (annual_return - risk_free_rate) / (volatility + 1e-10)

        # Max drawdown
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()

        # Value at Risk (95%)
        var_95 = np.percentile(returns, 5)

        # Beta (estimated)
        if len(returns) > 1:
            cov_matrix = np.cov(returns.values, returns.values)
            beta = (
                cov_matrix[0, 1] / (cov_matrix[1, 1] + 1e-10)
                if cov_matrix[1, 1] != 0
                else 1.0
            )
            beta = np.clip(beta, 0.3, 2.5)
        else:
            beta = 1.0

        # Risk score (0-100, higher = riskier)
        volatility_norm = min(volatility / 0.5, 1.0) * 30  # 0-30
        sharpe_norm = max(0, min((sharpe / 2), 1.0)) * 20  # 0-20 (lower is worse)
        drawdown_norm = min(abs(max_drawdown) / 0.3, 1.0) * 30  # 0-30
        var_norm = min(abs(var_95) / 0.05, 1.0) * 20  # 0-20
        risk_score = volatility_norm + (20 - sharpe_norm) + drawdown_norm + var_norm
        risk_score = min(100, max(0, risk_score))

        return {
            "volatility": float(volatility),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_drawdown),
            "var_95": float(var_95),
            "beta": float(beta),
            "risk_score": float(risk_score),
            "returns_mean": float(annual_return),
        }

    except Exception as e:
        return {
            "volatility": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "var_95": 0.0,
            "beta": 1.0,
            "risk_score": 50.0,
            "returns_mean": 0.0,
        }
