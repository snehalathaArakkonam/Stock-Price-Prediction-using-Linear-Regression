"""
Data fetching module for stock market analysis.
"""

from __future__ import annotations

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def fetch_stock_data(ticker, period="1y"):
    """
    Fetch stock OHLCV data and engineer features.

    Args:
        ticker (str): Stock ticker symbol
        period (str): Data period (1mo, 3mo, 6mo, 1y, 2y)

    Returns:
        tuple: (df_features, raw_df) with engineered features
    """
    try:
        # Download raw data
        raw_df = yf.download(ticker, period=period, progress=False)

        if raw_df.empty:
            raise ValueError(f"No data found for ticker {ticker}")

        df = raw_df.copy()

        # Feature engineering
        df["Returns"] = df["Close"].pct_change()
        df["Log_Returns"] = np.log(df["Close"] / df["Close"].shift(1))
        df["MA5"] = df["Close"].rolling(window=5).mean()
        df["MA10"] = df["Close"].rolling(window=10).mean()
        df["MA20"] = df["Close"].rolling(window=20).mean()
        df["MA50"] = df["Close"].rolling(window=50).mean()
        df["Std5"] = df["Close"].rolling(window=5).std()
        df["Std20"] = df["Close"].rolling(window=20).std()
        df["Momentum"] = df["Close"].diff(4)
        df["Volume_MA"] = df["Volume"].rolling(window=20).mean()
        df["Volume_Ratio"] = df["Volume"] / (df["Volume"].rolling(window=20).mean() + 1)
        df["High_Low_Pct"] = (df["High"] - df["Low"]) / df["Low"]
        df["Open_Close_Pct"] = (df["Close"] - df["Open"]) / df["Open"]
        df["Target"] = df["Close"].shift(-1)

        # Drop NaN rows
        df.dropna(inplace=True)

        return df, raw_df

    except Exception as e:
        raise Exception(f"Error fetching data for {ticker}: {str(e)}")


def get_company_info(ticker):
    """
    Get company information from yfinance.

    Args:
        ticker (str): Stock ticker symbol

    Returns:
        dict: Company information
    """
    try:
        tick = yf.Ticker(ticker)
        info = tick.info

        company_info = {
            "name": info.get("longName", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "exchange": info.get("exchange", "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "pe_ratio": info.get("trailingPE", "N/A"),
            "dividend_yield": info.get("dividendYield", "N/A"),
        }
        return company_info

    except Exception as e:
        return {
            "name": "N/A",
            "sector": "N/A",
            "industry": "N/A",
            "exchange": "N/A",
            "market_cap": "N/A",
            "pe_ratio": "N/A",
            "dividend_yield": "N/A",
        }


def get_live_price(ticker):
    """
    Get the latest stock price.

    Args:
        ticker (str): Stock ticker symbol

    Returns:
        float: Latest close price
    """
    try:
        hist = yf.download(ticker, period="2d", progress=False)
        if hist.empty:
            raise ValueError(f"Could not fetch price for {ticker}")
        return float(hist["Close"].iloc[-1])

    except Exception as e:
        raise Exception(f"Error fetching live price for {ticker}: {str(e)}")
