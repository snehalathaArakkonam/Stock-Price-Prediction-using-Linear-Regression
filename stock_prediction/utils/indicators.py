"""
Technical indicators module.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def calculate_technical_indicators(df):
    """
    Calculate technical indicators and add to dataframe.

    Args:
        df (pd.DataFrame): OHLCV dataframe

    Returns:
        pd.DataFrame: Dataframe with technical indicators
    """
    try:
        df = df.copy()

        # Moving averages
        df["MA20"] = df["Close"].rolling(window=20).mean()
        df["MA50"] = df["Close"].rolling(window=50).mean()

        # EMA and MACD
        df["EMA12"] = df["Close"].ewm(span=12, adjust=False).mean()
        df["EMA26"] = df["Close"].ewm(span=26, adjust=False).mean()
        df["MACD"] = df["EMA12"] - df["EMA26"]
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        # RSI (14-period)
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        df["RSI"] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        df["BB_Middle"] = df["Close"].rolling(window=20).mean()
        bb_std = df["Close"].rolling(window=20).std()
        df["BB_Upper"] = df["BB_Middle"] + (bb_std * 2)
        df["BB_Lower"] = df["BB_Middle"] - (bb_std * 2)
        df["BB_pct"] = (df["Close"] - df["BB_Lower"]) / (
            df["BB_Upper"] - df["BB_Lower"] + 1e-10
        )

        # Returns and Volatility
        df["Returns"] = df["Close"].pct_change()
        df["Volatility"] = df["Returns"].rolling(window=20).std()

        # Volume indicators
        df["Volume_MA10"] = df["Volume"].rolling(window=10).mean()
        df["Volume_Ratio"] = df["Volume"] / (df["Volume"].rolling(window=20).mean() + 1)

        return df

    except Exception as e:
        raise Exception(f"Error calculating technical indicators: {str(e)}")
