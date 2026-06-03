# 📈 AI Stock Market Analyst Pro

> A production-ready Streamlit web application for stock price prediction using Linear Regression and advanced ML models — built as a 4th Year B.Tech Placement Project.

---

## 🗂️ Project Overview

| Field | Details |
|---|---|
| **Project Name** | AI Stock Market Analyst Pro |
| **Tech Stack** | Python, Streamlit, scikit-learn, XGBoost, yfinance, Plotly |
| **Primary Algorithm** | Linear Regression (+ Ridge, Random Forest, XGBoost) |
| **Data Source** | Yahoo Finance via `yfinance` |
| **Deployment** | Streamlit (local / Streamlit Cloud) |
| **Academic Level** | 4th Year B.Tech (CSE / IT / Data Science) |
| **Use Case** | Stock Price Prediction, Technical Analysis, Sentiment Analysis, Risk Assessment |

---

## ⚙️ Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/stock-prediction.git
cd stock-prediction
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

---

## 🗃️ Project Structure

```
stock_prediction/
│
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── models/
│   ├── __init__.py                 # Models package initializer
│   ├── linear_regression_model.py  # Linear & Ridge Regression logic
│   └── advanced_model.py           # Random Forest & XGBoost logic
│
└── utils/
    ├── __init__.py                 # Utils package initializer
    ├── data_fetcher.py             # yfinance data fetching & feature engineering
    ├── preprocessor.py             # Feature selection & MinMaxScaler preprocessing
    ├── indicators.py               # Technical indicators (RSI, MACD, Bollinger Bands, etc.)
    ├── sentiment.py                # Keyword-based news sentiment analysis
    └── risk.py                     # Risk metrics (Sharpe, VaR, Beta, Drawdown)
```

---

## ✨ Features

| Feature | Description |
|---|---|
| 📊 **Live Stock Data** | Fetches real-time OHLCV data from Yahoo Finance |
| 🤖 **ML Predictions** | Linear Regression, Ridge Regression, Random Forest, XGBoost |
| 📉 **Technical Indicators** | RSI, MACD, Bollinger Bands, EMA, Moving Averages, Volatility |
| 📰 **Sentiment Analysis** | Finance-focused keyword-based sentiment scoring from news headlines |
| ⚠️ **Risk Metrics** | Sharpe Ratio, Max Drawdown, Beta, Value at Risk (95%), Volatility |
| 🔮 **Price Forecast** | Multi-day future price forecasting with confidence bands |
| 📡 **BUY/SELL/HOLD Signal** | Automated trading signal based on forecast % and RSI thresholds |
| 💼 **Portfolio Tips** | Contextual investment rationale based on signal |
| 🎨 **Dark UI** | Custom dark-themed Streamlit UI with glowing prediction cards |
| 🇮🇳 **India Support** | NSE stocks supported (e.g., RELIANCE.NS, TCS.NS, INFY.NS) with ₹ currency |

---

## 🧠 How Linear Regression Works Here

### Input Features

The model is trained on the following engineered features extracted from historical OHLCV data:

| Feature | Description |
|---|---|
| `Open` | Opening price of the day |
| `High` | Intraday high price |
| `Low` | Intraday low price |
| `Close` | Closing price |
| `Volume` | Number of shares traded |
| `Returns` | Daily percentage return: `(Close - Close_prev) / Close_prev` |
| `Log_Returns` | Natural log of price ratio: `ln(Close / Close_prev)` |
| `MA5` | 5-day Simple Moving Average of Close |
| `MA10` | 10-day Simple Moving Average of Close |
| `MA20` | 20-day Simple Moving Average of Close |
| `MA50` | 50-day Simple Moving Average of Close |
| `Std5` | 5-day rolling standard deviation of Close |
| `Std20` | 20-day rolling standard deviation of Close |
| `Momentum` | Close price 10 days ago (momentum signal) |
| `Volume_Ratio` | Today's volume / 10-day average volume |
| `High_Low_Pct` | `(High - Low) / Low * 100` — intraday range % |
| `Open_Close_Pct` | `(Close - Open) / Open * 100` — intraday direction % |

### Output (Target Variable)

```
Target = Next Day's Closing Price  →  df['Close'].shift(-1)
```

The model learns the mapping:  
`f(feature_vector_today) → close_price_tomorrow`

### Train / Test Split

- **Method**: Temporal (chronological) split — no shuffling, to preserve time-series order
- **Split Ratio**: 80% training, 20% testing
- **Scaling**: MinMaxScaler applied to features (fitted on train, transformed on test to prevent data leakage)

### Models Used

| Model | Type | Key Hyperparameters |
|---|---|---|
| **Linear Regression** | OLS | Default (no regularization) |
| **Ridge Regression** | L2 Regularized | `alpha=1.0` |
| **Random Forest** | Ensemble (Bagging) | `n_estimators=100`, `max_depth=8` |
| **XGBoost** | Ensemble (Boosting) | `n_estimators=100`, `max_depth=5`, `lr=0.1` |

### Evaluation Metrics Explained

| Metric | Formula | Interpretation |
|---|---|---|
| **MAE** | `mean(|y_pred - y_true|)` | Average absolute error in price units |
| **RMSE** | `sqrt(mean((y_pred - y_true)²))` | Penalises large errors more |
| **R² Score** | `1 - SS_res/SS_tot` | % variance explained (1.0 = perfect) |
| **MAPE** | `mean(|y_pred - y_true| / y_true) * 100` | Error as % of actual price |

---

## 📋 Supported Stocks

### US Stocks (displayed in $)

| Ticker | Company |
|---|---|
| `AAPL` | Apple Inc. |
| `TSLA` | Tesla Inc. |
| `MSFT` | Microsoft Corporation |
| `GOOGL` | Alphabet Inc. |
| `AMZN` | Amazon.com Inc. |
| `NVDA` | NVIDIA Corporation |
| `META` | Meta Platforms Inc. |

### Indian Stocks — NSE (displayed in ₹)

| Ticker | Company |
|---|---|
| `RELIANCE.NS` | Reliance Industries Ltd. |
| `TCS.NS` | Tata Consultancy Services |
| `INFY.NS` | Infosys Ltd. |

> **Tip:** Any valid Yahoo Finance ticker can be entered manually (e.g., `HDFCBANK.NS`, `WIPRO.NS`, `SBIN.NS`, `NFLX`, `JPM`)

---

## 🎓 Academic Context

This project was developed as a **4th Year B.Tech Final Year / Placement Project** demonstrating the following academic concepts:

- **Supervised Machine Learning**: Regression on time-series financial data
- **Feature Engineering**: Deriving meaningful signals from raw OHLCV data
- **Data Preprocessing**: Normalization, temporal train-test splits
- **Ensemble Learning**: Combining predictions from multiple models
- **Financial Domain Knowledge**: Technical indicators, risk metrics, sentiment analysis
- **Full-Stack Development**: End-to-end Python application with a modern UI
- **Data Visualization**: Interactive charts using Plotly

### Key Learning Outcomes

1. Real-world application of scikit-learn regression pipelines
2. Integration of external APIs (Yahoo Finance) for live data
3. Building scalable, modular Python codebases
4. Understanding of financial risk and return concepts
5. Deploying interactive data science web apps with Streamlit

---

## ⚠️ Disclaimer

> **This application is built strictly for educational and academic purposes.**  
> The stock price predictions generated by this application are based on mathematical models and historical data patterns. They do **NOT** constitute financial advice. Stock markets are inherently unpredictable and involve significant risk.  
> **Do NOT make real investment decisions based on the outputs of this application.**  
> Always consult a SEBI-registered financial advisor before investing.

---

## 🎤 Viva / Interview Q&A

**Q1. Why did you use Linear Regression for stock price prediction?**

> Linear Regression is a strong baseline model for regression tasks. It is interpretable — we can examine the coefficients to understand which features (like MA20 or RSI) most influence next-day price. In the context of a B.Tech project, it demonstrates core ML concepts: feature engineering, overfitting, and evaluation metrics. We also compared it against more complex models (Random Forest, XGBoost) to show the trade-off between interpretability and accuracy.

---

**Q2. Why did you use a temporal train-test split instead of random shuffle?**

> Stock price data is a time series — each data point depends on previous ones. A random shuffle would cause **data leakage**: the model would train on future data and predict the past, giving unrealistically high accuracy. A temporal split ensures the model is always trained on past data and tested on unseen future data, which reflects how it would work in the real world.

---

**Q3. What is the purpose of MinMaxScaler and how did you prevent data leakage?**

> MinMaxScaler normalises all features to the [0, 1] range, which ensures no single feature (like Volume, which can be in millions) dominates the model due to scale differences. To prevent data leakage, we `fit` the scaler **only on the training set** and then `transform` both the training and test sets using those fitted parameters. Fitting on the entire dataset would let test-set statistics influence scaling, inflating performance metrics.

---

**Q4. How is the BUY/SELL/HOLD signal generated?**

> The signal is computed from two factors: (1) the **forecast percentage change** — the predicted price change over the forecast horizon, and (2) the **RSI (Relative Strength Index)**. The logic is:
> - **BUY**: Forecast > +3% AND RSI < 70 (not overbought)
> - **SELL**: Forecast < -3% OR RSI > 75 (overbought territory)
> - **HOLD**: Everything else  
>
> This combines trend prediction with momentum analysis, a common approach in quantitative trading strategies.

---

**Q5. What are the limitations of your model?**

> 1. **Linear Regression assumes linearity** — real stock price movements are highly non-linear.
> 2. **No external factors**: macroeconomic news, earnings reports, global events (e.g., COVID, war) are not modelled.
> 3. **Stationarity**: Stock prices are non-stationary; returns are more stable but still noisy.
> 4. **Overfitting risk**: With many engineered features on limited data, models can overfit.
> 5. **Short memory**: The model uses daily features but doesn't capture long-range dependencies (unlike LSTMs).
> 6. **Sentiment is keyword-based**: A production system would use a fine-tuned FinBERT model.

---

## 📦 Dependencies

```
streamlit>=1.32.0
yfinance>=0.2.38
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
plotly>=5.18.0
xgboost>=2.0.0
```

---

## 👨‍💻 Author

**[Your Name]**  
B.Tech [CSE / IT / DS] — [Your College Name]  
Roll No: [Your Roll Number]  
Batch: [Year]  
GitHub: [your-github-link]

---

*Last Updated: 2025 | Data Source: Yahoo Finance | Built with ❤️ using Python & Streamlit*
