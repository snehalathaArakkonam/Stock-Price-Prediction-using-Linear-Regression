# AI Stock Market Analyst Pro 📈

A production-ready **Streamlit web application** for stock price prediction using **Linear Regression** and advanced ML models. Built for B.Tech 4th year placement projects.

## 📊 Project Overview

| Feature              | Details                                          |
| -------------------- | ------------------------------------------------ |
| **Framework**        | Streamlit (Web UI)                               |
| **ML Models**        | Linear Regression, Ridge, Random Forest, XGBoost |
| **Data Source**      | Yahoo Finance API (yfinance)                     |
| **Indicators**       | MA, EMA, MACD, RSI, Bollinger Bands, Volatility  |
| **Analysis**         | Technical + Sentiment + Risk Metrics             |
| **Forecast**         | Up to 30 days ahead                              |
| **Signals**          | Automated BUY/SELL/HOLD recommendations          |
| **Supported Stocks** | 10+ major US/Indian stocks + custom tickers      |

---

## 🚀 Quick Start

### Installation

```bash
# Clone or navigate to project directory
cd stock_prediction

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📁 Project Structure

```
stock_prediction/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── models/
│   ├── __init__.py
│   ├── linear_regression_model.py  # LR + Ridge models
│   └── advanced_model.py           # RF + XGBoost ensemble
│
└── utils/
    ├── __init__.py
    ├── data_fetcher.py            # Yahoo Finance data pulling
    ├── preprocessor.py            # Feature engineering & scaling
    ├── indicators.py              # Technical indicators (MA, RSI, MACD, BB)
    ├── sentiment.py               # News sentiment analysis
    └── risk.py                    # Risk metrics calculation
```

---

## ✨ Key Features

### 1. **Real-Time Data Fetching**

- Pulls OHLCV data from Yahoo Finance
- Automatic feature engineering (MA, Returns, Volatility, etc.)
- Company info (sector, market cap, PE ratio)

### 2. **Machine Learning Models**

- **Linear Regression**: Fast, interpretable baseline
- **Ridge Regression**: L2 regularization for stability
- **Random Forest**: Ensemble tree-based model
- **XGBoost**: Gradient boosting for high accuracy
- **Ensemble Averaging**: Combined predictions for robustness

### 3. **Technical Analysis**

- **Moving Averages**: MA5, MA10, MA20, MA50
- **MACD**: Momentum indicator with signal line
- **RSI(14)**: Overbought/oversold detection
- **Bollinger Bands**: Volatility bands with %B
- **Volume Analysis**: Volume ratio & MA

### 4. **Sentiment Analysis**

- Parses financial news headlines
- Keyword-based sentiment scoring
- Real-time news feed display

### 5. **Risk Assessment**

- **Volatility**: Annualized daily returns std
- **Sharpe Ratio**: Return per unit risk
- **Max Drawdown**: Peak-to-trough decline
- **Value at Risk (VaR)**: 95% confidence loss estimate
- **Beta**: Market correlation estimate
- **Risk Score**: Composite 0-100 metric

### 6. **Price Forecasting**

- Multi-step ahead predictions (5-30 days)
- Iterative feature updates
- Confidence bands & trend visualization

### 7. **Signal Generation**

- **BUY**: Forecast > +3% AND RSI < 70
- **SELL**: Forecast < -3% OR RSI > 75
- **HOLD**: Everything else

---

## 🎯 How Linear Regression Works Here

### Input Features (17 total)

```python
Features = [
    'Open', 'High', 'Low', 'Close', 'Volume',           # OHLCV
    'Returns', 'Log_Returns',                            # Price changes
    'MA5', 'MA10', 'MA20', 'MA50',                       # Moving averages
    'Std5', 'Std20',                                     # Volatility
    'Momentum',                                          # Price momentum
    'Volume_Ratio', 'High_Low_Pct', 'Open_Close_Pct'   # Derived
]
```

### Output

- **Target**: Next day's closing price (shifted forward 1 day)

### Model Specification

```
LR: y = w₀ + w₁*x₁ + w₂*x₂ + ... + w₁₇*x₁₇

Ridge: min(||y - Xw||² + α||w||²)  where α=1.0
```

### Train/Test Split

- **Temporal Split**: 80% training, 20% testing (no shuffle)
- **Scaling**: MinMaxScaler [0, 1] on features
- **Evaluation**: MAE, RMSE, R², MAPE

### Metrics Explained

| Metric   | Formula                     | Interpretation                            |
| -------- | --------------------------- | ----------------------------------------- |
| **MAE**  | Σ\|y - ŷ\| / n              | Avg absolute error in price units         |
| **RMSE** | √(Σ(y - ŷ)² / n)            | Penalizes larger errors more              |
| **R²**   | 1 - (SS_res / SS_tot)       | % variance explained (0-1, higher=better) |
| **MAPE** | Σ\|(y - ŷ) / y\| / n \* 100 | Percentage error (unaffected by scale)    |

---

## 📱 Supported Stocks

### Pre-configured

- **US Stocks**: AAPL, TSLA, MSFT, GOOGL, AMZN, NVDA, META
- **Indian Stocks**: RELIANCE.NS, TCS.NS, INFY.NS

### Custom

Any valid Yahoo Finance ticker:

- Stocks: `SBIN.NS`, `HDFCBANK.BO`, `JPM`
- Crypto: `BTC-USD`, `ETH-USD`
- Indices: `^NSEI`, `^GSPC`

---

## 🎓 Academic Context (B.Tech Final Year Project)

### Learning Outcomes

1. **Data Science**: Feature engineering, preprocessing, scaling
2. **ML Models**: Supervised learning, regression, ensemble methods
3. **Web Development**: Streamlit framework, UI/UX design
4. **Financial Analysis**: Technical indicators, risk metrics
5. **Software Engineering**: Modular code, error handling, testing

### Why This Project?

- **Practical Application**: Real-world financial data
- **Skill Showcase**: Full ML pipeline (fetch → preprocess → train → deploy)
- **Scalability**: Extensible to deep learning (LSTM, Transformer)
- **Industry Relevance**: FinTech is high-demand sector

### Interview Talking Points

- Explain feature engineering strategy
- Justify train/test temporal split vs random
- Compare LinearRegression vs Ridge vs RF vs XGBoost
- Discuss overfitting prevention & validation metrics
- Deployment challenges & production readiness

---

## ⚠️ Disclaimer

**This application is for EDUCATIONAL PURPOSES ONLY.**

- ❌ **NOT Investment Advice**: Do not use for real money decisions
- ❌ **No Guarantees**: Past performance ≠ future results
- ❌ **Market Risk**: Stock prices are unpredictable; ML predictions can fail
- ✅ **Always**: Consult a certified financial advisor before investing

**Risk Disclosure**: Trading stocks involves substantial risk of loss. Even with advanced ML models, market movements are driven by complex factors beyond any model's scope.

---

## 🔧 Technical Stack

```
Frontend:          Streamlit 1.32+
Backend:           Python 3.8+
Data Processing:   Pandas, NumPy
ML/Modeling:       scikit-learn, XGBoost
Visualization:     Plotly, Plotly Express
Data Source:       yfinance (Yahoo Finance)
Deployment:        Streamlit Cloud, AWS, GCP, Azure
```

---

## 📊 Sample Output

### Dashboard Sections

1. **Market Overview**: Live price, 52-week high/low, trading volume
2. **Analysis Chart**: Candlestick + MA + Forecast + Volume + RSI
3. **Trading Signal**: BUY/SELL/HOLD with target price
4. **Model Accuracy**: R² scores with progress bars
5. **Technical Indicators**: 6-card display of key metrics
6. **10-Day Forecast**: Tabular predictions
7. **Sentiment Analysis**: News headlines + overall score
8. **Risk Metrics**: Volatility, Sharpe, Drawdown, Beta, VaR
9. **Portfolio Tips**: Investment rationale + allocation donut
10. **Footer**: Disclaimers, data source, last update time

---

## 🔍 Viva / Interview Q&A

### Q1: Why do you use temporal split instead of random train/test split?

**Answer:**
Stock prices have temporal dependency. Using random split causes **data leakage** — future prices leak into training, inflating accuracy artificially. Temporal split respects chronological order (train on past, test on future), matching real-world deployment where we can only use historical data.

```python
# ❌ Wrong: Random split
train_indices = np.random.choice(len(df), size=int(0.8*len(df)), replace=False)

# ✅ Correct: Temporal split
split_idx = int(len(df) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
```

---

### Q2: How do you prevent overfitting in a regression model?

**Answer:**

- **Feature Scaling**: MinMaxScaler ensures features are on same scale
- **Ridge Regularization**: Penalizes large coefficients (L2 penalty)
- **Feature Engineering**: Only engineered relevant features (MA, momentum)
- **Temporal Validation**: Test on out-of-sample future data
- **Ensemble Methods**: Averaging multiple models reduces variance
- **Early Stopping**: Stop training before validation error increases

```python
# Ridge adds alpha penalty
ridge = Ridge(alpha=1.0)  # Smaller alpha = less regularization
ridge.fit(X_train, y_train)
```

---

### Q3: Why do you use Multiple Models (Linear + Random Forest + XGBoost)?

**Answer:**
Each model has trade-offs:

| Model                 | Pros                                             | Cons                         |
| --------------------- | ------------------------------------------------ | ---------------------------- |
| **Linear Regression** | Interpretable, fast, no tuning                   | Assumes linearity            |
| **Ridge**             | Handles multicollinearity                        | Still linear assumption      |
| **Random Forest**     | Non-linear, robust, no scaling needed            | Prone to overfitting, slower |
| **XGBoost**           | State-of-the-art accuracy, handles non-linearity | Requires tuning, complex     |

**Ensemble**: Average predictions → reduces bias & variance

```python
predictions = (lr_pred + ridge_pred + rf_pred + xgb_pred) / 4
```

---

### Q4: What do RSI, MACD, and Bollinger Bands tell you?

**Answer:**

| Indicator | Range | Signal                                                   |
| --------- | ----- | -------------------------------------------------------- |
| **RSI**   | 0-100 | <30=Oversold, >70=Overbought                             |
| **MACD**  | N/A   | Positive=Bullish, Negative=Bearish                       |
| **BB %**  | 0-1   | <0.2=Lower band (oversold), >0.8=Upper band (overbought) |

In this app:

- **BUY Signal**: Forecast +3% AND RSI < 70 (room to rise, not overbought)
- **SELL Signal**: Forecast -3% OR RSI > 75 (downtrend or overbought)

---

### Q5: How would you deploy this to production?

**Answer:**

1. **Containerization**: Docker image with all dependencies
2. **Web Server**: Streamlit Cloud / Heroku / AWS EC2
3. **Database**: PostgreSQL to cache historical data
4. **Caching**: Redis for fast indicator recalculation
5. **API**: FastAPI wrapper for programmatic access
6. **Monitoring**: Prometheus/Grafana for model accuracy drift
7. **Testing**: Unit tests for feature engineering, integration tests for API
8. **CI/CD**: GitHub Actions for auto-deploy on code push

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app.py"]
```

---

## 🐛 Troubleshooting

### Issue: "No data found for ticker"

- **Cause**: Ticker doesn't exist or Yahoo Finance API down
- **Fix**: Verify ticker on Yahoo Finance website, try again

### Issue: "ModuleNotFoundError: No module named 'xgboost'"

- **Cause**: XGBoost not installed
- **Fix**: Falls back to GradientBoosting automatically

### Issue: Forecast shows flat/NaN values

- **Cause**: Insufficient training data (< 50 rows)
- **Fix**: Use longer period (1y instead of 1mo)

### Issue: App runs slow

- **Cause**: Large data + slow model training
- **Fix**: Reduce data period or decrease forecast days

---

## 📚 References

- Scikit-Learn Docs: https://scikit-learn.org/
- Streamlit Docs: https://docs.streamlit.io/
- Yahoo Finance API: https://finance.yahoo.com/
- Technical Analysis: https://school.stockcharts.com/

---

## 📝 License

Open source for educational purposes.

---

## 👤 Author

Built as a B.Tech 4th Year Final Project - AI Stock Market Analyzer

**Project Goal**: Demonstrate end-to-end ML pipeline + web deployment

---

## ✅ Checklist for B.Tech Viva

- [x] Code is modular & well-organized
- [x] All functions have docstrings
- [x] Error handling implemented
- [x] Feature engineering justified
- [x] Temporal train/test split (correct for time-series)
- [x] Multiple models compared
- [x] Metrics calculated (MAE, RMSE, R², MAPE)
- [x] Web UI is production-ready (Streamlit)
- [x] Real data from Yahoo Finance
- [x] Technical indicators implemented correctly
- [x] Risk metrics calculated
- [x] Disclaimers included
- [x] README with explanation

---

**Last Updated**: June 3, 2026  
**Status**: ✅ Production Ready
