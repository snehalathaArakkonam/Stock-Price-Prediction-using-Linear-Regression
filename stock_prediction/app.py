"""
AI Stock Market Analyst Pro - Streamlit Application
"""

from typing import Any
import streamlit as st  # type: ignore
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")

from utils.data_fetcher import fetch_stock_data, get_company_info, get_live_price
from utils.preprocessor import preprocess_data
from utils.indicators import calculate_technical_indicators
from utils.sentiment import get_news_sentiment
from utils.risk import calculate_risk_metrics
from models.linear_regression_model import LinearRegressionModel
from models.advanced_model import AdvancedModel

# Page config
st.set_page_config(
    page_title="AI Stock Analyst Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Sora', sans-serif;
    }
    
    body {
        background-color: #0a0e1a;
        color: #e0e6ed;
    }
    
    .main {
        background-color: #0a0e1a;
    }
    
    .stApp {
        background-color: #0a0e1a;
    }
    
    /* Metric Card */
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #16192a 100%);
        border-radius: 12px;
        padding: 24px;
        border: 1px solid #2a3f5f;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5);
    }
    
    .metric-label {
        color: #8b93a1;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }
    
    .metric-value {
        color: #ffffff;
        font-size: 28px;
        font-weight: 700;
        font-family: 'Space Mono', monospace;
    }
    
    .delta-up {
        color: #00d084;
    }
    
    .delta-down {
        color: #ff4366;
    }
    
    /* Prediction Card */
    .prediction-card {
        background: linear-gradient(135deg, #1a2a3a 0%, #0f1820 100%);
        border: 2px solid #00d084;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 0 30px rgba(0, 208, 132, 0.2);
    }
    
    /* Signal Badges */
    .signal-BUY {
        background-color: rgba(0, 208, 132, 0.15);
        border: 1px solid #00d084;
        color: #00d084;
        padding: 12px 24px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 18px;
        display: inline-block;
    }
    
    .signal-SELL {
        background-color: rgba(255, 67, 102, 0.15);
        border: 1px solid #ff4366;
        color: #ff4366;
        padding: 12px 24px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 18px;
        display: inline-block;
    }
    
    .signal-HOLD {
        background-color: rgba(255, 193, 7, 0.15);
        border: 1px solid #ffc107;
        color: #ffc107;
        padding: 12px 24px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 18px;
        display: inline-block;
    }
    
    /* Section Header */
    .section-header {
        color: #ffffff;
        font-size: 24px;
        font-weight: 700;
        margin-top: 32px;
        margin-bottom: 16px;
        padding-bottom: 12px;
        border-bottom: 2px solid #2a3f5f;
    }
    
    /* News Card */
    .news-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #16192a 100%);
        border-left: 4px solid #00d084;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        border: 1px solid #2a3f5f;
    }
    
    .news-card.negative {
        border-left-color: #ff4366;
    }
    
    .news-card.neutral {
        border-left-color: #ffc107;
    }
    
    .news-title {
        color: #e0e6ed;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 8px;
    }
    
    .news-source {
        color: #8b93a1;
        font-size: 12px;
    }
    
    /* Risk Bar Container */
    .risk-bar-container {
        background: #1a1f2e;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #2a3f5f;
        height: 24px;
        margin: 12px 0;
    }
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)

# Initialize session state
if "analysis_run" not in st.session_state:  # type: ignore
    st.session_state.analysis_run = False  # type: ignore
if "ticker" not in st.session_state:  # type: ignore
    st.session_state.ticker = "AAPL"  # type: ignore

# Sidebar configuration
st.sidebar.title("📊 Stock Analysis Configuration")  # type: ignore

stock_options = {
    "Apple": "AAPL",
    "Tesla": "TSLA",
    "Microsoft": "MSFT",
    "Google": "GOOGL",
    "Amazon": "AMZN",
    "NVIDIA": "NVDA",
    "Meta": "META",
    "Reliance": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
}

selected_stock = st.sidebar.selectbox(  # type: ignore
    "Popular Stocks", options=list(stock_options.keys()), index=0
)
selected_ticker = stock_options[selected_stock]

custom_ticker = st.sidebar.text_input(  # type: ignore
    "Or Enter Custom Ticker", value="", placeholder="e.g., SBIN.NS, BTC-USD"
)

ticker = custom_ticker if custom_ticker else selected_ticker
st.session_state.ticker = ticker  # type: ignore

period = st.sidebar.selectbox(  # type: ignore
    "Data Period", options=["1mo", "3mo", "6mo", "1y", "2y"], index=3
)

forecast_days = st.sidebar.slider("Forecast Days", min_value=5, max_value=30, value=15)  # type: ignore

selected_models = st.sidebar.multiselect(  # type: ignore
    "Select Models",
    options=["Linear Regression", "Ridge Regression", "Random Forest", "XGBoost"],
    default=["Linear Regression", "Random Forest"],
)

if not selected_models:
    selected_models = ["Linear Regression", "Random Forest"]

linear_enabled = any(
    model in selected_models for model in ["Linear Regression", "Ridge Regression"]
)
advanced_enabled_models = [
    model for model in ["Random Forest", "XGBoost"] if model in selected_models
]

show_sentiment = st.sidebar.toggle("News Sentiment 📰", value=True)  # type: ignore
show_risk = st.sidebar.toggle("Risk Analysis 📊", value=True)  # type: ignore
show_portfolio = st.sidebar.toggle("Portfolio Tips 💼", value=True)  # type: ignore

if st.sidebar.button("🚀 Analyze Stock", use_container_width=True):  # type: ignore
    st.session_state.analysis_run = True  # type: ignore

# Determine currency
is_indian = str(ticker).endswith(".NS") or str(ticker).endswith(".BO")
currency = "₹" if is_indian else "$"


def create_metric_card(label, value, delta=None, delta_type=None):
    """Create a styled metric card."""
    if delta is not None:
        delta_class = "delta-up" if delta_type == "up" else "delta-down"
        delta_text = f'<span class="{delta_class}">{"▲" if delta_type == "up" else "▼"} {abs(delta):.2f}%</span>'
    else:
        delta_text = ""

    html = f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div style="margin-top: 8px; font-size: 12px;">{delta_text}</div>
    </div>
    """
    return html


def generate_signal(forecast_next, current_rsi):
    """Generate BUY/SELL/HOLD signal."""
    pct_change = forecast_next * 100

    if pct_change > 3 and current_rsi < 70:
        return "BUY", "#00d084"
    elif pct_change < -3 or current_rsi > 75:
        return "SELL", "#ff4366"
    else:
        return "HOLD", "#ffc107"


def plot_analysis_chart(df_with_indicators, forecast_df, ticker):
    """Create comprehensive analysis chart."""

    # Create subplot figure
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.5, 0.25, 0.25],
        specs=[
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
        ],
    )

    # Row 1: Price, MA, and Forecast
    fig.add_trace(
        go.Candlestick(
            x=df_with_indicators.index,
            open=df_with_indicators["Open"],
            high=df_with_indicators["High"],
            low=df_with_indicators["Low"],
            close=df_with_indicators["Close"],
            name="OHLC",
            increasing_line_color="#00d084",
            decreasing_line_color="#ff4366",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df_with_indicators.index,
            y=df_with_indicators["MA20"],
            name="MA20",
            line=dict(color="#ffc107", width=2),
            opacity=0.7,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df_with_indicators.index,
            y=df_with_indicators["MA50"],
            name="MA50",
            line=dict(color="#00d084", width=2, dash="dash"),
            opacity=0.7,
        ),
        row=1,
        col=1,
    )

    # Forecast
    forecast_dates = pd.date_range(
        start=df_with_indicators.index[-1], periods=len(forecast_df) + 1
    )[1:]

    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=forecast_df["Ensemble"].values,
            name="Forecast",
            line=dict(color="#ff69b4", width=3, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(255, 105, 180, 0.1)",
            opacity=0.8,
        ),
        row=1,
        col=1,
    )

    # Row 2: Volume
    fig.add_trace(
        go.Bar(
            x=df_with_indicators.index,
            y=df_with_indicators["Volume"],
            name="Volume",
            marker_color="rgba(0, 208, 132, 0.3)",
            showlegend=True,
        ),
        row=2,
        col=1,
    )

    # Row 3: RSI
    fig.add_trace(
        go.Scatter(
            x=df_with_indicators.index,
            y=df_with_indicators["RSI"],
            name="RSI(14)",
            line=dict(color="#00d084", width=2),
            fill="tozeroy",
            fillcolor="rgba(0, 208, 132, 0.1)",
        ),
        row=3,
        col=1,
    )

    # RSI reference lines
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

    # Layout
    fig.update_layout(
        title_text=f"{ticker} - Price Analysis & Forecast",
        title_font_size=24,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        hovermode="x unified",
        height=800,
        font=dict(family="Space Mono, monospace", size=12),
        plot_bgcolor="#0a0e1a",
        paper_bgcolor="#0a0e1a",
        font_color="#e0e6ed",
    )

    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="#2a3f5f")
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#2a3f5f")

    return fig


# Main logic
if st.session_state.analysis_run:  # type: ignore
    try:
        with st.spinner(f"📊 Fetching data for {ticker}..."):
            # Fetch data
            df_features, raw_df = fetch_stock_data(ticker, period)
            company_info = get_company_info(ticker)
            live_price = get_live_price(ticker)

            # Calculate indicators
            df_with_indicators = calculate_technical_indicators(raw_df.copy())

    except Exception as e:
        st.error(f"❌ Error fetching data: {str(e)}")
        st.stop()

    # Display company header
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(f"## {company_info['name']}")
        st.markdown(
            f"**{company_info['sector']}** • {company_info['industry']} • {company_info['exchange']}"
        )

    # Metrics
    st.markdown(
        '<div class="section-header">Market Overview</div>', unsafe_allow_html=True
    )

    day_change = (
        (live_price - df_features["Close"].iloc[-2])
        / df_features["Close"].iloc[-2]
        * 100
    )
    high_52w = df_features["High"].max()
    low_52w = df_features["Low"].min()
    avg_volume = df_features["Volume"].mean()

    metric_cols = st.columns(5)
    with metric_cols[0]:
        st.markdown(
            create_metric_card(
                "LIVE PRICE",
                f"{currency}{live_price:.2f}",
                abs(day_change),
                "up" if day_change > 0 else "down",
            ),
            unsafe_allow_html=True,
        )
    with metric_cols[1]:
        st.markdown(
            create_metric_card("DAY CHANGE", f"{day_change:+.2f}%", None, None),
            unsafe_allow_html=True,
        )
    with metric_cols[2]:
        st.markdown(
            create_metric_card("52W HIGH", f"{currency}{high_52w:.2f}", None, None),
            unsafe_allow_html=True,
        )
    with metric_cols[3]:
        st.markdown(
            create_metric_card("52W LOW", f"{currency}{low_52w:.2f}", None, None),
            unsafe_allow_html=True,
        )
    with metric_cols[4]:
        st.markdown(
            create_metric_card("AVG VOLUME", f"{avg_volume/1e6:.2f}M", None, None),
            unsafe_allow_html=True,
        )

    # Preprocess data
    try:
        X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess_data(
            df_features
        )
    except Exception as e:
        st.error(f"❌ Error preprocessing: {str(e)}")
        st.stop()

    # Train models
    lr_results = None
    adv_results = None
    try:
        with st.spinner("🤖 Training models..."):
            if linear_enabled:
                lr_model = LinearRegressionModel()
                lr_results = lr_model.train_and_predict(
                    X_train, X_test, y_train, y_test, scaler
                )
            if advanced_enabled_models:
                adv_model = AdvancedModel(models=advanced_enabled_models)
                adv_results = adv_model.train_and_predict(
                    X_train, X_test, y_train, y_test, scaler
                )
    except Exception as e:
        st.error(f"❌ Error training models: {str(e)}")
        st.stop()

    # Generate forecast
    try:
        last_features_scaled = X_test[-1].reshape(1, -1)
        forecast_sources = []
        if linear_enabled and lr_results is not None:
            lr_forecast = lr_model.forecast(
                last_features_scaled[0], forecast_days, scaler
            )
            forecast_sources.append(lr_forecast)
        if advanced_enabled_models and adv_results is not None:
            adv_forecast = adv_model.forecast(
                last_features_scaled[0], forecast_days, scaler
            )
            forecast_sources.append(adv_forecast)

        if not forecast_sources:
            raise ValueError("No models selected for forecasting")

        ensemble_forecast = [
            float(np.mean(values)) for values in zip(*forecast_sources)
        ]
    except Exception as e:
        st.error(f"❌ Error generating forecast: {str(e)}")
        st.stop()

    # Create forecast dataframe
    forecast_dates = pd.date_range(
        start=df_features.index[-1] + timedelta(days=1), periods=forecast_days
    )
    forecast_columns = {
        "Date": forecast_dates,
        "Ensemble": ensemble_forecast,
    }
    forecast_columns["LR"] = (
        lr_forecast
        if linear_enabled and lr_results is not None
        else [np.nan] * forecast_days
    )
    forecast_columns["ML"] = (
        adv_forecast
        if advanced_enabled_models and adv_results is not None
        else [np.nan] * forecast_days
    )
    forecast_df = pd.DataFrame(forecast_columns)
    forecast_df["Change%"] = (forecast_df["Ensemble"].pct_change() * 100).fillna(0)

    # Generate signal
    forecast_next_pct = (ensemble_forecast[0] - live_price) / live_price * 100
    current_rsi = df_with_indicators["RSI"].iloc[-1]
    signal, signal_color = generate_signal(forecast_next_pct, current_rsi)

    # Display chart and signals
    st.markdown(
        '<div class="section-header">Price Analysis & Prediction</div>',
        unsafe_allow_html=True,
    )

    chart_col, signal_col = st.columns([3, 1])

    with chart_col:
        fig = plot_analysis_chart(df_with_indicators.iloc[-100:], forecast_df, ticker)
        st.plotly_chart(fig, use_container_width=True)

    with signal_col:
        # Signal card
        signal_class = f"signal-{signal}"
        target_price = ensemble_forecast[0]
        target_change = (target_price - live_price) / live_price * 100

        signal_html = f"""
        <div class="prediction-card">
            <div style="text-align: center; margin-bottom: 20px;">
                <div class="{signal_class}">{signal}</div>
            </div>
            <div style="font-size: 14px; color: #8b93a1; margin-bottom: 8px;">Target Price (Day 1)</div>
            <div style="font-size: 24px; font-weight: 700; color: #ffffff; margin-bottom: 16px;">
                {currency}{target_price:.2f}
            </div>
            <div style="font-size: 12px; color: {'#00d084' if target_change > 0 else '#ff4366'}; margin-bottom: 16px;">
                {target_change:+.2f}% Change
            </div>
            <hr style="border: 1px solid #2a3f5f; margin: 16px 0;">
            <div style="font-size: 12px; color: #8b93a1; margin-bottom: 8px;">Model Accuracy (R²)</div>
        </div>
        """
        st.markdown(signal_html, unsafe_allow_html=True)

        # Accuracy metrics
        metrics_sources = {}
        if lr_results is not None:
            metrics_sources.update(lr_results["metrics"])
        if adv_results is not None:
            metrics_sources.update(adv_results["metrics"])

        for model_name, metrics in metrics_sources.items():
            r2 = metrics["R2"]
            r2_norm = max(0, min(r2 * 100, 100))

            col_label, col_value = st.columns([2, 1])
            with col_label:
                st.write(f"**{model_name}**")
            with col_value:
                st.write(f"{r2:.3f}")

            # Progress bar
            bar_color = "#00d084" if r2 > 0.7 else "#ffc107" if r2 > 0.5 else "#ff4366"
            bar_html = f"""
            <div class="risk-bar-container" style="background: #1a1f2e;">
                <div style="width: {r2_norm}%; height: 100%; background-color: {bar_color}; transition: width 0.3s;"></div>
            </div>
            """
            st.markdown(bar_html, unsafe_allow_html=True)

    # Technical indicators
    st.markdown(
        '<div class="section-header">Technical Indicators</div>', unsafe_allow_html=True
    )

    indicator_cols = st.columns(6)

    rsi = df_with_indicators["RSI"].iloc[-1]
    macd = df_with_indicators["MACD"].iloc[-1]
    bb_pct = df_with_indicators["BB_pct"].iloc[-1]
    ma20 = df_with_indicators["MA20"].iloc[-1]
    ma50 = df_with_indicators["MA50"].iloc[-1]
    volatility = df_with_indicators["Volatility"].iloc[-1]

    indicators_data = [
        ("RSI(14)", f"{rsi:.2f}", "#00d084" if rsi < 70 else "#ff4366"),
        ("MACD", f"{macd:.4f}", "#00d084" if macd > 0 else "#ff4366"),
        ("BB%", f"{bb_pct*100:.1f}%", "#ffc107"),
        ("MA20", f"{currency}{ma20:.2f}", "#00d084"),
        ("MA50", f"{currency}{ma50:.2f}", "#00d084"),
        (
            "Volatility",
            f"{volatility*100:.2f}%",
            "#ff4366" if volatility > 0.03 else "#ffc107",
        ),
    ]

    for i, (label, value, color) in enumerate(indicators_data):
        with indicator_cols[i]:
            st.markdown(
                f"""
                <div style="background: #1a1f2e; border-left: 4px solid {color}; padding: 16px; border-radius: 8px;">
                    <div style="color: #8b93a1; font-size: 12px; margin-bottom: 8px;">{label}</div>
                    <div style="color: {color}; font-size: 20px; font-weight: 700;">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Forecast table
    st.markdown(
        '<div class="section-header">10-Day Forecast</div>', unsafe_allow_html=True
    )

    forecast_display = forecast_df.head(10).copy()
    forecast_display["Date"] = forecast_display["Date"].dt.strftime("%Y-%m-%d")
    forecast_display["LR"] = forecast_display["LR"].apply(
        lambda x: f"{currency}{x:.2f}"
    )
    forecast_display["ML"] = forecast_display["ML"].apply(
        lambda x: f"{currency}{x:.2f}"
    )
    forecast_display["Ensemble"] = forecast_display["Ensemble"].apply(
        lambda x: f"{currency}{x:.2f}"
    )
    forecast_display["Change%"] = forecast_display["Change%"].apply(
        lambda x: f"{x:+.2f}%"
    )
    forecast_display.columns = [
        "Date",
        "LR Forecast",
        "ML Forecast",
        "Avg Forecast",
        "Change %",
    ]
    forecast_display = forecast_display.reset_index(drop=True)

    st.dataframe(forecast_display, use_container_width=True, hide_index=True)

    # Sentiment
    if show_sentiment:
        st.markdown(
            '<div class="section-header">Market Sentiment 📰</div>',
            unsafe_allow_html=True,
        )

        sentiment_data = get_news_sentiment(ticker)

        sent_col1, sent_col2 = st.columns([1, 3])

        with sent_col1:
            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #1a2a3a 0%, #0f1820 100%); border: 1px solid #2a3f5f; border-radius: 12px; padding: 24px; text-align: center;">
                    <div style="font-size: 14px; color: #8b93a1; margin-bottom: 12px;">Overall Sentiment</div>
                    <div style="font-size: 32px; font-weight: 700; margin-bottom: 12px;">{sentiment_data['label']}</div>
                    <div style="font-size: 24px; color: {'#00d084' if sentiment_data['score'] > 0 else '#ff4366'}; font-weight: 700;">
                        {sentiment_data['score']:+.2f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with sent_col2:
            for news in sentiment_data["news"][:4]:
                sentiment_label = (
                    "positive"
                    if news["sentiment"] > 0.2
                    else "negative" if news["sentiment"] < -0.2 else "neutral"
                )
                border_color = (
                    "#00d084"
                    if sentiment_label == "positive"
                    else "#ff4366" if sentiment_label == "negative" else "#ffc107"
                )
                dot_emoji = (
                    "🟢"
                    if sentiment_label == "positive"
                    else "🔴" if sentiment_label == "negative" else "🟡"
                )

                st.markdown(
                    f"""
                    <div class="news-card {sentiment_label}">
                        <div style="display: flex; gap: 12px;">
                            <div style="font-size: 20px; min-width: 20px;">{dot_emoji}</div>
                            <div style="flex: 1;">
                                <div class="news-title">{news['title'][:70]}...</div>
                                <div class="news-source">{news['source']}</div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Risk analysis
    if show_risk:
        st.markdown(
            '<div class="section-header">Risk Analysis 📊</div>', unsafe_allow_html=True
        )

        risk_metrics = calculate_risk_metrics(df_features)

        risk_col1, risk_col2 = st.columns([2, 1])

        with risk_col1:
            risk_data = [
                (
                    "Volatility (Annual)",
                    f"{risk_metrics['volatility']*100:.2f}%",
                    "#ff4366" if risk_metrics["volatility"] > 0.3 else "#ffc107",
                ),
                (
                    "Sharpe Ratio",
                    f"{risk_metrics['sharpe']:.2f}",
                    "#00d084" if risk_metrics["sharpe"] > 1 else "#ffc107",
                ),
                ("Max Drawdown", f"{risk_metrics['max_drawdown']*100:.2f}%", "#ff4366"),
                ("Beta", f"{risk_metrics['beta']:.2f}", "#ffc107"),
                ("VaR (95%)", f"{risk_metrics['var_95']*100:.2f}%", "#ff4366"),
            ]

            for label, value, color in risk_data:
                st.markdown(
                    f"""
                    <div style="display: flex; justify-content: space-between; padding: 12px; background: #1a1f2e; border-radius: 8px; margin-bottom: 8px; border-left: 4px solid {color};">
                        <span style="color: #8b93a1;">{label}</span>
                        <span style="color: {color}; font-weight: 700; font-family: 'Space Mono', monospace;">{value}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with risk_col2:
            risk_score = risk_metrics["risk_score"]
            risk_color = (
                "#00d084"
                if risk_score < 30
                else "#ffc107" if risk_score < 60 else "#ff4366"
            )
            risk_level = (
                "LOW" if risk_score < 30 else "MEDIUM" if risk_score < 60 else "HIGH"
            )

            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #1a2a3a 0%, #0f1820 100%); border: 1px solid {risk_color}; border-radius: 12px; padding: 24px; text-align: center; box-shadow: 0 0 20px rgba(255, 67, 102, 0.2);">
                    <div style="font-size: 14px; color: #8b93a1; margin-bottom: 12px;">Risk Score</div>
                    <div style="font-size: 48px; font-weight: 700; color: {risk_color}; margin-bottom: 12px;">{risk_score:.0f}</div>
                    <div style="font-size: 16px; color: {risk_color}; font-weight: 600;">{risk_level}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Portfolio tips
    if show_portfolio:
        st.markdown(
            '<div class="section-header">Portfolio Tips 💼</div>',
            unsafe_allow_html=True,
        )

        tips_col1, tips_col2 = st.columns([1, 1])

        with tips_col1:
            st.markdown("**Investment Rationale**")

            if signal == "BUY":
                tips = [
                    "✓ Strong upward momentum detected",
                    "✓ RSI below overbought threshold",
                    "✓ Price forecast shows positive trend",
                    "✓ Consider DCA strategy for entry",
                ]
            elif signal == "SELL":
                tips = [
                    "✗ Downward pressure evident",
                    "✗ RSI near overbought or above threshold",
                    "✗ Price forecast shows decline",
                    "✗ Consider taking profits or reducing position",
                ]
            else:
                tips = [
                    "≈ Neutral market conditions",
                    "≈ No clear directional bias",
                    "≈ Good for range-bound trading",
                    "≈ Wait for clearer signals",
                ]

            for tip in tips:
                st.markdown(f"• {tip}")

        with tips_col2:
            # Portfolio allocation donut
            allocation_data = {ticker: 40, "Other Holdings": 60}

            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=list(allocation_data.keys()),
                        values=list(allocation_data.values()),
                        hole=0.3,
                        marker=dict(colors=["#00d084", "#2a3f5f"]),
                    )
                ]
            )

            fig_donut.update_layout(
                title_text="Suggested Portfolio Allocation",
                template="plotly_dark",
                plot_bgcolor="#0a0e1a",
                paper_bgcolor="#0a0e1a",
                font=dict(color="#e0e6ed", family="Space Mono", size=11),
                height=400,
            )

            st.plotly_chart(fig_donut, use_container_width=True)

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #8b93a1; font-size: 12px; margin-top: 32px;">
            <div style="margin-bottom: 12px;">
                <strong>⚠️ Disclaimer:</strong> This analysis is for educational purposes only. 
                Stock market investing involves risk. Always consult a financial advisor before making investment decisions.
            </div>
            <div style="margin-bottom: 12px;">
                <strong>📊 Data Source:</strong> Yahoo Finance | 
                <strong>Last Updated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}
            </div>
            <div>
                <strong>📚 Built with:</strong> Streamlit | Scikit-Learn | Plotly | Yahoo Finance API
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

else:
    # Welcome screen
    st.markdown(
        """
        <div style="text-align: center; padding: 80px 20px;">
            <div style="font-size: 64px; margin-bottom: 20px;">📈</div>
            <h1 style="color: #ffffff; font-size: 48px; margin-bottom: 16px; font-weight: 700;">AI Stock Analyst Pro</h1>
            <p style="color: #8b93a1; font-size: 20px; margin-bottom: 40px;">Professional Stock Market Analysis & Prediction Engine</p>
            
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; max-width: 900px; margin: 0 auto;">
                <div style="background: #1a1f2e; padding: 24px; border-radius: 12px; border: 1px solid #2a3f5f;">
                    <div style="font-size: 32px; margin-bottom: 12px;">🤖</div>
                    <div style="color: #ffffff; font-weight: 600; margin-bottom: 8px;">ML Predictions</div>
                    <div style="color: #8b93a1; font-size: 14px;">Linear Regression + Ensemble Models</div>
                </div>
                
                <div style="background: #1a1f2e; padding: 24px; border-radius: 12px; border: 1px solid #2a3f5f;">
                    <div style="font-size: 32px; margin-bottom: 12px;">📊</div>
                    <div style="color: #ffffff; font-weight: 600; margin-bottom: 8px;">Technical Analysis</div>
                    <div style="color: #8b93a1; font-size: 14px;">RSI, MACD, Bollinger Bands</div>
                </div>
                
                <div style="background: #1a1f2e; padding: 24px; border-radius: 12px; border: 1px solid #2a3f5f;">
                    <div style="font-size: 32px; margin-bottom: 12px;">📰</div>
                    <div style="color: #ffffff; font-weight: 600; margin-bottom: 8px;">Sentiment Analysis</div>
                    <div style="color: #8b93a1; font-size: 14px;">Real-time News Sentiment Tracking</div>
                </div>
                
                <div style="background: #1a1f2e; padding: 24px; border-radius: 12px; border: 1px solid #2a3f5f;">
                    <div style="font-size: 32px; margin-bottom: 12px;">⚡</div>
                    <div style="color: #ffffff; font-weight: 600; margin-bottom: 8px;">Signal Generation</div>
                    <div style="color: #8b93a1; font-size: 14px;">Automated BUY/SELL/HOLD Signals</div>
                </div>
                
                <div style="background: #1a1f2e; padding: 24px; border-radius: 12px; border: 1px solid #2a3f5f;">
                    <div style="font-size: 32px; margin-bottom: 12px;">📈</div>
                    <div style="color: #ffffff; font-weight: 600; margin-bottom: 8px;">Price Forecasting</div>
                    <div style="color: #8b93a1; font-size: 14px;">Up to 30 Days Future Prediction</div>
                </div>
                
                <div style="background: #1a1f2e; padding: 24px; border-radius: 12px; border: 1px solid #2a3f5f;">
                    <div style="font-size: 32px; margin-bottom: 12px;">⚠️</div>
                    <div style="color: #ffffff; font-weight: 600; margin-bottom: 8px;">Risk Metrics</div>
                    <div style="color: #8b93a1; font-size: 14px;">Volatility, Sharpe, Max Drawdown</div>
                </div>
            </div>
            
            <div style="margin-top: 60px; padding: 20px; background: rgba(0, 208, 132, 0.1); border: 1px solid #00d084; border-radius: 12px; max-width: 600px; margin-left: auto; margin-right: auto;">
                <div style="color: #00d084; font-weight: 600; margin-bottom: 8px;">🚀 Get Started</div>
                <div style="color: #8b93a1; font-size: 14px;">Configure your stock selection in the sidebar and click "Analyze Stock" to begin analysis.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
