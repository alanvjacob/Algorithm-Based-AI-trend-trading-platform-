<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Flask-API-000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/Plotly-Charts-3f4f75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">
</p>

<h1 align="center">🧠 TrendSense AI</h1>
<h3 align="center">AI-Powered Trend Trading Platform</h3>

<p align="center">
Machine learning algorithms analyze 14+ technical indicators to predict market trends,<br>
generate multi-factor trade signals, backtest strategies, and visualize portfolio performance.
</p>

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **ML Trend Prediction** | Random Forest classifier detects Uptrend / Downtrend / Sideways with confidence scoring |
| 📊 **14+ Technical Indicators** | SMA, EMA, MACD, RSI, Bollinger Bands, Stochastic, ATR, OBV, VWAP, and more |
| 🚦 **Smart Signals** | Multi-factor BUY/SELL/HOLD signals with minimum confirmation requirements |
| 📈 **Backtesting Engine** | Full portfolio simulation with Sharpe ratio, max drawdown, win rate, and equity curves |
| ⚡ **Risk Management** | ATR-based position sizing, dynamic stop-loss, max drawdown kill-switch |
| 🌐 **Web Dashboard** | Premium dark-mode UI with interactive Plotly.js charts (candlestick, RSI, MACD) |
| 💻 **CLI Interface** | Full command-line control for analysis, backtesting, and launching the dashboard |

## 🏗️ Architecture

```
TrendSense-AI/
├── main.py                    # CLI entry point
├── app.py                     # Flask web dashboard server
├── config/settings.py         # Centralized configuration
├── core/
│   ├── indicators.py          # 14+ technical indicators (SMA, RSI, MACD, etc.)
│   ├── model.py               # Random Forest trend prediction model
│   ├── signals.py             # Multi-factor signal generator
│   ├── backtester.py          # Portfolio simulation & performance metrics
│   └── risk_manager.py        # Position sizing & risk controls
├── data/fetcher.py            # Yahoo Finance data acquisition with caching
├── utils/logger.py            # Structured logging
├── static/                    # Web dashboard (HTML, CSS, JS)
└── tests/                     # Unit tests
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd TrendSense-AI
pip install -r requirements.txt
```

### 2. Run ML Analysis (CLI)

```bash
python main.py analyze AAPL --start 2024-01-01 --end 2026-03-01
```

**Output:**
- Trend prediction (Uptrend/Downtrend/Sideways) with confidence %
- Trade signal (BUY/SELL/HOLD) with supporting indicator confirmations
- Feature importance ranking

### 3. Run Backtesting

```bash
python main.py backtest TSLA --start 2024-01-01 --end 2026-03-01 --initial-capital 10000
```

**Output:**
- Strategy return vs buy-and-hold benchmark
- Sharpe ratio, max drawdown, win rate
- Complete trade log

### 4. Launch Web Dashboard

```bash
python main.py dashboard --port 5000
```

Open `http://localhost:5000` — enter any ticker to run the full analysis pipeline with interactive charts.

## 🧪 Run Tests

```bash
python -m pytest tests/ -v
```

## 📊 How It Works

```
Market Data (Yahoo Finance)
         │
         ▼
┌─────────────────────┐
│  Feature Engineering │ ─── 14+ Technical Indicators
│  (indicators.py)     │     SMA, EMA, MACD, RSI, BB, ATR...
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  ML Trend Prediction │ ─── Random Forest Classifier
│  (model.py)          │     Walk-forward validation
└─────────┬───────────┘     Lagged features for temporal context
          │
          ▼
┌─────────────────────┐
│  Signal Generator    │ ─── Multi-factor confirmation
│  (signals.py)        │     BUY only if model + 2+ indicators agree
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Risk Manager        │ ─── ATR-based stop-loss
│  (risk_manager.py)   │     Position sizing (2% risk per trade)
└─────────┬───────────┘     Drawdown kill-switch (15%)
          │
          ▼
┌─────────────────────┐
│  Backtester          │ ─── Portfolio simulation
│  (backtester.py)     │     Sharpe, drawdown, win rate
└─────────────────────┘     Equity curve vs benchmark
```

## ⚙️ Configuration

All parameters are configurable in `config/settings.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `risk_per_trade` | 2% | Portfolio % risked per trade |
| `max_drawdown_pct` | 15% | Kill-switch threshold |
| `n_estimators` | 200 | Random Forest trees |
| `min_confidence` | 55% | Minimum ML confidence for signal |
| `min_confirmations` | 2 | Minimum indicator confirmations |
| `stop_loss_atr_mult` | 2.0x | Stop-loss distance (ATR multiple) |

## 🛡️ Disclaimer

> **This is an educational project for portfolio demonstration purposes.**
> It is not financial advice. Do not use this for real trading without thorough
> independent testing and risk assessment. Past performance does not guarantee
> future results.

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with ❤️ using Python, scikit-learn, Flask & Plotly.js
</p>
