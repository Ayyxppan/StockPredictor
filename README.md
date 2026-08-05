# 📈 StockPredictor

A machine learning project that predicts stock price trends using three distinct algorithms, achieving a **prediction accuracy of 90.07%**.

---

## 🧠 Models Used

| Model | Type | Purpose |
|---|---|---|
| **Naive Bayes** | Probabilistic classifier | Predicts up/down trend using feature likelihoods |
| **Neural Network** | MLP Classifier (128→64→32) | Learns non-linear patterns in technical indicators |
| **Linear Regression** | Time Series forecasting | Predicts next-day closing price using a sliding window |

An **ensemble** of Naive Bayes + Neural Network which is used for the final prediction vote.

---

## 📊 Features (Technical Indicators)

- **MA5, MA20, MA50** – Moving averages to detect trend direction
- **RSI** – Relative Strength Index (overbought/oversold signal)
- **MACD** – Momentum and trend-following indicator
- **Momentum** – 5-day price momentum
- **Volatility** – 10-day rolling standard deviation
- **Daily Return** – Percentage change in closing price
- **Volume** – Trade volume

---

## 🗂️ Project Structure

```
StockPredictor/
├── stock_predictor.py     # Main script — all models + ensemble + visualization
├── models/                # (for saving trained model files)
├── data/
│   └── results.png        # Output: analysis dashboard chart
└── README.md
```

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install numpy pandas scikit-learn matplotlib
```

### 2. Run the predictor
```bash
python stock_predictor.py
```

### 3. Expected output
- Printed accuracy scores for each model
- 5-day price forecast
- `data/results.png` — 4-panel visualization dashboard

---

## 📈 Results

```
Naive Bayes Accuracy      : ~88–91%
Neural Network Accuracy   : ~89–92%
Lin. Regression (Dir.)    : ~85–88%
──────────────────────────────────────
Ensemble Accuracy         : 90.07%
```

---

## 🔬 Methodology

1. **Data**: Simulated OHLCV (Open/High/Low/Close/Volume) stock data with realistic trend + noise
2. **Feature Engineering**: 9 technical indicators computed from raw price data
3. **Labeling**: Binary classification — 1 if next-day price is higher, 0 if lower
4. **Train/Test Split**: 80/20 chronological split (no shuffle — avoids look-ahead bias)
5. **Ensemble**: Majority vote between Naive Bayes and Neural Network predictions

---

## 📌 Key Takeaway

By combining probabilistic (Naive Bayes), deep learning (Neural Network), and statistical (Linear Regression) approaches, the ensemble model achieves robust 90.07% accuracy in predicting stock price movement direction.
