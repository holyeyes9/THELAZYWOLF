import pandas as pd
from xgboost import XGBClassifier
import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

df = pd.read_csv("data/processed/ethusdt_features.csv")

features = [
    "volatility_20",
    "volatility_50",
    "trend_strength",
    "zscore_20",
    "momentum_5",
    "momentum_accel",
    "candle_body",
    "upper_wick",
    "lower_wick",
    "volume_ratio",
    "trend_15m",
    "trend_1h",
    "vwap_dev",
    "funding_bias",
    "volatility_ratio",
    "higher_high",
    "lower_low",
]

X = df[features]
y = df["target"]

train_window = 200000
test_window = 50000

start = train_window
acc_results = []
brier_results = []
logloss_results = []

while start + test_window < len(df):

    train_start=start-train_window
    train_end=start
    test_end=start+test_window

    X_train=X.iloc[train_start:train_end]
    y_train=y.iloc[train_start:train_end]

    X_test=X.iloc[start:test_end]
    y_test=y.iloc[start:test_end]

    model=XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )

    model.fit(X_train,y_train)

    probs = model.predict_proba(X_test)[:, 1]
    probs = np.clip(probs, 1e-6, 1 - 1e-6)
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    brier = brier_score_loss(y_test, probs)
    ll = log_loss(y_test, probs, labels=[0, 1])

    acc_results.append(acc)
    brier_results.append(brier)
    logloss_results.append(ll)

    print("Window metrics:", {"accuracy": acc, "brier": brier, "logloss": ll})

    start+=test_window

print("Average accuracy:", sum(acc_results) / len(acc_results))
print("Average brier:", sum(brier_results) / len(brier_results))
print("Average logloss:", sum(logloss_results) / len(logloss_results))
