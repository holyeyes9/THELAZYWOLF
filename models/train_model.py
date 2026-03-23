import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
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

split = int(len(df)*0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

def build_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
    )


def evaluate_probs(y_true: pd.Series, probs: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probs, 1e-6, 1 - 1e-6)
    preds = (clipped >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "brier": float(brier_score_loss(y_true, clipped)),
        "logloss": float(log_loss(y_true, clipped, labels=[0, 1])),
    }


def build_calibrator(method: str) -> CalibratedClassifierCV:
    tscv = TimeSeriesSplit(n_splits=5)
    try:
        return CalibratedClassifierCV(
            estimator=build_model(),
            method=method,
            cv=tscv,
        )
    except TypeError:
        return CalibratedClassifierCV(
            base_estimator=build_model(),
            method=method,
            cv=tscv,
        )


base_model = build_model()
base_model.fit(X_train, y_train)
base_probs = base_model.predict_proba(X_test)[:, 1]
base_metrics = evaluate_probs(y_test, base_probs)

sigmoid_model = build_calibrator("sigmoid")
sigmoid_model.fit(X_train, y_train)
sigmoid_probs = sigmoid_model.predict_proba(X_test)[:, 1]
sigmoid_metrics = evaluate_probs(y_test, sigmoid_probs)

isotonic_model = build_calibrator("isotonic")
isotonic_model.fit(X_train, y_train)
isotonic_probs = isotonic_model.predict_proba(X_test)[:, 1]
isotonic_metrics = evaluate_probs(y_test, isotonic_probs)

print("Base metrics:", base_metrics)
print("Sigmoid calibrated metrics:", sigmoid_metrics)
print("Isotonic calibrated metrics:", isotonic_metrics)
all_metrics = {
    "base": base_metrics,
    "sigmoid": sigmoid_metrics,
    "isotonic": isotonic_metrics,
}
best_method = min(all_metrics, key=lambda name: all_metrics[name]["logloss"])
print("Best method by logloss:", best_method)

prob_df = df.iloc[split:].copy()
prob_df["prob_up_base"] = base_probs
prob_df["prob_up_sigmoid"] = sigmoid_probs
prob_df["prob_up_isotonic"] = isotonic_probs
prob_df["prob_down_base"] = 1 - prob_df["prob_up_base"]
prob_df["prob_down_sigmoid"] = 1 - prob_df["prob_up_sigmoid"]
prob_df["prob_down_isotonic"] = 1 - prob_df["prob_up_isotonic"]

# Default downstream probabilities use the best method by logloss.
prob_df["prob_up"] = prob_df[f"prob_up_{best_method}"]
prob_df["prob_down"] = prob_df[f"prob_down_{best_method}"]

prob_df.to_csv("data/processed/model_predictions.csv", index=False)
prob_df.to_csv("data/processed/model_predictions_calibrated.csv", index=False)
