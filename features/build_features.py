from pathlib import Path
import sys

import numpy as np
import pandas as pd


INPUT_CANDIDATES = [
    Path("data/processed/merged_dataset.csv"),
    Path("data/processed/ethusdt_5m_with_funding.csv"),
    Path("data/processed/ethusdt_5m_full.csv"),
    Path("data/processed/ethusdt_5m_full_new.csv"),
]
OUTPUT_PATH = Path("data/processed/ethusdt_features.csv")

MODEL_FEATURES = [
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


def _resolve_input_path() -> Path:
    for path in INPUT_CANDIDATES:
        if path.exists():
            return path
    checked = ", ".join(str(p) for p in INPUT_CANDIDATES)
    raise FileNotFoundError(f"No input dataset found. Checked: {checked}")


def main() -> int:
    input_path = _resolve_input_path()
    df = pd.read_csv(input_path, low_memory=False)
    print(f"Input dataset: {input_path}")
    print(f"Loaded rows: {len(df)}")

    required = ["open", "high", "low", "close", "volume"]
    missing_required = [col for col in required if col not in df.columns]
    if missing_required:
        raise ValueError(f"Input missing required columns: {missing_required}")

    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_15m",
        "close_1h",
        "funding_rate",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    elif "open_time" in df.columns:
        df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
        df = df.dropna(subset=["open_time"]).copy()
        df["open_time"] = df["open_time"].astype("int64")
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
    else:
        raise ValueError("Input must contain either `timestamp` or `open_time`.")

    # 1) Volatility regime
    returns = df["close"].pct_change(fill_method=None)
    df["volatility_20"] = returns.rolling(20, min_periods=20).std()
    df["volatility_50"] = returns.rolling(50, min_periods=50).std()

    # 2) Trend strength (not direction)
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["trend_strength"] = (df["ema20"] - df["ema50"]).abs() / df["close"].replace(0, np.nan)

    # 3) Price distance from mean
    mean_20 = df["close"].rolling(20, min_periods=20).mean()
    std_20 = df["close"].rolling(20, min_periods=20).std().replace(0, np.nan)
    df["zscore_20"] = (df["close"] - mean_20) / std_20

    # 4) Momentum acceleration
    df["momentum_5"] = df["close"] - df["close"].shift(5)
    df["momentum_accel"] = df["momentum_5"] - df["momentum_5"].shift(5)

    # 5) Candle body strength
    df["candle_body"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)

    # 6) Wick pressure
    oc_max = df[["open", "close"]].max(axis=1)
    oc_min = df[["open", "close"]].min(axis=1)
    df["upper_wick"] = (df["high"] - oc_max) / df["close"].replace(0, np.nan)
    df["lower_wick"] = (oc_min - df["low"]) / df["close"].replace(0, np.nan)

    # 7) Volume spike
    df["volume_ma20"] = df["volume"].rolling(20, min_periods=20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma20"].replace(0, np.nan)

    # 8) Multi-timeframe trend
    for tf_col, ema_col, trend_col in [
        ("close_15m", "ema50_15m", "trend_15m"),
        ("close_1h", "ema50_1h", "trend_1h"),
    ]:
        if tf_col not in df.columns:
            raise ValueError(
                f"Input missing `{tf_col}`. Run scripts/merge_timeframes.py before building features."
            )
        df[ema_col] = df[tf_col].ewm(span=50, adjust=False).mean()
        df[trend_col] = (df[tf_col] > df[ema_col]).astype("int8")

    # 9) VWAP deviation
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vwap_num = (typical_price * df["volume"]).cumsum()
    vwap_den = df["volume"].replace(0, np.nan).cumsum()
    df["vwap"] = vwap_num / vwap_den
    df["vwap_dev"] = (df["close"] - df["vwap"]) / df["vwap"].replace(0, np.nan)

    # 10) Funding rate bias
    if "funding_rate" not in df.columns:
        raise ValueError(
            "Input missing `funding_rate`. Run scripts/merge_funding.py before building features."
        )
    df["funding_bias"] = df["funding_rate"].rolling(24, min_periods=24).mean()

    # 11) Volatility breakout signal
    df["volatility_ratio"] = df["volatility_20"] / df["volatility_50"].replace(0, np.nan)

    # 12) Market structure change
    df["higher_high"] = (df["high"] > df["high"].shift(1)).astype("int8")
    df["lower_low"] = (df["low"] < df["low"].shift(1)).astype("int8")

    # Binary next-bar target
    df["future_close"] = df["close"].shift(-1)
    df["target"] = (df["future_close"] > df["close"]).astype("int8")

    needed_for_training = MODEL_FEATURES + ["target"]
    print(f"Before cleaning: {len(df)}")
    df = df.dropna(subset=needed_for_training).reset_index(drop=True)
    print(f"After cleaning: {len(df)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Feature dataset saved: {OUTPUT_PATH}")
    print("Model features:", ", ".join(MODEL_FEATURES))

    return 0


if __name__ == "__main__":
    sys.exit(main())
