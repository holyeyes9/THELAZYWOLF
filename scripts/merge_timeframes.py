from pathlib import Path
import glob
import sys

import pandas as pd


BASE_DATASET_CANDIDATES = [
    Path("data/processed/ethusdt_5m_with_funding.csv"),
    Path("data/processed/ethusdt_5m_full.csv"),
    Path("data/processed/ethusdt_5m_full_new.csv"),
]
RAW_15M_GLOB = "data/raw/ETHUSDT_15m/*.csv"
RAW_1H_GLOB = "data/raw/ETHUSDT_1h/*.csv"
OUTPUT_PATH = Path("data/processed/merged_dataset.csv")

EXPECTED_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def _resolve_base_dataset() -> Path:
    for path in BASE_DATASET_CANDIDATES:
        if path.exists():
            return path
    checked = ", ".join(str(p) for p in BASE_DATASET_CANDIDATES)
    raise FileNotFoundError(f"No base dataset found. Checked: {checked}")


def _load_base(path: Path) -> pd.DataFrame:
    base = pd.read_csv(path, low_memory=False)

    if "open_time" not in base.columns:
        raise ValueError(f"{path} is missing required column: open_time")

    base["open_time"] = pd.to_numeric(base["open_time"], errors="coerce")
    base = base.dropna(subset=["open_time"]).copy()
    base["open_time"] = base["open_time"].astype("int64")

    if "timestamp" in base.columns:
        base["timestamp"] = pd.to_datetime(base["timestamp"], utc=True, errors="coerce")
    else:
        base["timestamp"] = pd.to_datetime(base["open_time"], unit="ms", utc=True)

    base = base.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return base


def _load_timeframe(files: list[str], output_col: str) -> pd.DataFrame:
    if not files:
        raise ValueError(f"No files found for {output_col}")

    frames: list[pd.DataFrame] = []
    for file_path in files:
        frame = pd.read_csv(file_path)
        if len(frame.columns) != len(EXPECTED_KLINE_COLUMNS):
            raise ValueError(
                f"{file_path} has {len(frame.columns)} columns, "
                f"expected {len(EXPECTED_KLINE_COLUMNS)}."
            )
        if list(frame.columns) != EXPECTED_KLINE_COLUMNS:
            frame = frame.copy()
            frame.columns = EXPECTED_KLINE_COLUMNS

        # Some downloaded files can include repeated headers inside the body.
        frame = frame[frame["open_time"] != "open_time"]
        frames.append(frame[["open_time", "close"]])

    df = pd.concat(frames, ignore_index=True)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["open_time", "close"]).copy()
    df["open_time"] = df["open_time"].astype("int64")
    df = (
        df.sort_values("open_time")
        .drop_duplicates(subset=["open_time"], keep="last")
        .reset_index(drop=True)
    )
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df[["timestamp", "close"]].rename(columns={"close": output_col})
    return df


def main() -> int:
    base_path = _resolve_base_dataset()
    files15 = sorted(glob.glob(RAW_15M_GLOB))
    files1h = sorted(glob.glob(RAW_1H_GLOB))

    print(f"Using base dataset: {base_path}")
    print(f"15m files found: {len(files15)}")
    print(f"1h files found: {len(files1h)}")

    if not files15 or not files1h:
        print("Missing timeframe files. Ensure both 15m and 1h raw CSVs are present.")
        return 1

    base = _load_base(base_path)
    tf15 = _load_timeframe(files15, "close_15m")
    tf1h = _load_timeframe(files1h, "close_1h")

    merged = pd.merge_asof(
        base.sort_values("timestamp"),
        tf15.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )
    merged = pd.merge_asof(
        merged.sort_values("timestamp"),
        tf1h.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_path = OUTPUT_PATH
    try:
        merged.to_csv(save_path, index=False)
    except PermissionError:
        # On Windows, overwrite can fail when a file is open in another app.
        save_path = OUTPUT_PATH.with_name(f"{OUTPUT_PATH.stem}_new.csv")
        merged.to_csv(save_path, index=False)
        print(
            f"Could not overwrite {OUTPUT_PATH} due to a file lock. "
            f"Saved to {save_path} instead."
        )

    print(f"Merged rows: {len(merged)}")
    print(f"Missing close_15m rows: {int(merged['close_15m'].isna().sum())}")
    print(f"Missing close_1h rows: {int(merged['close_1h'].isna().sum())}")
    print(f"Saved: {save_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
