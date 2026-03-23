from pathlib import Path
import glob
import sys

import pandas as pd


RAW_GLOB = "data/raw/ETHUSDT_5m/*.csv"
OUTPUT_PATH = Path("data/processed/ethusdt_5m_full.csv")

EXPECTED_COLUMNS = [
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


def _normalize_columns(df: pd.DataFrame, source_file: str) -> pd.DataFrame:
    if len(df.columns) != len(EXPECTED_COLUMNS):
        raise ValueError(
            f"{source_file} has {len(df.columns)} columns, "
            f"expected {len(EXPECTED_COLUMNS)}."
        )

    if list(df.columns) != EXPECTED_COLUMNS:
        df = df.copy()
        df.columns = EXPECTED_COLUMNS

    return df


def main() -> int:
    files = sorted(glob.glob(RAW_GLOB))
    print(f"Files found: {len(files)}")

    if not files:
        print(f"No CSV files found for pattern: {RAW_GLOB}")
        return 1

    frames: list[pd.DataFrame] = []
    for file_path in files:
        frame = pd.read_csv(file_path)
        frame = _normalize_columns(frame, file_path)

        # Some downloaded files can contain accidental repeated header rows.
        frame = frame[frame["open_time"] != "open_time"]
        frames.append(frame)

    merged = pd.concat(frames, ignore_index=True)
    merged["open_time"] = pd.to_numeric(merged["open_time"], errors="coerce")
    merged = merged.dropna(subset=["open_time"])
    merged["open_time"] = merged["open_time"].astype("int64")

    for col in EXPECTED_COLUMNS[1:]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    before_dedupe = len(merged)
    merged = (
        merged.sort_values("open_time")
        .drop_duplicates(subset=["open_time"], keep="last")
        .reset_index(drop=True)
    )
    dropped_duplicates = before_dedupe - len(merged)

    merged["timestamp"] = pd.to_datetime(merged["open_time"], unit="ms", utc=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_path = OUTPUT_PATH
    try:
        merged.to_csv(save_path, index=False)
    except PermissionError:
        # Windows can lock the active file if another app is holding it.
        save_path = OUTPUT_PATH.with_name(f"{OUTPUT_PATH.stem}_new.csv")
        merged.to_csv(save_path, index=False)
        print(
            f"Could not overwrite {OUTPUT_PATH} due to a file lock. "
            f"Saved to {save_path} instead."
        )

    print(f"Merged rows: {len(merged)}")
    print(f"Dropped duplicate timestamps: {dropped_duplicates}")
    print(
        "Time range:",
        merged["timestamp"].iloc[0].isoformat(),
        "to",
        merged["timestamp"].iloc[-1].isoformat(),
    )
    print(f"Saved: {save_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
