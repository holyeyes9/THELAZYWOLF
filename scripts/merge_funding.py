from pathlib import Path
import glob
import sys

import pandas as pd


BASE_DATASET_CANDIDATES = [
    Path("data/processed/ethusdt_5m_full.csv"),
    Path("data/processed/ethusdt_5m_full_new.csv"),
]
FUNDING_GLOB = "data/raw/funding/ETHUSDT-fundingRate-*.csv"
OUTPUT_PATH = Path("data/processed/ethusdt_5m_with_funding.csv")

EXPECTED_FUNDING_COLUMNS = [
    "calc_time",
    "funding_interval_hours",
    "last_funding_rate",
]


def _resolve_base_dataset() -> Path:
    for path in BASE_DATASET_CANDIDATES:
        if path.exists():
            return path
    checked = ", ".join(str(p) for p in BASE_DATASET_CANDIDATES)
    raise FileNotFoundError(f"No base 5m dataset found. Checked: {checked}")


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


def _load_funding(files: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for file_path in files:
        frame = pd.read_csv(file_path)
        if len(frame.columns) != len(EXPECTED_FUNDING_COLUMNS):
            raise ValueError(
                f"{file_path} has {len(frame.columns)} columns, "
                f"expected {len(EXPECTED_FUNDING_COLUMNS)}."
            )
        if list(frame.columns) != EXPECTED_FUNDING_COLUMNS:
            frame = frame.copy()
            frame.columns = EXPECTED_FUNDING_COLUMNS

        # Some raw files may contain repeated header rows in the body.
        frame = frame[frame["calc_time"] != "calc_time"]
        frames.append(frame)

    funding = pd.concat(frames, ignore_index=True)
    funding["calc_time"] = pd.to_numeric(funding["calc_time"], errors="coerce")
    funding["funding_interval_hours"] = pd.to_numeric(
        funding["funding_interval_hours"], errors="coerce"
    )
    funding["last_funding_rate"] = pd.to_numeric(funding["last_funding_rate"], errors="coerce")

    funding = funding.dropna(subset=["calc_time", "last_funding_rate"]).copy()
    funding["calc_time"] = funding["calc_time"].astype("int64")
    funding["timestamp"] = pd.to_datetime(funding["calc_time"], unit="ms", utc=True)

    funding = (
        funding.sort_values("timestamp")
        .drop_duplicates(subset=["calc_time"], keep="last")
        .reset_index(drop=True)
    )
    return funding


def main() -> int:
    base_path = _resolve_base_dataset()
    funding_files = sorted(glob.glob(FUNDING_GLOB))

    print(f"Using base dataset: {base_path}")
    print(f"Funding files found: {len(funding_files)}")

    if not funding_files:
        print(f"No funding CSV files found for pattern: {FUNDING_GLOB}")
        return 1

    base = _load_base(base_path)
    funding = _load_funding(funding_files)

    merged = pd.merge_asof(
        base.sort_values("timestamp"),
        funding[["timestamp", "funding_interval_hours", "last_funding_rate"]].sort_values(
            "timestamp"
        ),
        on="timestamp",
        direction="backward",
    )
    merged = merged.rename(columns={"last_funding_rate": "funding_rate"})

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

    missing_funding = int(merged["funding_rate"].isna().sum())
    print(f"Merged rows: {len(merged)}")
    print(f"Missing funding rows: {missing_funding}")
    print(
        "Funding time range:",
        funding["timestamp"].iloc[0].isoformat(),
        "to",
        funding["timestamp"].iloc[-1].isoformat(),
    )
    print(f"Saved: {save_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
