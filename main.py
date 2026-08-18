"""
main.py
-------
Municipal Sensor Network Data Processor (Geospatial Data Aggregator)

Reads raw sensor readings (Timestamp, Latitude, Longitude, PM25_ugm3),
assigns each reading to a predefined geographic zone using vectorized
boolean conditions, then aggregates PM2.5 statistics (mean/min/max) per
zone and writes the summary to a CSV.

Usage
-----
    python main.py

Expects:
    data/raw_sensor_data.csv   (run generate_data.py first if missing)
    zones.json                 (zone bounding-box definitions)

Produces:
    data/zone_summary.csv
    zone_map.png               (visual sanity check of zone assignment)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw_sensor_data.csv"
ZONES_PATH = BASE_DIR / "zones.json"
SUMMARY_OUTPUT_PATH = BASE_DIR / "data" / "zone_summary.csv"


def load_zones(zones_path: Path) -> list[dict]:
    """Load zone bounding-box definitions from a JSON config file."""
    with open(zones_path, "r") as f:
        config = json.load(f)
    return config["zones"]


def assign_zone(df: pd.DataFrame, zones: list[dict]) -> pd.DataFrame:
    """Assign each row a Zone_ID based on which zone's bounding box its
    (Latitude, Longitude) falls into. Rows outside all defined zones get
    Zone_ID = -1 (unassigned).

    Uses vectorized boolean masks (no explicit row-by-row iteration),
    as required for pandas efficiency.
    """
    df = df.copy()
    df["Zone_ID"] = -1  # default: unassigned
    df["Zone_Name"] = "Unassigned"

    for zone in zones:
        mask = (
            (df["Latitude"] >= zone["lat_min"]) & (df["Latitude"] < zone["lat_max"]) &
            (df["Longitude"] >= zone["lon_min"]) & (df["Longitude"] < zone["lon_max"])
        )
        df.loc[mask, "Zone_ID"] = zone["zone_id"]
        df.loc[mask, "Zone_Name"] = zone["name"]

    return df


def summarize_by_zone(df: pd.DataFrame) -> pd.DataFrame:
    """Group by Zone_ID and compute average/min/max PM2.5 per zone."""
    summary = (
        df[df["Zone_ID"] != -1]  # exclude unassigned points from the summary
        .groupby(["Zone_ID", "Zone_Name"])["PM25_ugm3"]
        .agg(avg_PM25="mean", min_PM25="min", max_PM25="max", reading_count="count")
        .reset_index()
        .sort_values("Zone_ID")
    )
    summary[["avg_PM25", "min_PM25", "max_PM25"]] = summary[
        ["avg_PM25", "min_PM25", "max_PM25"]
    ].round(2)
    return summary


def run_sanity_checks(df: pd.DataFrame, zones: list[dict]) -> None:
    """Basic sanity checks on zone assignment logic (non-functional
    requirement from the project brief)."""
    n_unassigned = (df["Zone_ID"] == -1).sum()
    assert n_unassigned < len(df), "All points were left unassigned — check zone bounds."

    # Every assigned zone_id should correspond to a valid configured zone
    valid_ids = {z["zone_id"] for z in zones} | {-1}
    assert set(df["Zone_ID"].unique()).issubset(valid_ids), "Unexpected Zone_ID found."

    print(f"[Sanity check] {n_unassigned} of {len(df)} readings fell outside all zones.")
    print("[Sanity check] Passed: all Zone_IDs are valid.")


def main():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"{RAW_DATA_PATH} not found. Run `python generate_data.py` first."
        )

    df = pd.read_csv(RAW_DATA_PATH, parse_dates=["Timestamp"])
    zones = load_zones(ZONES_PATH)

    df = assign_zone(df, zones)
    run_sanity_checks(df, zones)

    summary = summarize_by_zone(df)
    summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)

    print("\nZone-level PM2.5 summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved summary -> {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
