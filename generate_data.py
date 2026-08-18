"""
generate_data.py
-----------------
Generates a synthetic municipal sensor dataset (Timestamp, Latitude,
Longitude, PM25_ugm3) that mimics readings from an air-quality sensor
network scattered across a city.

Run this once to create data/raw_sensor_data.csv, which main.py then
consumes.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_ROWS = 800

# Overall city bounding box — Raipur, Chhattisgarh, India
# (matches the union of all zones in zones.json)
CITY_LAT_RANGE = (21.18, 21.33)
CITY_LON_RANGE = (81.55, 81.72)

# PM2.5 readings (µg/m³) — WHO "good" air quality is roughly under 12,
# so we simulate a realistic noisy range from clean to polluted.
PM25_RANGE = (5.0, 120.0)


def generate_sensor_data(n_rows: int = N_ROWS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a synthetic sensor-reading DataFrame.

    Parameters
    ----------
    n_rows : int
        Number of sensor readings to simulate.
    seed : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns: Timestamp, Latitude, Longitude, PM25_ugm3
    """
    rng = np.random.default_rng(seed)

    timestamps = pd.date_range("2026-01-01", periods=n_rows, freq="15min")
    latitudes = rng.uniform(*CITY_LAT_RANGE, size=n_rows)
    longitudes = rng.uniform(*CITY_LON_RANGE, size=n_rows)

    # Skew PM2.5 slightly using a gamma distribution so most readings are
    # moderate with a realistic long tail of high-pollution spikes.
    pm25 = rng.gamma(shape=2.0, scale=15.0, size=n_rows) + PM25_RANGE[0]
    pm25 = np.clip(pm25, *PM25_RANGE)

    df = pd.DataFrame({
        "Timestamp": timestamps,
        "Latitude": latitudes.round(5),
        "Longitude": longitudes.round(5),
        "PM25_ugm3": pm25.round(2),
    })
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)

    df = generate_sensor_data()
    out_path = out_dir / "raw_sensor_data.csv"
    df.to_csv(out_path, index=False)

    print(f"Generated {len(df)} synthetic sensor readings -> {out_path}")
    print(df.head())
