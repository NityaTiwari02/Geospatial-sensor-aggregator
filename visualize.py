"""
visualize.py
------------
Optional extension: plots sensor readings colored by zone, with zone
boundaries drawn as rectangles, and average PM2.5 per zone annotated.
This is a static matplotlib alternative to an interactive folium map
(folium was unavailable in this offline environment).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

BASE_DIR = Path(__file__).parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw_sensor_data.csv"
ZONES_PATH = BASE_DIR / "zones.json"
SUMMARY_PATH = BASE_DIR / "data" / "zone_summary.csv"
OUTPUT_PATH = BASE_DIR / "zone_map.png"


def main():
    df = pd.read_csv(RAW_DATA_PATH)
    with open(ZONES_PATH) as f:
        zones = json.load(f)["zones"]
    summary = pd.read_csv(SUMMARY_PATH)

    # Re-derive Zone_ID for plotting colors (keeps this script standalone)
    from main import assign_zone
    df = assign_zone(df, zones)

    fig, ax = plt.subplots(figsize=(9, 8))

    cmap = plt.get_cmap("tab10")
    for zone in zones:
        zid = zone["zone_id"]
        color = cmap(zid % 10)

        # Draw zone boundary
        rect = Rectangle(
            (zone["lon_min"], zone["lat_min"]),
            zone["lon_max"] - zone["lon_min"],
            zone["lat_max"] - zone["lat_min"],
            linewidth=1.5, edgecolor=color, facecolor=color, alpha=0.08,
        )
        ax.add_patch(rect)

        # Scatter points belonging to this zone
        pts = df[df["Zone_ID"] == zid]
        ax.scatter(pts["Longitude"], pts["Latitude"], s=14, color=color,
                   label=f"{zone['name']}", alpha=0.75)

        # Annotate average PM2.5 at the zone's center
        row = summary[summary["Zone_ID"] == zid]
        if not row.empty:
            avg_val = row["avg_PM25"].values[0]
            cx = (zone["lon_min"] + zone["lon_max"]) / 2
            cy = (zone["lat_min"] + zone["lat_max"]) / 2
            ax.text(cx, cy, f"Avg PM2.5:\n{avg_val}", ha="center", va="center",
                   fontsize=9, fontweight="bold",
                   bbox=dict(boxstyle="round", fc="white", ec=color, alpha=0.9))

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Municipal Sensor Readings by Zone — Raipur, Chhattisgarh (avg PM2.5 per zone)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=150)
    print(f"Saved zone map -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
