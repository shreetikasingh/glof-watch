# run_all_lakes.py - measure all 21 dangerous lakes, every year, and rank their growth
#
# Quality checks: partial images (lake cut off at a tile edge) are skipped, and years
# where the lake looks far smaller than neighbouring years (frozen / snow-covered all
# season) are marked unreliable and left out of the trend.
#
# Outputs (in the results/ folder):
#   all_lakes_areas.csv  - one row per lake per year (with a "reliable" column)
#   growth_ranking.csv   - one row per lake: area change and growth rate
#   growth_ranking.png   - bar chart of growth rates
#   all_lakes_latest.png - every lake's latest detection, to check by eye
#
# The first run downloads a lot of data (can take 30-60+ minutes).
# Everything is cached, so if it stops halfway, just run it again: it continues
# from where it left off, and later runs take only a few minutes.

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lakes import LAKES, coordinates
from satellite import find_clear_images, is_complete, measure, true_colour

YEARS = range(2017, 2027)
IMAGES_PER_YEAR = 4
BOX_HALF_LON = 0.035  # box of about 7 km x 5.5 km around each lake
BOX_HALF_LAT = 0.025
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


def lake_box(lake_id):
    lon, lat = coordinates(lake_id)
    return (lon - BOX_HALF_LON, lat - BOX_HALF_LAT, lon + BOX_HALF_LON, lat + BOX_HALF_LAT)


def measure_lake(lake_id, name):
    """Measure one lake for every year. Keeps the largest area of each season,
    because ice, cloud and shadow can only make a lake look smaller."""
    bbox = lake_box(lake_id)
    rows, latest = [], None
    for year in YEARS:
        items = find_clear_images(bbox, f"{year}-10-01/{year}-11-30", IMAGES_PER_YEAR)
        if not items:
            continue
        measurements = []
        for item in items:
            try:
                if not is_complete(item, bbox, lake_id):
                    continue  # partial image: part of the lake would be cut off
                measurements.append((item, *measure(item, bbox, lake_id)))
            except Exception as e:  # a broken download shouldn't stop the whole run
                print(f"    skipped one {year} image ({type(e).__name__})")
        if not measurements:
            continue
        item, date, area, lake, touches_edge = max(measurements, key=lambda m: m[2])
        if area == 0:
            continue  # every image failed (e.g. lake frozen or under cloud all season)
        rows.append({"lake_id": lake_id, "name": name, "year": year, "image_date": date,
                     "area_km2": round(area, 4), "touches_edge": touches_edge,
                     "_picture": (item, bbox, lake, year, area)})
    mark_reliable(rows)
    reliable = [r for r in rows if r["reliable"]]
    latest = reliable[-1]["_picture"] if reliable else None
    for r in rows:
        del r["_picture"]
    return rows, latest


def mark_reliable(rows, tolerance=0.85):
    """A year is unreliable if its area is far below the neighbouring years (within 2
    years). That happens when every image of the season shows the lake frozen or
    snow-covered: NDWI can't see ice, so the lake looks much smaller than it is."""
    for i, row in enumerate(rows):
        neighbours = [r["area_km2"] for j, r in enumerate(rows)
                      if j != i and abs(r["year"] - row["year"]) <= 2]
        row["reliable"] = not neighbours or row["area_km2"] >= tolerance * float(np.median(neighbours))


def growth(rows):
    """Trend of one lake: straight-line fit of area vs year."""
    years = np.array([r["year"] for r in rows])
    areas = np.array([r["area_km2"] for r in rows])
    slope, _ = np.polyfit(years, areas, 1)  # km² per year
    return {
        "first_year": int(years[0]), "last_year": int(years[-1]),
        "first_area_km2": round(areas[0], 3), "last_area_km2": round(areas[-1], 3),
        "change_pct": round((areas[-1] - areas[0]) / areas[0] * 100, 1),
        "trend_m2_per_year": round(slope * 1e6),
        "trend_pct_per_year": round(slope / areas.mean() * 100, 2),
        "years_measured": len(rows),
        "edge_warning": any(r["touches_edge"] for r in rows),
    }


if __name__ == "__main__":
    all_rows, ranking, thumbnails = [], [], []

    for i, (lake_id, name, basin, rank) in enumerate(LAKES, start=1):
        print(f"[{i}/{len(LAKES)}] {name} ({basin}, rank {rank})...", flush=True)
        rows, latest = measure_lake(lake_id, name)
        all_rows.extend(rows)
        reliable = [r for r in rows if r["reliable"]]
        dropped = [str(r["year"]) for r in rows if not r["reliable"]]
        if dropped:
            print(f"    unreliable years (likely ice/snow): {', '.join(dropped)}")
        if len(reliable) >= 3:
            g = growth(reliable)
            ranking.append({"lake_id": lake_id, "name": name, "basin": basin, "rank": rank, **g})
            warn = "  ⚠️ lake touches box edge" if g["edge_warning"] else ""
            print(f"    {g['first_year']}: {g['first_area_km2']} km² -> {g['last_year']}: "
                  f"{g['last_area_km2']} km²  ({g['trend_pct_per_year']:+.2f}% per year){warn}")
        else:
            print(f"    not enough reliable years ({len(reliable)})")
        if latest:
            thumbnails.append((name, lake_id, *latest))

    # 1. Save all measurements
    with open(RESULTS / "all_lakes_areas.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    # 2. Ranking: fastest-growing first
    ranking.sort(key=lambda r: -r["trend_pct_per_year"])
    with open(RESULTS / "growth_ranking.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ranking[0].keys())
        writer.writeheader()
        writer.writerows(ranking)

    print("\n===== GROWTH RANKING (fastest first) =====")
    for r in ranking:
        print(f"{r['name']:15} {r['trend_pct_per_year']:+6.2f}%/yr  "
              f"{r['first_area_km2']:.3f} -> {r['last_area_km2']:.3f} km²  rank {r['rank']}")

    # 3. Bar chart of growth rates
    names = [r["name"] for r in ranking][::-1]
    rates = [r["trend_pct_per_year"] for r in ranking][::-1]
    plt.figure(figsize=(8, 0.4 * len(names) + 1.5))
    plt.barh(names, rates, color="#1f6feb", height=0.6)
    plt.axvline(0, color="#888888", linewidth=1)
    plt.xlabel("Area growth (% per year, 2017–2026 trend)")
    plt.title("Nepal's potentially dangerous glacial lakes: growth rate")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "growth_ranking.png", dpi=120)

    # 4. Every lake's latest detection, to check by eye
    cols = 6
    rows_n = math.ceil(len(thumbnails) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 3, rows_n * 2.8))
    for ax in np.array(axes).ravel():
        ax.axis("off")
    for ax, (name, lake_id, item, bbox, lake, year, area) in zip(np.array(axes).ravel(), thumbnails):
        try:
            ax.imshow(true_colour(item, bbox, lake_id))
        except Exception:
            ax.text(0.5, 0.5, "image failed to load", ha="center", transform=ax.transAxes)
        ax.imshow(np.ma.masked_where(~lake, lake), cmap="autumn", alpha=0.5)
        ax.set_title(f"{name} {year}\n{area:.3f} km²", fontsize=9)
    plt.tight_layout()
    plt.savefig(RESULTS / "all_lakes_latest.png", dpi=100)

    print(f"\nSaved results to {RESULTS}/")
