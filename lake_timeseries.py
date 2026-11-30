# lake_timeseries.py - measure Tsho Rolpa every year and see how it changes
#
# For each year we measure the 5 clearest post-monsoon images (Oct-Nov), keep the
# largest lake area (ice and cloud only make lakes look smaller), and then:
#   * save the areas to a CSV file
#   * plot area vs year with a trend line
#   * save a grid of all years so we can check every detection by eye

import csv
import math

import matplotlib.pyplot as plt
import numpy as np
import planetary_computer
import pystac_client

# Reuse the functions we already wrote and tested
from first_lake import (
    BBOX, LAKE_NAME, NDWI_THRESHOLD, PIXEL_AREA_M2,
    biggest_water_body, read_band,
)

YEARS = range(2017, 2027)  # 2017 ... 2026
IMAGES_PER_YEAR = 5        # measure the 5 clearest images of each season


def find_clear_images(bbox, dates, how_many):
    """Return up to `how_many` images, clearest first."""
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=["sentinel-2-l2a"], bbox=bbox, datetime=dates,
        query={"eo:cloud_cover": {"lt": 20}},
    )
    items = sorted(search.items(), key=lambda item: item.properties["eo:cloud_cover"])
    return items[:how_many]


def measure_image(item):
    """Measure the lake in one image. Returns (date, area_km2, rgb, lake_mask)."""
    blue, green, red, nir = (read_band(item, b, BBOX) for b in ("B02", "B03", "B04", "B08"))
    ndwi = (green - nir) / (green + nir + 1e-6)
    lake = biggest_water_body(ndwi > NDWI_THRESHOLD)
    area = lake.sum() * PIXEL_AREA_M2 / 1e6
    rgb = np.clip(np.dstack([red, green, blue]) * 3.5, 0, 1)
    return item.datetime.date(), area, rgb, lake


def measure_year(year):
    """Measure several clear images from one season and keep the LARGEST area.

    Ice, cloud and shadow can only HIDE water (making the lake look smaller), they
    almost never create fake water. So the biggest measurement of the season is the
    most trustworthy one."""
    items = find_clear_images(BBOX, f"{year}-10-01/{year}-11-30", IMAGES_PER_YEAR)
    if not items:
        print(f"{year}: no clear image, skipping")
        return None

    measurements = [measure_image(item) for item in items]
    best = max(measurements, key=lambda m: m[1])
    all_areas = ", ".join(f"{d.strftime('%b %d')}: {a:.3f}" for d, a, _, _ in sorted(measurements, key=lambda m: m[0]))
    print(f"{year}: {best[1]:.3f} km² (best of {len(measurements)} images -> {all_areas})")
    return best


if __name__ == "__main__":
    results = []
    for year in YEARS:
        measured = measure_year(year)
        if measured:
            results.append((year, *measured))

    if len(results) < 2:
        raise SystemExit("Need at least 2 years of data to see a trend.")

    # 1. Save the numbers
    with open("tsho_rolpa_areas.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "image_date", "area_km2"])
        for year, date, area, _, _ in results:
            writer.writerow([year, date, round(area, 4)])

    # 2. Trend: fit a straight line (area = slope * year + intercept)
    years = np.array([r[0] for r in results])
    areas = np.array([r[2] for r in results])
    slope, intercept = np.polyfit(years, areas, 1)
    first, last = results[0], results[-1]
    change = (last[2] - first[2]) / first[2] * 100
    print(f"\nTrend: {slope * 1e6:+,.0f} m² per year")
    print(f"{first[0]} -> {last[0]}: {first[2]:.3f} -> {last[2]:.3f} km² ({change:+.1f}%)")

    # 3. Chart
    plt.figure(figsize=(8, 4))
    plt.plot(years, areas, "o-", color="#1f6feb", linewidth=2, markersize=7, label="Measured area")
    plt.errorbar(years, areas, yerr=0.04, fmt="o-", color="#1f6feb", linewidth=2,   markersize=7, capsize=4, label="Measured area (±0.04 km²)")
    plt.title(f"{LAKE_NAME}: lake area from Sentinel-2 (Oct–Nov each year)")
    plt.xlabel("Year")
    plt.ylabel("Area (km²)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("tsho_rolpa_trend.png", dpi=120)

    # 4. Grid of every year, to check each detection by eye
    cols = 5
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.6))
    for ax in np.array(axes).ravel():
        ax.axis("off")
    for ax, (year, date, area, rgb, lake) in zip(np.array(axes).ravel(), results):
        ax.imshow(rgb)
        ax.imshow(np.ma.masked_where(~lake, lake), cmap="autumn", alpha=0.5)
        ax.set_title(f"{year}: {area:.3f} km²", fontsize=10)
    plt.tight_layout()
    plt.savefig("tsho_rolpa_years.png", dpi=110)

    print("\nSaved tsho_rolpa_areas.csv, tsho_rolpa_trend.png and tsho_rolpa_years.png")
