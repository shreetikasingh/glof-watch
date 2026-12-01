# prepare_app_data.py - turn the big local files into small files the website can load
#
# The website can't use dem_rasuwa.tif / hand.tif / osm_rasuwa.json directly: they are
# too big for GitHub and need heavy libraries. This script makes small versions:
#
#   app_data/zones_overlay.png    red/yellow flood zones as a see-through picture for the map
#   app_data/zones_bounds.json    where on Earth that picture goes
#   app_data/places.csv           villages, lodges, schools, health posts, bridges + their zone
#   app_data/exposed_trails.geojson  only the trail/road pieces inside HIGH or MODERATE zones
#   app_data/sources.json         where floods can start (lakes + the Tibet border)
#
# Run after flood_paths.py and exposure.py.

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from exposure import OSM_FILE, HandMap, category, segment_km, zone_of
from flood_paths import SOURCES

OUT = Path("app_data")
COLOURS = {2: (209, 36, 47, 210),    # HIGH: red
           1: (242, 177, 52, 190)}   # MODERATE: yellow


def mercator_y(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def zones_overlay():
    """Web maps use the Mercator projection, so stretch the rows to match it -
    otherwise the zones would sit up to ~200 m away from the real river."""
    with rasterio.open("flood_zones.tif") as src:
        zones = src.read(1)
        west, south, east, north = src.bounds
    height, width = zones.shape

    # For every row of the output picture, find which latitude it shows, then which input row that is
    y = np.linspace(mercator_y(north), mercator_y(south), height)
    lat = np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)
    source_rows = np.clip(((north - lat) / (north - south) * height).astype(int), 0, height - 1)
    zones = zones[source_rows]

    rgba = np.zeros((height, width, 4), dtype="uint8")
    for value, colour in COLOURS.items():
        rgba[zones == value] = colour
    Image.fromarray(rgba, "RGBA").save(OUT / "zones_overlay.png", optimize=True)
    (OUT / "zones_bounds.json").write_text(json.dumps([[south, west], [north, east]]))


def places():
    """Keep everything in a HIGH/MODERATE zone, plus every named place (for the search box)."""
    rows = list(csv.DictReader(open("exposure_places.csv", encoding="utf-8")))
    keep = [r for r in rows if r["zone"] in ("HIGH", "MODERATE") or r["name"]]
    keep = [r for r in keep if r["zone"] != "not near a flood path" or r["category"] == "settlement"]
    with open(OUT / "places.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(keep)
    return len(keep)


def exposed_trails():
    """Cut every trail into runs of consecutive segments that share the same zone,
    and keep only the HIGH / MODERATE runs."""
    hand_map = HandMap()
    elements = json.loads(OSM_FILE.read_text(encoding="utf-8"))["elements"]
    features = []
    for el in elements:
        tags = el.get("tags", {})
        if category(tags) != "trail":
            continue
        coords = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        run, run_zone, run_km = [], None, 0.0
        for a, b in zip(coords, coords[1:]):
            z = zone_of(hand_map.lowest_near((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            z = z if z in ("HIGH", "MODERATE") else None
            if z != run_zone and run:
                if run_zone:
                    features.append((run, run_zone, run_km, tags))
                run, run_km = [], 0.0
            if z:
                if not run:
                    run = [a]
                run.append(b)
                run_km += segment_km(a, b)
            run_zone = z
        if run and run_zone:
            features.append((run, run_zone, run_km, tags))

    geojson = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "geometry": {"type": "LineString", "coordinates": [[round(x, 5), round(y, 5)] for x, y in run]},
         "properties": {"name": tags.get("name:en") or tags.get("name") or "(unnamed)",
                        "type": tags.get("highway", ""), "zone": zone, "km": round(km, 2)}}
        for run, zone, km, tags in features]}
    (OUT / "exposed_trails.geojson").write_text(json.dumps(geojson))
    return len(features)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    zones_overlay()
    print("Saved zones overlay")
    print(f"Saved {places()} places")
    print(f"Saved {exposed_trails()} exposed trail pieces")
    (OUT / "sources.json").write_text(json.dumps({name: list(lonlat) for name, lonlat in SOURCES.items()}))
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:24} {f.stat().st_size / 1024:8.0f} KB")
