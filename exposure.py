# exposure.py - which real villages, lodges, schools, bridges and trails are exposed?
#
# 1. Download real map data for Rasuwa from OpenStreetMap (free, via the Overpass API)
# 2. For every feature, look up how high it sits above the flood path (hand.tif)
# 3. Label it HIGH (< 10 m), MODERATE (10-25 m) or low, and save tables + a map
#
# Run flood_paths.py first (it creates hand.tif).

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests

from get_dem import REGION
from flood_paths import HIGH_M, MODERATE_M

OSM_FILE = Path("osm_rasuwa.json")
# Several public Overpass servers: if one refuses or is busy, try the next
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
# Overpass servers reject anonymous scripts (error 406), so say who we are
HEADERS = {"User-Agent": "glof-watch/1.0 (student flood-awareness project, github.com/shreetikasingh/glof-watch)",
           "Accept": "application/json"}
SEARCH_RADIUS_CELLS = 1  # also look 1 cell (~30 m) around each point: map positions aren't perfect


def download_osm():
    """Ask OpenStreetMap for everything we care about inside our region."""
    w, s, e, n = REGION
    box = f"{s},{w},{n},{e}"
    query = f"""
    [out:json][timeout:180];
    (
      node["place"~"^(town|village|hamlet|isolated_dwelling|locality)$"]({box});
      node["tourism"~"^(guest_house|hotel|hostel|alpine_hut|camp_site)$"]({box});
      way["tourism"~"^(guest_house|hotel|hostel|alpine_hut)$"]({box});
      node["amenity"~"^(school|hospital|clinic|doctors)$"]({box});
      way["amenity"~"^(school|hospital|clinic)$"]({box});
      way["highway"~"^(path|footway|track)$"]({box});
      way["bridge"="yes"]({box});
    );
    out geom;
    """
    for url in OVERPASS_URLS:
        print(f"Downloading OpenStreetMap data from {url} (can take a minute)...")
        try:
            response = requests.post(url, data={"data": query}, headers=HEADERS, timeout=240)
            response.raise_for_status()
            json.loads(response.text)  # make sure we really got JSON, not an error page
        except (requests.RequestException, ValueError) as error:
            print(f"  failed: {error}")
            continue
        OSM_FILE.write_text(response.text, encoding="utf-8")
        return
    raise SystemExit("All Overpass servers failed. Wait a few minutes and run again.")


def category(tags):
    if "place" in tags:
        return "settlement"
    if "tourism" in tags:
        return "lodge / hotel"
    if tags.get("amenity") == "school":
        return "school"
    if "amenity" in tags:
        return "health facility"
    if tags.get("bridge") == "yes":
        return "bridge"
    return "trail"


def zone_of(hand):
    if np.isnan(hand):
        return "not near a flood path"
    if hand < HIGH_M:
        return "HIGH"
    if hand < MODERATE_M:
        return "MODERATE"
    return "low"


class HandMap:
    """Look up height-above-flood-path for any longitude/latitude."""

    def __init__(self, path="hand.tif"):
        with rasterio.open(path) as src:
            self.hand = src.read(1).astype("float32")
            self.src_index = src.index
        self.hand[self.hand < 0] = np.nan

    def lowest_near(self, lon, lat):
        row, col = self.src_index(lon, lat)
        r = SEARCH_RADIUS_CELLS
        window = self.hand[max(row - r, 0):row + r + 1, max(col - r, 0):col + r + 1]
        return float(np.nanmin(window)) if np.isfinite(window).any() else np.nan


def segment_km(a, b):
    """Approximate length of a short segment between two (lon, lat) points."""
    dx = (b[0] - a[0]) * 111.32 * np.cos(np.radians((a[1] + b[1]) / 2))
    dy = (b[1] - a[1]) * 110.54
    return float(np.hypot(dx, dy))


if __name__ == "__main__":
    if not OSM_FILE.exists():
        download_osm()
    elements = json.loads(OSM_FILE.read_text(encoding="utf-8"))["elements"]
    hand_map = HandMap()

    points, trails = [], []
    for el in elements:
        tags = el.get("tags", {})
        kind = category(tags)
        name = tags.get("name:en") or tags.get("name") or ""

        if kind == "trail":
            coords = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
            if len(coords) < 2:
                continue
            km = {"HIGH": 0.0, "MODERATE": 0.0}
            total = 0.0
            for a, b in zip(coords, coords[1:]):
                length = segment_km(a, b)
                total += length
                z = zone_of(hand_map.lowest_near((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
                if z in km:
                    km[z] += length
            trails.append({"osm_id": el["id"], "name": name, "type": tags.get("highway", ""),
                           "length_km": round(total, 2), "km_high": round(km["HIGH"], 2),
                           "km_moderate": round(km["MODERATE"], 2), "coords": coords})
            continue

        # Points: nodes have lat/lon; for areas (ways) use the middle of their outline
        if el["type"] == "node":
            lon, lat = el["lon"], el["lat"]
        else:
            geom = el.get("geometry", [])
            if not geom:
                continue
            lon = float(np.mean([p["lon"] for p in geom]))
            lat = float(np.mean([p["lat"] for p in geom]))
        h = hand_map.lowest_near(lon, lat)
        points.append({"osm_id": el["id"], "name": name, "category": kind, "lon": round(lon, 5),
                       "lat": round(lat, 5), "height_above_river_m": None if np.isnan(h) else round(h, 1),
                       "zone": zone_of(h)})

    # Save tables
    with open("exposure_places.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=points[0].keys())
        writer.writeheader()
        writer.writerows(points)
    with open("exposure_trails.csv", "w", newline="", encoding="utf-8") as f:
        fields = [k for k in trails[0] if k != "coords"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trails)

    # Summary
    print(f"\nFound {len(points)} places/buildings/bridges and {len(trails)} trail segments\n")
    for cat in sorted({p["category"] for p in points}):
        group = [p for p in points if p["category"] == cat]
        high = sum(p["zone"] == "HIGH" for p in group)
        moderate = sum(p["zone"] == "MODERATE" for p in group)
        print(f"  {cat:16} {len(group):4} total   {high:4} HIGH   {moderate:4} MODERATE")
    trail_km = sum(t["length_km"] for t in trails)
    print(f"  {'trails':16} {trail_km:6.0f} km total   {sum(t['km_high'] for t in trails):5.1f} km HIGH   "
          f"{sum(t['km_moderate'] for t in trails):5.1f} km MODERATE")

    print("\nNamed settlements in the HIGH zone:")
    for p in sorted((p for p in points if p["category"] == "settlement" and p["zone"] == "HIGH" and p["name"]),
                    key=lambda p: -p["lat"]):
        print(f"  {p['name']:25} {p['height_above_river_m']:5.1f} m above the river")

    print("\nValidation: places known to be damaged in the August 2026 flood")
    for target in ("Galchi",):
        found = [p for p in points if target.lower() in p["name"].lower()]
        for p in found:
            print(f"  {p['name']:25} -> {p['zone']} ({p['height_above_river_m']} m)")
        if not found:
            print(f"  {target}: not found in OpenStreetMap data")

    # Map
    with rasterio.open("flood_zones.tif") as src:
        zones = src.read(1)
    extent = (REGION[0], REGION[2], REGION[1], REGION[3])
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(np.ma.masked_where(zones == 0, zones), cmap="autumn_r", extent=extent,
              interpolation="nearest", alpha=0.6)
    for t in trails:
        lons, lats = zip(*t["coords"])
        ax.plot(lons, lats, color="#8c8c8c", linewidth=0.4)
    colour = {"HIGH": "#d1242f", "MODERATE": "#f2b134"}
    for p in points:
        c = colour.get(p["zone"], "#2b8a3e")
        ax.plot(p["lon"], p["lat"], "o", color=c, markersize=3 if p["category"] != "settlement" else 4)
    ax.set_xlim(REGION[0], REGION[2])
    ax.set_ylim(REGION[1], REGION[3])
    ax.set_title("Rasuwa: exposure of places along flood paths (red HIGH, yellow MODERATE, green low)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig("rasuwa_exposure.png", dpi=130)
    print("\nSaved exposure_places.csv, exposure_trails.csv and rasuwa_exposure.png")
