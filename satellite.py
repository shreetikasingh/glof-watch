# satellite.py - everything about getting and measuring Sentinel-2 images
#
# Same method as first_lake.py, with three upgrades for running many lakes:
#   * CACHE: every downloaded band is saved to disk, so re-runs are almost instant
#   * one image per date (the same satellite pass is often stored in 2 overlapping tiles)
#   * the lake is the water body nearest the lake's coordinates (not just the biggest,
#     because a box can contain several lakes)

import time
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

NDWI_THRESHOLD = 0.3
PIXEL_AREA_M2 = 10 * 10
MAX_DISTANCE_PX = 100  # if no water within 1 km of the lake's coordinates, the image failed

_catalog = None


def catalog():
    """Open the catalogue once and reuse it."""
    global _catalog
    if _catalog is None:
        _catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )
    return _catalog


def find_clear_images(bbox, dates, how_many, max_cloud=20):
    """Up to `how_many` images, clearest first, at most one per date."""
    search = catalog().search(
        collections=["sentinel-2-l2a"], bbox=bbox, datetime=dates,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = sorted(search.items(), key=lambda item: item.properties["eo:cloud_cover"])
    one_per_date, seen = [], set()
    for item in items:
        date = item.datetime.date()
        if date not in seen:
            seen.add(date)
            one_per_date.append(item)
    return one_per_date[:how_many]


def read_band(item, band, bbox, cache_name):
    """Read one band cropped to `bbox` as reflectance (0..1), using the disk cache."""
    path = CACHE_DIR / f"{cache_name}_{item.id}_{band}.npy"
    if path.exists():
        return np.load(path)

    # Downloads over the internet sometimes fail halfway, so try up to 3 times
    for attempt in range(1, 4):
        try:
            with rasterio.open(item.assets[band].href) as src:
                box = transform_bounds("EPSG:4326", src.crs, *bbox)
                data = src.read(1, window=from_bounds(*box, transform=src.transform)).astype("float32")
            break
        except RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(5 * attempt)
    if item.properties.get("s2:processing_baseline", "00.00") >= "04.00":
        data = data - 1000
    data = np.clip(data / 10000, 0, 1)
    np.save(path, data)
    return data


def lake_near_centre(water):
    """Return the water body closest to the centre of the box (where the lake is)."""
    labels, count = ndimage.label(water)
    if count == 0:
        return np.zeros_like(water)
    ys, xs = np.nonzero(labels)
    cy, cx = (water.shape[0] - 1) / 2, (water.shape[1] - 1) / 2
    distances = np.hypot(ys - cy, xs - cx)
    nearest = np.argmin(distances)
    if distances[nearest] > MAX_DISTANCE_PX:
        return np.zeros_like(water)
    return labels == labels[ys[nearest], xs[nearest]]


def expected_pixels(bbox):
    """Roughly how many 10 m pixels a FULL image of this box should have."""
    min_lon, min_lat, max_lon, max_lat = bbox
    width_m = (max_lon - min_lon) * 111_320 * np.cos(np.radians((min_lat + max_lat) / 2))
    height_m = (max_lat - min_lat) * 110_540
    return width_m * height_m / PIXEL_AREA_M2


def is_complete(item, bbox, cache_name):
    """False if the image only covers part of the box: the box sits on the edge of a
    satellite tile or of the satellite's path, so part of the lake would be cut off."""
    green = read_band(item, "B03", bbox, cache_name)
    big_enough = green.size >= 0.95 * expected_pixels(bbox)
    no_holes = (green > 0).mean() >= 0.99  # missing data is stored as 0
    return big_enough and no_holes


def measure(item, bbox, cache_name):
    """Measure the lake in one image.
    Returns (date, area_km2, lake_mask, touches_edge)."""
    green = read_band(item, "B03", bbox, cache_name)
    nir = read_band(item, "B08", bbox, cache_name)
    ndwi = (green - nir) / (green + nir + 1e-6)
    lake = lake_near_centre(ndwi > NDWI_THRESHOLD)
    area = lake.sum() * PIXEL_AREA_M2 / 1e6
    # If the lake touches the edge of our box, part of it may be cut off
    touches_edge = bool(lake[0, :].any() or lake[-1, :].any() or lake[:, 0].any() or lake[:, -1].any())
    return item.datetime.date(), area, lake, touches_edge


def true_colour(item, bbox, cache_name):
    """RGB picture of the box, brightened for display."""
    bands = [read_band(item, b, bbox, cache_name) for b in ("B04", "B03", "B02")]
    return np.clip(np.dstack(bands) * 3.5, 0, 1)
