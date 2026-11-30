# first_lake.py - download one satellite image of Tsho Rolpa and measure the lake
#
# Steps:
#   1. Search Microsoft Planetary Computer for a clear Sentinel-2 image of the lake
#   2. Read only the small area around the lake (not the whole 100 km x 100 km tile)
#   3. Detect water with NDWI = (Green - NIR) / (Green + NIR)
#   4. Keep the biggest water body (the lake) and measure its area
#   5. Save a picture: true colour | NDWI | detected lake

import matplotlib.pyplot as plt
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

# ---------- Settings ----------
LAKE_NAME = "Tsho Rolpa"
# Small box around the lake: (min longitude, min latitude, max longitude, max latitude)
BBOX = (86.44, 27.84, 86.51, 27.88)
DATES = "2025-10-01/2025-11-30"  # post-monsoon: clearest skies, lake not frozen yet
NDWI_THRESHOLD = 0.3             # NDWI above this = water
PIXEL_AREA_M2 = 10 * 10          # Sentinel-2 green and NIR bands have 10 m pixels


def find_clearest_image(bbox, dates):
    """Search the catalogue and return the image with the least cloud."""
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,  # adds the free access token
    )
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=dates,
        query={"eo:cloud_cover": {"lt": 20}},
    )
    items = list(search.items())
    if not items:
        raise SystemExit("No clear images found. Try a wider date range.")
    print(f"Found {len(items)} images with less than 20% cloud")
    return min(items, key=lambda item: item.properties["eo:cloud_cover"])


def read_band(item, band, bbox):
    """Read one band, cropped to our small box, as reflectance (0 to ~1)."""
    with rasterio.open(item.assets[band].href) as src:
        # The image uses its own map projection, so convert our lat/lon box into it
        box = transform_bounds("EPSG:4326", src.crs, *bbox)
        data = src.read(1, window=from_bounds(*box, transform=src.transform)).astype("float32")
    # Images processed since 2022 (baseline 04.00+) have +1000 added to every value
    if item.properties.get("s2:processing_baseline", "00.00") >= "04.00":
        data = data - 1000
    return np.clip(data / 10000, 0, 1)


def biggest_water_body(water_mask):
    """Keep only the largest connected patch of water (the lake itself)."""
    labels, count = ndimage.label(water_mask)
    if count == 0:
        return water_mask
    sizes = ndimage.sum(water_mask, labels, range(1, count + 1))
    return labels == (np.argmax(sizes) + 1)


if __name__ == "__main__":
    item = find_clearest_image(BBOX, DATES)
    date = item.datetime.date()
    print(f"Using image from {date} ({item.properties['eo:cloud_cover']:.1f}% cloud)")

    blue = read_band(item, "B02", BBOX)
    green = read_band(item, "B03", BBOX)
    red = read_band(item, "B04", BBOX)
    nir = read_band(item, "B08", BBOX)

    # NDWI: water reflects green light but absorbs near-infrared, so water is high
    ndwi = (green - nir) / (green + nir + 1e-6)
    lake = biggest_water_body(ndwi > NDWI_THRESHOLD)
    area_km2 = lake.sum() * PIXEL_AREA_M2 / 1e6
    print(f"\n{LAKE_NAME} area on {date}: {area_km2:.3f} km²")

    # Picture: true colour | NDWI | detected lake
    rgb = np.clip(np.dstack([red, green, blue]) * 3.5, 0, 1)  # brighten for display
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(rgb)
    axes[0].set_title(f"{LAKE_NAME}, {date}")
    axes[1].imshow(ndwi, cmap="RdBu", vmin=-1, vmax=1)
    axes[1].set_title("NDWI (blue = water)")
    axes[2].imshow(rgb)
    axes[2].imshow(np.ma.masked_where(~lake, lake), cmap="autumn", alpha=0.6)
    axes[2].set_title(f"Detected lake: {area_km2:.3f} km²")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("first_lake.png", dpi=120)
    print("Saved first_lake.png")