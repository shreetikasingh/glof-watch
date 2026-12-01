# get_dem.py - download the elevation map (DEM) of the Rasuwa river corridor
#
# A DEM is a grid where every cell holds the ground height in metres.
# We use the free Copernicus DEM (GLO-30, ~30 m cells) from Planetary Computer.
# It comes in 1° x 1° tiles, so we download the tiles covering our region and
# stitch them together into one file: dem_rasuwa.tif
#
# Then we draw a shaded-relief map with the lakes and main places, to check it.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.merge import merge

from lakes import coordinates

# Region: from the Tibet-side lake down the Bhote Koshi / Trishuli to Galchi
REGION = (84.90, 27.75, 85.80, 28.60)  # (min lon, min lat, max lon, max lat)
DEM_FILE = Path("dem_rasuwa.tif")

# Reference places (approximate coordinates, for orientation only;
# exact village locations will come from OpenStreetMap later)
PLACES = {
    "Rasuwagadhi (border)": (85.376, 28.274),
    "Syabrubesi": (85.347, 28.162),
    "Dhunche": (85.297, 28.110),
    "Langtang village": (85.530, 28.213),
    "Kyanjin Gompa": (85.564, 28.211),
    "Betrawati": (85.183, 27.966),
    "Trishuli Bazar": (85.148, 27.917),
    "Galchi": (84.985, 27.795),
}
LAKES = {
    "Trishuli lake": coordinates("GL085630E28162N"),
    "Kyirong lake (Tibet)": coordinates("GL085494E28508N"),
}


def download_dem():
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    items = list(catalog.search(collections=["cop-dem-glo-30"], bbox=REGION).items())
    print(f"Found {len(items)} DEM tiles, stitching them together (this can take a few minutes)...")
    sources = [rasterio.open(item.assets["data"].href) for item in items]
    mosaic, transform = merge(sources, bounds=REGION)  # only reads the part we need
    profile = sources[0].profile
    profile.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=transform,
                   count=1, driver="GTiff", compress="lzw")
    with rasterio.open(DEM_FILE, "w", **profile) as dst:
        dst.write(mosaic[0], 1)
    for src in sources:
        src.close()


def hillshade(dem, cell_x_m, cell_y_m):
    """Shaded relief: mountains lit from the north-west, so the terrain is easy to read."""
    dy, dx = np.gradient(dem, cell_y_m, cell_x_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    sun_azimuth, sun_altitude = np.radians(315), np.radians(45)
    shade = (np.sin(sun_altitude) * np.cos(slope)
             + np.cos(sun_altitude) * np.sin(slope) * np.cos(sun_azimuth - aspect))
    return np.clip(shade, 0, 1)


if __name__ == "__main__":
    if not DEM_FILE.exists():
        download_dem()
    with rasterio.open(DEM_FILE) as src:
        dem = src.read(1).astype("float32")
        transform = src.transform
    print(f"DEM: {dem.shape[1]} x {dem.shape[0]} cells, "
          f"height {np.nanmin(dem):.0f} m to {np.nanmax(dem):.0f} m")

    # Cells are in degrees; convert their size to metres for the shading
    mid_lat = (REGION[1] + REGION[3]) / 2
    cell_x_m = transform.a * 111_320 * np.cos(np.radians(mid_lat))
    cell_y_m = -transform.e * 110_540

    extent = (REGION[0], REGION[2], REGION[1], REGION[3])
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(hillshade(dem, cell_x_m, cell_y_m), cmap="gray", extent=extent)
    terrain = ax.imshow(dem, cmap="terrain", alpha=0.45, extent=extent)
    fig.colorbar(terrain, ax=ax, shrink=0.6, label="Elevation (m)")
    for name, (lon, lat) in PLACES.items():
        ax.plot(lon, lat, "o", color="black", markersize=4)
        ax.annotate(name, (lon, lat), xytext=(4, 4), textcoords="offset points", fontsize=8)
    for name, (lon, lat) in LAKES.items():
        ax.plot(lon, lat, "^", color="#1f6feb", markersize=9)
        ax.annotate(name, (lon, lat), xytext=(5, -10), textcoords="offset points",
                    fontsize=8, color="#1f6feb")
    ax.set_title("Rasuwa river corridor: elevation (Copernicus DEM, 30 m)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig("rasuwa_dem.png", dpi=120)
    print("Saved dem_rasuwa.tif and rasuwa_dem.png")
