# flood_paths.py - where would a flood travel, and which land along the way is low enough to be hit?
#
# 1. Prepare the DEM so water can always flow downhill (fill small pits and flat areas)
# 2. Flow direction: for every cell, which of its 8 neighbours does water flow to?
# 3. Flood paths: follow the flow directions downstream from each danger source
# 4. HAND = "Height Above Nearest Drainage": for every cell, how many metres it sits
#    above the flood path it drains to. Low HAND = close to river level = exposed.
# 5. Zones:   HAND < 10 m  -> HIGH exposure,   10-25 m -> MODERATE
#
# This is a simple terrain-based estimate, NOT a hydraulic flood model: real surges
# depend on volume, debris and valley shape (big GLOFs can rise higher than 25 m).

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from pysheds.grid import Grid
from pysheds.view import Raster

from get_dem import DEM_FILE, LAKES, PLACES, REGION, hillshade

# pysheds still uses np.in1d, which newer NumPy versions removed (it was renamed np.isin)
if not hasattr(np, "in1d"):
    np.in1d = np.isin

HIGH_M, MODERATE_M = 10, 25
DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)  # N, NE, E, SE, S, SW, W, NW
STEP = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1),
        4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}

# Where floods can start. The border point covers ANY flood coming from Tibet,
# like the ice-rock avalanche of August 2026, which didn't come from a listed lake.
SOURCES = {**LAKES, "Border: any flood from Tibet": PLACES["Rasuwagadhi (border)"]}


def trace_downstream(fdir, row, col):
    """Follow the flow directions from one cell until we leave the map."""
    height, width = fdir.shape
    path, seen = [], set()
    while 0 <= row < height and 0 <= col < width and (row, col) not in seen:
        seen.add((row, col))
        path.append((row, col))
        direction = int(fdir[row, col])
        if direction not in STEP:
            break
        dr, dc = STEP[direction]
        row, col = row + dr, col + dc
    return path


def path_length_km(path, cell_x_m, cell_y_m):
    steps = np.diff(np.array(path), axis=0)
    return float(np.hypot(steps[:, 0] * cell_y_m, steps[:, 1] * cell_x_m).sum() / 1000)


def zone_name(hand):
    if np.isnan(hand):
        return "not on a flood path"
    if hand < HIGH_M:
        return "HIGH"
    if hand < MODERATE_M:
        return "MODERATE"
    return "low"


if __name__ == "__main__":
    # 1. Prepare the DEM
    print("Preparing the elevation map (filling pits and flats)...")
    grid = Grid.from_raster(str(DEM_FILE))
    dem = grid.read_raster(str(DEM_FILE))
    conditioned = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))

    # 2. Flow direction
    print("Computing flow directions...")
    fdir = grid.flowdir(conditioned, dirmap=DIRMAP)
    fdir_array = np.asarray(fdir)

    mid_lat = (REGION[1] + REGION[3]) / 2
    cell_x_m = grid.affine.a * 111_320 * np.cos(np.radians(mid_lat))
    cell_y_m = -grid.affine.e * 110_540

    # 3. Flood paths from every source
    on_path = np.zeros(fdir_array.shape, dtype=bool)
    paths = {}
    for name, (lon, lat) in SOURCES.items():
        col, row = grid.nearest_cell(lon, lat)
        path = trace_downstream(fdir_array, row, col)
        paths[name] = path
        for r, c in path:
            on_path[r, c] = True
        print(f"  {name}: flood path {path_length_km(path, cell_x_m, cell_y_m):.0f} km until it leaves the map")

    # 4. Height above the flood paths
    print("Computing height above the flood paths (HAND)...")
    mask = Raster(on_path, viewfinder=dem.viewfinder)
    hand = np.asarray(grid.compute_hand(fdir, conditioned, mask, dirmap=DIRMAP, nodata_out=-1.0),
                      dtype="float32")
    hand[hand < 0] = np.nan  # -1 = this cell does not drain into any flood path

    # 5. Exposure zones: 2 = high, 1 = moderate, 0 = none
    zones = np.zeros(hand.shape, dtype="uint8")
    zones[hand < MODERATE_M] = 1
    zones[hand < HIGH_M] = 2
    with rasterio.open(DEM_FILE) as src:
        profile = src.profile
    profile.update(dtype="uint8", nodata=0, compress="lzw")
    with rasterio.open("flood_zones.tif", "w", **profile) as dst:
        dst.write(zones, 1)
    # Also save the HAND heights themselves (used by exposure.py)
    profile.update(dtype="float32", nodata=-1)
    with rasterio.open("hand.tif", "w", **profile) as dst:
        dst.write(np.nan_to_num(hand, nan=-1).astype("float32"), 1)

    # Check each place. Its coordinates are approximate, so we take the LOWEST
    # point within ~150 m around it (the part of the village nearest the river).
    print("\nExposure of reference places (approximate locations):")
    for name, (lon, lat) in PLACES.items():
        col, row = grid.nearest_cell(lon, lat)
        window = hand[max(row - 5, 0):row + 6, max(col - 5, 0):col + 6]
        lowest = np.nanmin(window) if np.isfinite(window).any() else np.nan
        detail = "" if np.isnan(lowest) else f" (lowest nearby ground ~{lowest:.0f} m above the river)"
        print(f"  {name:22} {zone_name(lowest)}{detail}")

    # Map
    with rasterio.open(DEM_FILE) as src:
        dem_array = src.read(1).astype("float32")
    extent = (REGION[0], REGION[2], REGION[1], REGION[3])
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(hillshade(dem_array, cell_x_m, cell_y_m), cmap="gray", extent=extent)
    zone_colours = ListedColormap(["#00000000", "#f2b134", "#d1242f"])
    ax.imshow(np.ma.masked_where(zones == 0, zones), cmap=zone_colours, vmin=0, vmax=2,
              extent=extent, alpha=0.75, interpolation="nearest")
    lon0, lat0 = grid.affine.c, grid.affine.f
    for name, path in paths.items():
        rows, cols = np.array(path).T
        ax.plot(lon0 + (cols + 0.5) * grid.affine.a, lat0 + (rows + 0.5) * grid.affine.e,
                color="#1f6feb", linewidth=1)
    for name, (lon, lat) in PLACES.items():
        ax.plot(lon, lat, "o", color="black", markersize=4)
        ax.annotate(name, (lon, lat), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_title(f"Rasuwa: land along flood paths  (red: < {HIGH_M} m above river, "
                 f"yellow: {HIGH_M}-{MODERATE_M} m)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig("rasuwa_flood_zones.png", dpi=130)
    print("\nSaved flood_zones.tif, hand.tif and rasuwa_flood_zones.png")