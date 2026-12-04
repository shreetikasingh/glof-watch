# build_dataset.py - training data for the U-Net, with no hand-labelling
#
# The idea (label transfer): a glacial lake doesn't move between October and March,
# it only freezes. So for every lake and every reliable year:
#   * LABEL  = the water mask from that year's clear autumn image (NDWI works well there)
#   * INPUTS = every other cloud-free image from the same winter (Oct - Mar), when the
#              lake is often frozen or snow-covered and NDWI fails
# The U-Net learns: "given this (maybe frozen) image, draw where the lake really is".
#
# For each pair we also save NDWI's own answer, so later we can compare U-Net vs NDWI.
#
# Output: dataset/<lake_id>_<date>.npz   (image 384x384x5, label, NDWI answer, details)
#         dataset/index.csv              one row per example
#         dataset/hardest_examples.png   where NDWI fails worst
#
# Test on one lake first:   python build_dataset.py "Imja Tsho"
# Then all lakes:           python build_dataset.py
# Everything is cached: if it stops, run it again and it continues.

import csv
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

from lakes import LAKES
from run_all_lakes import lake_box
from satellite import CACHE_DIR, NDWI_THRESHOLD, find_clear_images, is_complete, lake_near_centre, read_band

OUT = Path("dataset")
BANDS = ["B02", "B03", "B04", "B08", "B11"]  # blue, green, red, near-infrared, short-wave infrared
CROP = 384                  # 384 x 384 pixels = 3.84 km square around the lake
INPUTS_PER_YEAR = 6         # winter images per lake per year (plus the label image itself)
CLOUD_CLASSES = [3, 8, 9, 10]  # SCL classes: cloud shadow, cloud (medium, high), thin cirrus
MAX_CLOUD = 0.05            # skip an image if more than 5% of the lake area is cloud or shadow
CLOUD_BORDER_PX = 30        # ...counting the lake plus a 300 m border (mountain shadows further away don't matter)
MIN_WATER_PX = 20           # ignore tiny water specks (< 0.002 km²)
WORKERS = 6                 # downloads in parallel

skipped = Counter()         # why images were left out (printed at the end)
_lock = threading.Lock()


def skip(reason):
    with _lock:
        skipped[reason] += 1


def read_raw(item, band, bbox, cache_name):
    """Like read_band, but keeps the raw numbers. Needed for SCL, where the
    numbers are class codes (8 = cloud, 6 = water...), not brightness."""
    path = CACHE_DIR / f"{cache_name}_{item.id}_{band}_raw.npy"
    if path.exists():
        return np.load(path)
    for attempt in range(1, 4):
        try:
            with rasterio.open(item.assets[band].href) as src:
                box = transform_bounds("EPSG:4326", src.crs, *bbox)
                data = src.read(1, window=from_bounds(*box, transform=src.transform))
            break
        except RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(5 * attempt)
    np.save(path, data)
    return data


def fit(array, shape):
    """Make a band exactly `shape`: 20 m bands are doubled to 10 m, and
    windows from different images can differ by a pixel, so cut or pad the edge."""
    if array.shape[0] * 1.5 < shape[0]:  # it's a 20 m band
        array = np.repeat(np.repeat(array, 2, axis=0), 2, axis=1)
    array = array[:shape[0], :shape[1]]
    pad = ((0, shape[0] - array.shape[0]), (0, shape[1] - array.shape[1]))
    return np.pad(array, pad, mode="edge")


def water_mask(green, nir):
    """NDWI water, with tiny specks removed."""
    water = (green - nir) / (green + nir + 1e-6) > NDWI_THRESHOLD
    labels, count = ndimage.label(water)
    if count:
        sizes = ndimage.sum(water, labels, range(1, count + 1))
        water = np.isin(labels, np.nonzero(sizes >= MIN_WATER_PX)[0] + 1)
    return water


def crop_window(lake, shape):
    """A CROP x CROP window centred on the lake, kept inside the image."""
    ys, xs = np.nonzero(lake)
    cy, cx = int(ys.mean()), int(xs.mean())
    top = int(np.clip(cy - CROP // 2, 0, max(shape[0] - CROP, 0)))
    left = int(np.clip(cx - CROP // 2, 0, max(shape[1] - CROP, 0)))
    return slice(top, top + CROP), slice(left, left + CROP)


def projection(item):
    """Which map projection (UTM zone) the image uses. Images from different zones
    don't line up pixel for pixel, so we only pair images from the same zone."""
    return item.properties.get("proj:epsg") or item.properties.get("proj:code")


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def reliable_label_dates():
    """(lake_id, year) -> date of the clear autumn image, only for reliable years."""
    dates = {}
    with open("results/all_lakes_areas.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["reliable"] == "True":
                dates[(row["lake_id"], int(row["year"]))] = row["image_date"]
    return dates


def build_one(lake_id, name, year, label_date):
    """All examples for one lake in one winter. Returns a list of index rows."""
    bbox = lake_box(lake_id)

    # 1. The label: the same clear autumn image run_all_lakes.py picked
    autumn = find_clear_images(bbox, f"{year}-10-01/{year}-11-30", 4)
    label_item = next((i for i in autumn if str(i.datetime.date()) == label_date), None)
    if label_item is None:
        skip("autumn label image not found")
        return []
    green, nir = read_band(label_item, "B03", bbox, lake_id), read_band(label_item, "B08", bbox, lake_id)
    shape = green.shape
    label = water_mask(green, nir)
    lake = lake_near_centre(label)
    if lake.sum() == 0:
        skip("no lake in autumn image")
        return []
    window = crop_window(lake, shape)
    label_crop = label[window]
    if label_crop.shape != (CROP, CROP):
        skip("lake too close to the box edge")
        return []
    # Where clouds matter: the lake plus a border around it
    cloud_zone = ndimage.binary_dilation(lake, iterations=CLOUD_BORDER_PX)[window]
    epsg = projection(label_item)

    # 2. The inputs: the label image itself + cloud-free images from the same winter
    winter = find_clear_images(bbox, f"{year}-10-01/{year + 1}-03-31", 20, max_cloud=40)
    winter = [i for i in winter if i.id != label_item.id and projection(i) == epsg]
    rows = []
    for item in [label_item] + winter:
        if len(rows) > INPUTS_PER_YEAR:
            break
        date = str(item.datetime.date())
        out_file = OUT / f"{lake_id}_{date}.npz"
        try:
            if not is_complete(item, bbox, lake_id):
                skip("partial image (tile edge)")
                continue
            scl = fit(read_raw(item, "SCL", bbox, lake_id), shape)[window]
            cloud = float(np.isin(scl[cloud_zone], CLOUD_CLASSES).mean())
            # The autumn label image is clear by construction (NDWI found the whole lake in it),
            # so if the cloud map flags it, that's bright snow or ice mistaken for cloud: keep it
            if cloud > MAX_CLOUD and item.id != label_item.id:
                skip("cloud over the lake")
                continue
            bands = [fit(read_band(item, b, bbox, lake_id), shape)[window] for b in BANDS]
        except Exception as e:  # a broken download shouldn't stop everything
            print(f"    skipped {name} {date} ({type(e).__name__})")
            skip("download error")
            continue
        image = np.dstack(bands)
        ndwi_answer = water_mask(image[..., 1], image[..., 3])
        snow_ice = float((scl[cloud_zone] == 11).mean())
        row = {"file": out_file.name, "lake_id": lake_id, "name": name, "year": year, "date": date,
               "label_date": label_date, "is_label_image": item.id == label_item.id,
               "month": item.datetime.month, "cloud": round(cloud, 3), "snow_ice": round(snow_ice, 3),
               "label_water_km2": round(label_crop.sum() / 1e4, 4),
               "ndwi_water_km2": round(ndwi_answer.sum() / 1e4, 4),
               "ndwi_iou": round(iou(ndwi_answer, label_crop), 3)}
        np.savez_compressed(out_file,
                            image=(np.clip(image, 0, 1) * 255).astype("uint8"),
                            label=label_crop.astype("uint8"),
                            ndwi=ndwi_answer.astype("uint8"))
        rows.append(row)
    return rows


def save_hardest(rows, how_many=4):
    """Picture of the examples where NDWI fails worst: what the U-Net must learn to fix."""
    hard = sorted((r for r in rows if not r["is_label_image"]), key=lambda r: r["ndwi_iou"])[:how_many]
    if not hard:
        return
    fig, axes = plt.subplots(len(hard), 3, figsize=(10, 3.4 * len(hard)), squeeze=False)
    for ax_row, r in zip(axes, hard):
        data = np.load(OUT / r["file"])
        rgb = np.clip(data["image"][..., [2, 1, 0]] / 255 * 3.5, 0, 1)
        for ax, picture, title in zip(ax_row, [rgb, data["ndwi"], data["label"]],
                                      [f"{r['name']}, {r['date']}", f"NDWI finds (IoU {r['ndwi_iou']:.2f})",
                                       f"Real lake (from {r['label_date']})"]):
            ax.imshow(picture, cmap=None if picture.ndim == 3 else "Blues")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "hardest_examples.png", dpi=110)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    only = sys.argv[1].lower() if len(sys.argv) > 1 else None
    names = {lake_id: name for lake_id, name, _, _ in LAKES}
    jobs = [(lake_id, names[lake_id], year, date) for (lake_id, year), date in sorted(reliable_label_dates().items())
            if lake_id in names and (only is None or names[lake_id].lower() == only)]
    if not jobs:
        raise SystemExit("No lake-years found. Check the lake name, and that results/all_lakes_areas.csv exists.")
    print(f"Building examples for {len(jobs)} lake-years with {WORKERS} parallel downloads...")

    rows = []
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(build_one, *job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), start=1):
            lake_id, name, year, _ = futures[future]
            try:
                new = future.result()
            except Exception as e:
                print(f"  [{done}/{len(jobs)}] {name} {year}: failed ({type(e).__name__}: {e})")
                continue
            rows.extend(new)
            print(f"  [{done}/{len(jobs)}] {name} {year}: {len(new)} examples", flush=True)

    rows.sort(key=lambda r: r["file"])
    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    winter = [r for r in rows if not r["is_label_image"]]
    hard = [r for r in winter if r["ndwi_iou"] < 0.7]
    print(f"\n{len(rows)} examples from {len({r['lake_id'] for r in rows})} lakes")
    print(f"  {len(rows) - len(winter)} clear autumn images (NDWI works) + {len(winter)} winter images")
    print(f"  NDWI fails (IoU < 0.7) on {len(hard)} of the winter images: these are what the U-Net must fix")
    if winter:
        print(f"  NDWI average IoU on winter images: {np.mean([r['ndwi_iou'] for r in winter]):.2f}")
    if skipped:
        print("\nImages left out:")
        for reason, count in skipped.most_common():
            print(f"  {reason:32} {count}")
    save_hardest(rows)
    print("Saved dataset/index.csv and dataset/hardest_examples.png")
