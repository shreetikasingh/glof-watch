# inspect_lake.py - look at EVERY image we used for one lake, to see what went wrong
#
# Usage:   python inspect_lake.py "Imja Tsho"
#
# For each year it shows the clearest images of the season. In each picture:
#   blue   = ALL water NDWI found in the box
#   red    = the water body our code picked as "the lake"
#   + mark = the lake's coordinates from the ICIMOD list (centre of the box)
# Everything comes from the cache, so this is fast after run_all_lakes.py.

import math
import sys

import matplotlib.pyplot as plt
import numpy as np

from lakes import LAKES
from run_all_lakes import IMAGES_PER_YEAR, YEARS, lake_box
from satellite import NDWI_THRESHOLD, find_clear_images, measure, read_band, true_colour

name = sys.argv[1] if len(sys.argv) > 1 else "Imja Tsho"
matches = [lake for lake in LAKES if lake[1].lower() == name.lower()]
if not matches:
    raise SystemExit(f"Unknown lake '{name}'. Options: {', '.join(l[1] for l in LAKES)}")
lake_id = matches[0][0]
bbox = lake_box(lake_id)

panels = []
for year in YEARS:
    for item in find_clear_images(bbox, f"{year}-10-01/{year}-11-30", IMAGES_PER_YEAR):
        date, area, lake, touches_edge = measure(item, bbox, lake_id)
        green = read_band(item, "B03", bbox, lake_id)
        nir = read_band(item, "B08", bbox, lake_id)
        all_water = (green - nir) / (green + nir + 1e-6) > NDWI_THRESHOLD
        panels.append((date, area, true_colour(item, bbox, lake_id), all_water, lake, touches_edge))
    print(f"{year}: {sum(1 for p in panels if p[0].year == year)} images")

cols = 5
rows = math.ceil(len(panels) / cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.8))
for ax in np.array(axes).ravel():
    ax.axis("off")
for ax, (date, area, rgb, all_water, lake, touches_edge) in zip(np.array(axes).ravel(), panels):
    ax.imshow(rgb)
    ax.imshow(np.ma.masked_where(~all_water, all_water), cmap="winter", alpha=0.45)
    ax.imshow(np.ma.masked_where(~lake, lake), cmap="autumn", alpha=0.6)
    h, w = lake.shape
    ax.plot(w / 2, h / 2, "+", color="yellow", markersize=12, markeredgewidth=2)
    ax.set_title(f"{date}  {area:.3f} km²{'  EDGE' if touches_edge else ''}", fontsize=9)

out = f"inspect_{name.replace(' ', '_').lower()}.png"
plt.tight_layout()
plt.savefig(out, dpi=100)
print(f"Saved {out}")