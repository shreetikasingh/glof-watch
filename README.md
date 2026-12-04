# glof-watch

A map that shows which villages, lodges, bridges and trekking trails in Rasuwa and Langtang sit so close to the river that a flood could reach them, plus a deep-learning model that keeps watching Nepal's dangerous glacial lakes even when they're frozen.

**Live app:** https://glof-watch.streamlit.app/

![Flood exposure map around Syabrubesi](assets/app_map.png)

*Syabrubesi. Red means less than 10 m above the river, yellow means 10–25 m. The dots are lodges, houses and bridges.*

> This is for awareness and planning, not an official warning. For flood alerts, follow the Department of Hydrology and Meteorology (DHM) and your local administration.

## Why I built this

In August 2026 a flash flood came down the Bhote Koshi from Tibet and hit Rasuwa. It wasn't caused by any of the glacial lakes on Nepal's danger lists. It started with an avalanche on the Tibetan side.

There are detailed studies of a few famous glacial lakes, but nothing that answers a simple question a trekker or a family living by the river might have: *is the place I'm staying in low enough that a flood could reach it?*

So I tried to answer that for the whole of Rasuwa, using only free satellite and map data.

## What you can do with it

- **See the map:** the danger zones along the rivers, and which lodges, villages, schools and bridges are inside them.
- **Check one place:** type a name, like "Lama Hotel", and see how high it sits above the river.
- **Read what to do:** simple safety advice for trekkers, residents and local officials, in English and Nepali.
- **Watch the glacial lakes:** how Nepal's 21 most dangerous glacial lakes have grown from 2017 to 2026.

## What I found

In Rasuwa, **85 bridges, 22 lodges and 11 villages** are less than 10 m above a river that a flood would follow, and about **119 km** of trails and roads run through that zone. Several lodges on the Langtang trek, like Lama Hotel and Bamboo, are among them. No health posts are in the high zone.

## Does it actually work?

I checked the results against places I know about:

- Galchi Bagar Resort and Rasuwa Gadhi, both hit by the August flood, are marked as exposed.
- Betrawati and the Trishuli river bridges are marked as exposed.
- Dhunche, which sits on a ridge far above the river, is correctly marked as safe.

The lake growth results also match ICIMOD's finding that the fastest-growing lakes are in the Koshi basin.

## How it works

1. **Glacial lakes:** I measure each lake's area from Sentinel-2 satellite images every year. Ice, snow and clouds can hide part of a lake, so I keep the largest clear measurement of each season and drop years that look frozen.
2. **Where a flood would go:** using a 30 m elevation map of the area, I trace the path water would take downhill from each danger point: the glacial lakes, and the Tibet border at Rasuwagadhi, since floods can come from Tibet without any lake bursting.
3. **How high above the flood path:** for every spot on the map I calculate how many metres it is above that path (this is called HAND, "Height Above Nearest Drainage"). Under 10 m is marked high, 10–25 m moderate.
4. **What's there:** I download every village, lodge, school, health post, bridge and trail from OpenStreetMap and check where each one falls.

## Finding frozen lakes with deep learning

The satellite formula (NDWI) can't see a lake when it's frozen or covered in snow, which in the Himalaya is about 5 months a year. To the formula, a snow-covered lake looks exactly like land. So I trained a U-Net to find the lake from what the image shows: its shape, its smooth flat surface and the valley around it.

![U-Net vs NDWI on snow-covered Thulagi lake](assets/unet_vs_ndwi.png)

*Thulagi lake under snow. NDWI finds nothing. The U-Net, which never saw this lake during training, draws the outline almost exactly.*

**Training data without hand-labelling.** A lake doesn't move between October and March, it only freezes. So for each lake and year, the outline from the clear autumn image is the correct answer for every winter image of the same lake. That gave 895 examples from 22 lakes.

**A fair test.** I used 5-fold cross-validation grouped by lake: the 22 lakes were split into 5 groups, and each group was tested by a model trained only on the other 4. So every lake was tested by a model that had never seen it.

**Results** (IoU: overlap with the real outline, 1 = perfect):

| Images | NDWI | MNDWI (tuned) | Random Forest | U-Net |
|---|---|---|---|---|
| Frozen or snow-covered, where NDWI fails (392) | 0.25 | 0.42 | 0.25 | **0.72** |
| Winter, where NDWI works (322) | 0.92 | 0.64 | 0.92 | **0.94** |
| Clear autumn (181) | 1.00 | 0.61 | 0.99 | 0.97 |

The U-Net wins on 21 of 22 lakes against NDWI and on all 22 against the Random Forest. The Random Forest gets the same inputs but looks at one pixel at a time, and it does no better than the formula. So the gain comes from seeing the lake's shape and surroundings, not just from using machine learning.

![Per-lake results](assets/cross_validation_per_lake.png)

**What this does and doesn't do.** The model finds a lake's outline and area when it's frozen. That keeps lake monitoring going all year, but it doesn't measure water volume, dam stability or outburst risk by itself.

## Limits

- The flood map is a simple height-based estimate, not a full flood simulation. A very large flood can rise higher than 25 m.
- The elevation map is 30 m per pixel, so it misses small walls and terraces.
- OpenStreetMap is missing some places, and landslides aren't included.
- The U-Net still struggles with Trishuli lake: when the whole scene is covered in snow, it sometimes guesses. It also assumes a lake keeps its autumn outline through winter, which is close but not exact.

## What's next

- Add a slope map as an extra input to the U-Net (lakes are flat even under snow) and test on more lakes.
- Use the model to measure the lakes year-round, not just in autumn.

## Run it yourself

```bash
pip install numpy scipy matplotlib rasterio pystac-client planetary-computer pysheds requests pillow
pip install -r requirements.txt

python run_all_lakes.py       # measure the lakes, 2017-2026
python get_dem.py             # download the elevation map
python flood_paths.py         # trace flood paths and heights
python exposure.py            # check places from OpenStreetMap
python prepare_app_data.py    # make small files for the website
streamlit run app.py

python build_dataset.py       # training data for the U-Net (then train with train_unet.ipynb on Colab)
```

## Data

Satellite images and elevation data: Copernicus / ESA, via Microsoft Planetary Computer. Map data © OpenStreetMap contributors. Glacial lake list: ICIMOD / UNDP (2020).

Made by Shreetika Singh, final-year Computer Engineering student, IOE.