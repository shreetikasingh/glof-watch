# glof-watch

A map that shows which villages, lodges, bridges and trekking trails in Rasuwa and Langtang sit so close to the river that a flood could reach them.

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

## Limits

This is a simple height-based estimate, not a full flood simulation. A very large flood can rise higher than 25 m. The elevation map is 30 m per pixel, so it misses small walls and terraces. OpenStreetMap is missing some places, and landslides aren't included.

## What's next

The satellite method struggles with frozen lakes: it reads ice as land. Next I'm training a U-Net, a deep-learning model for image segmentation, to find lakes even when they're frozen, and comparing it against the current method.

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
```

## Data

Satellite images and elevation data: Copernicus / ESA, via Microsoft Planetary Computer. Map data © OpenStreetMap contributors. Glacial lake list: ICIMOD / UNDP (2020).

Made by Shreetika Singh, final-year Computer Engineering student, IOE.
