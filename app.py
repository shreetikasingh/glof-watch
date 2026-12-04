# app.py - glof-watch: flood-exposure awareness guide for Rasuwa / Langtang
# Run locally:  streamlit run app.py

import base64
import json
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

DATA = Path("app_data")
RESULTS = Path("results")

st.set_page_config(page_title="glof-watch: Rasuwa flood exposure", page_icon="🏔️", layout="wide")

# ---------------------------------------------------------------- text (English / Nepali)
TEXT = {
    "English": {
        "title": "glof-watch: flood exposure guide for Rasuwa & Langtang",
        "subtitle": "Which villages, lodges, bridges and trails sit low beside rivers that a glacial-lake "
                    "outburst or flash flood could follow, built from free satellite and map data.",
        "disclaimer": "**Awareness and planning information only, not an official warning.** For flood alerts "
                      "follow the Department of Hydrology and Meteorology (DHM), the BIPAD portal and your "
                      "local administration. Big floods can rise higher than these zones, and the analysis "
                      "does not cover landslides.",
        "HIGH": "🔴 **HIGH exposure:** less than 10 m above the river it drains to. A large flood could reach this place.",
        "MODERATE": "🟡 **MODERATE exposure:** 10–25 m above the river. A very large flood or lake outburst could reach it.",
        "low": "🟢 **Low exposure (by this analysis):** more than 25 m above the nearest flood path. "
               "Landslide risk is not included.",
        "not near a flood path": "⚪ **Not on a mapped flood path:** this place drains to a side stream that "
                                 "we did not model.",
        "advice_title": "What to do",
        "trekkers": "Trekkers and tourists",
        "trekkers_list": [
            "Monsoon (June–September) is the highest-risk season. Check DHM forecasts and news before you go.",
            "In the monsoon, prefer lodges that are not in a red zone when there is a choice.",
            "On arrival, ask where the nearest high ground is and how to get there quickly.",
            "Warning signs: the river rises fast, turns muddy, carries trees, roars loudly, or suddenly "
            "drops (it may be blocked upstream). Climb uphill at once. Do not run along the river.",
            "Never cross a bridge or the river while the water is rising.",
            "Tell your lodge and guide your route and plans each day.",
        ],
        "residents": "Residents",
        "residents_list": [
            "Agree a family meeting point on high ground, away from the river.",
            "Keep documents, medicine, a torch and a charged phone in one bag that is ready to grab.",
            "Follow the local disaster committee and early-warning sirens or SMS where they exist.",
            "Teach children the warning signs above.",
        ],
        "officials": "Local government and planners",
        "officials_list": [
            "Use the HIGH-zone list of bridges, schools and lodges to prioritise inspections and drills.",
            "Avoid new buildings in red zones, especially schools and health posts.",
            "Floods from Tibet (like August 2026) need cross-border warning: the Rasuwagadhi border "
            "is the entry point for every source upstream.",
        ],
        "emergency": "Emergency numbers in Nepal: Police **100** · Ambulance **102** · Tourist Police **1144**",
    },
    "नेपाली": {
        "title": "glof-watch: रसुवा र लाङटाङको बाढी जोखिम मार्गदर्शन",
        "subtitle": "हिमताल विस्फोट वा आकस्मिक बाढी बग्न सक्ने नदी किनारमा होचो ठाउँमा रहेका गाउँ, लज, पुल र "
                    "पदमार्गहरू, निःशुल्क भू-उपग्रह र नक्सा तथ्याङ्कबाट तयार गरिएको।",
        "disclaimer": "**यो जानकारी सचेतना र योजनाका लागि मात्र हो, आधिकारिक चेतावनी होइन।** बाढीको सूचनाका लागि "
                      "जल तथा मौसम विज्ञान विभाग (DHM), BIPAD पोर्टल र स्थानीय प्रशासनलाई पछ्याउनुहोस्। ठूलो "
                      "बाढी यी क्षेत्रभन्दा माथिसम्म पुग्न सक्छ, र यसमा पहिरोको जोखिम समावेश छैन।",
        "HIGH": "🔴 **उच्च जोखिम:** नदीको सतहभन्दा १० मिटरभन्दा कम उचाइमा। ठूलो बाढी आएमा यहाँ पानी पुग्न सक्छ।",
        "MODERATE": "🟡 **मध्यम जोखिम:** नदीको सतहभन्दा १०–२५ मिटर माथि। धेरै ठूलो बाढी वा हिमताल विस्फोटमा "
                    "यहाँसम्म पानी पुग्न सक्छ।",
        "low": "🟢 **कम जोखिम (यो विश्लेषण अनुसार):** नजिकको बाढी मार्गभन्दा २५ मिटरभन्दा माथि। पहिरोको जोखिम "
               "यसमा समावेश छैन।",
        "not near a flood path": "⚪ **नक्सामा भएको बाढी मार्गमा पर्दैन:** यो ठाउँको पानी हामीले विश्लेषण नगरेको "
                                 "सहायक खोलातिर बग्छ।",
        "advice_title": "के गर्ने",
        "trekkers": "पदयात्री र पर्यटक",
        "trekkers_list": [
            "मनसुन (असार–असोज) सबैभन्दा जोखिमपूर्ण समय हो। जानुअघि DHM को पूर्वानुमान र समाचार हेर्नुहोस्।",
            "मनसुनमा, विकल्प भएसम्म रातो क्षेत्रमा नपर्ने लजमा बस्नुहोस्।",
            "पुग्नेबित्तिकै नजिकको अग्लो सुरक्षित ठाउँ कहाँ छ र छिटो कसरी पुग्ने भनेर सोध्नुहोस्।",
            "खतराका संकेत: नदी छिटो बढ्नु, धमिलो हुनु, रुख बगाउनु, ठूलो गर्जन आउनु, वा अचानक पानी घट्नु "
            "(माथि थुनिएको हुन सक्छ)। तुरुन्तै माथि उक्लनुहोस्। नदी किनारै किनार नदौडनुहोस्।",
            "पानी बढिरहेको बेला पुल वा नदी कहिल्यै नतर्नुहोस्।",
            "हरेक दिनको यात्रा योजना लज र गाइडलाई बताउनुहोस्।",
        ],
        "residents": "स्थानीय बासिन्दा",
        "residents_list": [
            "नदीबाट टाढा, अग्लो ठाउँमा परिवार भेट्ने स्थान तय गर्नुहोस्।",
            "कागजपत्र, औषधि, टर्च र चार्ज गरिएको फोन एउटै झोलामा तयार राख्नुहोस्।",
            "स्थानीय विपद् व्यवस्थापन समिति र पूर्व-चेतावनी साइरन वा SMS लाई पछ्याउनुहोस्।",
            "बालबालिकालाई माथिका खतराका संकेत सिकाउनुहोस्।",
        ],
        "officials": "स्थानीय सरकार र योजनाकार",
        "officials_list": [
            "उच्च जोखिममा परेका पुल, विद्यालय र लजको सूची प्रयोग गरी निरीक्षण र अभ्यासको प्राथमिकता तय गर्नुहोस्।",
            "रातो क्षेत्रमा नयाँ भवन, विशेषगरी विद्यालय र स्वास्थ्य चौकी, नबनाउनुहोस्।",
            "तिब्बतबाट आउने बाढी (२०८३ भदौ जस्तै) का लागि सीमापार पूर्व-चेतावनी चाहिन्छ: माथिका सबै स्रोतको "
            "बाढी रसुवागढी नाका हुँदै भित्रिन्छ।",
        ],
        "emergency": "नेपालमा आपतकालीन नम्बर: प्रहरी **१००** · एम्बुलेन्स **१०२** · पर्यटक प्रहरी **११४४**",
    },
}
ZONE_ORDER = ["HIGH", "MODERATE", "low", "not near a flood path"]
ZONE_COLOUR = {"HIGH": "#d1242f", "MODERATE": "#e0a020", "low": "#2b8a3e", "not near a flood path": "#888888"}
CATEGORY_ICON = {"settlement": "🏘️", "lodge / hotel": "🛏️", "school": "🏫",
                 "health facility": "🏥", "bridge": "🌉"}


# ---------------------------------------------------------------- data
@st.cache_data
def load_places():
    df = pd.read_csv(DATA / "places.csv")
    df["name"] = df["name"].fillna("")
    return df


@st.cache_data
def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


@st.cache_data
def overlay_data_url():
    png = (DATA / "zones_overlay.png").read_bytes()
    return "data:image/png;base64," + base64.b64encode(png).decode()


@st.cache_data
def load_ranking():
    path = RESULTS / "growth_ranking.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_cross_validation():
    """U-Net test results: with the Random Forest column if that has been run, else without."""
    for name in ("all_folds_results_with_rf.csv", "all_folds_results.csv"):
        path = RESULTS / name
        if path.exists():
            return pd.read_csv(path)
    return None


places = load_places()
trails = load_json("exposed_trails.geojson")
sources = load_json("sources.json")
bounds = load_json("zones_bounds.json")

# ---------------------------------------------------------------- header
lang = st.sidebar.radio("Language / भाषा", list(TEXT), horizontal=True)
T = TEXT[lang]
st.title(T["title"])
st.write(T["subtitle"])
st.warning(T["disclaimer"])

tab_map, tab_place, tab_advice, tab_lakes, tab_ai, tab_about = st.tabs(
    ["🗺️ Map", "🔎 Check a place", "🧭 " + T["advice_title"], "🧊 Glacial lakes",
     "🤖 Frozen lakes (AI)", "ℹ️ Method & limits"])

# ---------------------------------------------------------------- map
with tab_map:
    exposed = places[places["zone"].isin(["HIGH", "MODERATE"])]
    high = places[places["zone"] == "HIGH"]
    km_high = sum(f["properties"]["km"] for f in trails["features"] if f["properties"]["zone"] == "HIGH")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bridges in HIGH zone", int((high["category"] == "bridge").sum()))
    c2.metric("Lodges / hotels in HIGH zone", int((high["category"] == "lodge / hotel").sum()))
    c3.metric("Settlements in HIGH zone", int((high["category"] == "settlement").sum()))
    c4.metric("Trail & track km in HIGH zone", f"{km_high:.0f}")

    show = st.multiselect("Show on map", list(CATEGORY_ICON), default=list(CATEGORY_ICON))
    st.caption("Zoom in to see the red (HIGH) and yellow (MODERATE) bands along the rivers. "
               "Click any marker or trail for details.")

    m = folium.Map(location=[28.12, 85.30], zoom_start=10, tiles=None, control_scale=True)
    folium.TileLayer("OpenTopoMap", name="Terrain").add_to(m)
    folium.TileLayer("OpenStreetMap", name="Streets").add_to(m)
    folium.raster_layers.ImageOverlay(image=overlay_data_url(), bounds=bounds, opacity=0.85,
                                      name="Flood exposure zones", interactive=False).add_to(m)

    folium.GeoJson(
        trails, name="Exposed trails & tracks",
        style_function=lambda f: {"color": ZONE_COLOUR[f["properties"]["zone"]], "weight": 4, "opacity": 0.9},
        tooltip=folium.GeoJsonTooltip(fields=["name", "type", "zone", "km"],
                                      aliases=["Trail", "Type", "Zone", "Length (km)"]),
    ).add_to(m)

    markers = folium.FeatureGroup(name="Exposed places")
    for _, p in exposed[exposed["category"].isin(show)].iterrows():
        label = p["name"] or f"(unnamed {p['category']})"
        height = "" if pd.isna(p["height_above_river_m"]) else f"<br>{p['height_above_river_m']:.0f} m above the river"
        folium.CircleMarker(
            [p["lat"], p["lon"]], radius=6 if p["category"] == "settlement" else 4,
            color="white", weight=1, fill=True, fill_color=ZONE_COLOUR[p["zone"]], fill_opacity=0.95,
            tooltip=f"{CATEGORY_ICON.get(p['category'], '')} {label}",
            popup=folium.Popup(f"<b>{label}</b><br>{p['category']}<br>Zone: <b>{p['zone']}</b>{height}",
                               max_width=250),
        ).add_to(markers)
    markers.add_to(m)

    danger = folium.FeatureGroup(name="Flood sources")
    for name, (lon, lat) in sources.items():
        folium.Marker([lat, lon], tooltip=name, icon=folium.Icon(color="blue", icon="tint")).add_to(danger)
    danger.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)

    st_folium(m, height=620, use_container_width=True, returned_objects=[])

# ---------------------------------------------------------------- check a place
with tab_place:
    named = places[places["name"] != ""].copy()
    named["label"] = named["name"] + "  (" + named["category"] + ")"
    named = named.sort_values("label")
    st.write("Pick a village, lodge, school, health post or bridge to see its flood exposure.")
    choice = st.selectbox("Place", named["label"].unique(), index=None, placeholder="Type to search, e.g. Lama Hotel")
    if choice:
        p = named[named["label"] == choice].iloc[0]
        st.subheader(f"{CATEGORY_ICON.get(p['category'], '')} {p['name']}")
        st.markdown(T[p["zone"]])
        if not pd.isna(p["height_above_river_m"]):
            st.write(f"Height above the flood path it drains to: **{p['height_above_river_m']:.0f} m**")
        st.caption(f"Location: {p['lat']:.4f}° N, {p['lon']:.4f}° E · data from OpenStreetMap")
        if p["zone"] in ("HIGH", "MODERATE"):
            st.info(f"See the **{T['advice_title']}** tab for safety advice.")

    st.divider()
    st.write("**All exposed places**")
    table = places[places["zone"].isin(["HIGH", "MODERATE"])][
        ["name", "category", "zone", "height_above_river_m", "lat", "lon"]]
    table = table.sort_values(["zone", "height_above_river_m"])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download as CSV", table.to_csv(index=False), "rasuwa_exposed_places.csv")

# ---------------------------------------------------------------- advice
with tab_advice:
    st.error(T["emergency"])
    for group in ("trekkers", "residents", "officials"):
        st.subheader(T[group])
        st.markdown("\n".join(f"- {line}" for line in T[group + "_list"]))
    st.divider()
    st.markdown("\n\n".join(T[z] for z in ZONE_ORDER))

# ---------------------------------------------------------------- lakes
with tab_lakes:
    ranking = load_ranking()
    st.write("Area of Nepal's 21 potentially dangerous glacial lakes (ICIMOD 2020 list) plus the Kyirong lake "
             "in Tibet, which drains into Rasuwa. Measured from Sentinel-2 satellite images, 2017–2026, "
             "using the largest clear-water area each season so ice, cloud and shadow can't hide the lake.")
    if ranking is None:
        st.info("Run run_all_lakes.py to create results/growth_ranking.csv.")
    else:
        ranking = ranking.sort_values("trend_pct_per_year", ascending=False)
        rasuwa = ranking[ranking["basin"] == "Trishuli"]
        if not rasuwa.empty:
            st.subheader("Lakes upstream of Rasuwa")
            st.dataframe(rasuwa[["name", "first_year", "first_area_km2", "last_year", "last_area_km2",
                                 "trend_pct_per_year"]], use_container_width=True, hide_index=True)
        st.subheader("Growth trend of every lake (% of its area per year)")
        st.bar_chart(ranking.set_index("name")["trend_pct_per_year"], horizontal=True, height=550)
        st.caption("Years when a lake was likely frozen or snow-covered are left out of the trend. "
                   "Lakes measured as growing are not automatically more dangerous: danger also depends on "
                   "the dam, slopes above the lake and what lies downstream.")

# ---------------------------------------------------------------- frozen lakes (U-Net)
with tab_ai:
    st.subheader("Seeing glacial lakes through ice and snow")
    st.write("The satellite water formula (NDWI) can't see a lake when it is frozen or covered in snow, which in "
             "the Himalaya is about 5 months a year: to the formula, a snow-covered lake looks exactly like land. "
             "So I trained a U-Net (a deep-learning model for images) to find the lake from what the picture shows: "
             "its shape, its smooth flat surface and the valley around it.")
    if Path("assets/unet_vs_ndwi.png").exists():
        st.image("assets/unet_vs_ndwi.png",
                 caption="Thulagi lake under snow. NDWI finds nothing; the U-Net, which never saw this lake "
                         "during training, draws the outline almost exactly.")

    cv = load_cross_validation()
    if cv is not None:
        methods = [m for m in ("ndwi", "mndwi", "rf", "unet") if m in cv.columns]
        labels = {"ndwi": "NDWI (formula)", "mndwi": "MNDWI (tuned formula)",
                  "rf": "Random Forest (pixel by pixel)", "unet": "U-Net"}
        groups = {"1. clear autumn": "Clear autumn images", "2. winter, NDWI ok": "Winter, formula works",
                  "3. winter, NDWI fails": "Frozen / snow-covered, formula fails"}
        table = cv.groupby("group")[methods].mean()
        table.loc["All images"] = cv[methods].mean()
        table = table.rename(index=groups, columns=labels).round(2)
        table.insert(0, "Images", cv.groupby("group").size().rename(index=groups).reindex(table.index)
                     .fillna(len(cv)).astype(int))

        hard = cv[cv["group"] == "3. winter, NDWI fails"].groupby("name")[methods].mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Frozen images: formula", f"{hard['ndwi'].mean():.2f}")
        c2.metric("Frozen images: U-Net", f"{hard['unet'].mean():.2f}",
                  delta=f"+{hard['unet'].mean() - hard['ndwi'].mean():.2f}")
        c3.metric("Lakes where the U-Net wins", f"{(hard['unet'] > hard['ndwi']).sum()} of {len(hard)}")

        st.markdown("**How well each method finds the lake** (IoU: overlap with the real outline, 1 = perfect). "
                    f"All {cv['name'].nunique()} lakes were tested with 5-fold cross-validation: every lake was "
                    "tested by a model that never saw it during training.")
        st.dataframe(table, use_container_width=True)

        if Path("assets/cross_validation_per_lake.png").exists():
            st.image("assets/cross_validation_per_lake.png",
                     caption="Frozen / snow-covered images, per lake. Each lake tested by a model that never saw it.")

    st.markdown("""
**How the model learned without anyone drawing lake outlines.** A lake doesn't move between October and March,
it only freezes. So for each lake and year, the outline from the clear autumn image is the correct answer for every
winter image of the same lake. That gave 895 training examples from 22 lakes.

**Limits.** When the whole scene is covered in snow, the model sometimes guesses (Trishuli lake, Hongu 2 and
Mugu lake are the weakest). It also assumes a lake keeps its autumn outline through winter, which is close but not
exact. This is research in progress, not yet used for the lake measurements in the other tabs.
""")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown("""
### How this works
1. **Elevation:** Copernicus DEM (30 m) for the whole Rasuwa area.
2. **Flood paths:** water is routed downhill (D8 flow direction, with `pysheds`) from each danger source:
   the Trishuli glacial lake, the Kyirong lake in Tibet, and the **Rasuwagadhi border**, which stands in
   for *any* flood from Tibet. The August 2026 flood came from an ice-rock avalanche, not a listed lake.
3. **Height Above Nearest Drainage (HAND):** for every 30 m cell, how many metres it sits above the flood
   path it drains to. **< 10 m = HIGH**, **10–25 m = MODERATE**.
4. **Exposure:** every village, lodge, school, health post, bridge and trail from OpenStreetMap is
   checked against those heights.

### Checks against reality
- **Galchi Bagar Resort**, damaged in the August 2026 flood → **HIGH** (9 m)
- **Rasuwa Gadhi**, the border settlement hit in August 2026 → **MODERATE** (12 m)
- **Betrawati** → **MODERATE** (19 m); the Trishuli river bridges → **HIGH**
- Dhunche (district hospital, schools), high on a ridge → **low** (700–800 m above the river), as expected
- Langtang trek lodges beside the river (**Lama Hotel**, **Bamboo**) → **HIGH**
- The lake growth ranking matches ICIMOD's finding that the fastest-growing lakes are in the Koshi basin.

### Limits: read before relying on this
- HAND is a terrain estimate, **not a hydraulic flood model**. It ignores flood volume, debris and how
  the valley narrows. Very large outbursts can rise well above 25 m.
- A 30 m elevation model misses small terraces, walls and embankments.
- OpenStreetMap is incomplete in places, and some positions are approximate.
- Landslides, which often come with floods here, are not modelled.

### Data and credits
Sentinel-2 and Copernicus DEM: © ESA / European Union, Copernicus programme, accessed via Microsoft
Planetary Computer · Map data © OpenStreetMap contributors (ODbL) · Glacial lake list: ICIMOD / UNDP (2020)
· Code: [github.com/shreetikasingh/glof-watch](https://github.com/shreetikasingh/glof-watch)
""")
