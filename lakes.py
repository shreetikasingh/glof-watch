# lakes.py - Nepal's 21 potentially dangerous glacial lakes (PDGLs)
#
# Source: ICIMOD & UNDP (2020), "Inventory of glacial lakes and identification of
# potentially dangerous glacial lakes in the Koshi, Gandaki, and Karnali river basins",
# Table 5.6. Rank I = highest hazard, Rank III = lowest.
#
# The lake IDs contain the coordinates:  GL 086476 E 27861 N  ->  86.476°E, 27.861°N
# Only 8 lakes have official names; the others got simple labels like "Tamor lake 1".

LAKES = [
    # (lake ID,          name,           sub-basin,    rank)
    ("GL087945E27781N", "Tamor lake 1",  "Tamor",      "I"),
    ("GL087934E27790N", "Tamor lake 2",  "Tamor",      "III"),
    ("GL087893E27694N", "Tamor lake 3",  "Tamor",      "III"),
    ("GL087749E27816N", "Tamor lake 4",  "Tamor",      "I"),
    ("GL087596E27705N", "Arun lake 1",   "Arun",       "I"),
    ("GL087632E27729N", "Arun lake 2",   "Arun",       "III"),
    ("GL087095E27829N", "Arun lake 3",   "Arun",       "II"),
    ("GL087092E27798N", "Lower Barun",   "Arun",       "I"),
    ("GL086977E27711N", "Dudh lake 1",   "Dudh Koshi", "I"),
    ("GL086958E27755N", "Chamlang",      "Dudh Koshi", "II"),
    ("GL086957E27783N", "Hongu 2",       "Dudh Koshi", "I"),
    ("GL086935E27838N", "Hongu 1",       "Dudh Koshi", "I"),
    ("GL086928E27850N", "Dudh lake 2",   "Dudh Koshi", "I"),
    ("GL086917E27832N", "Dudh lake 3",   "Dudh Koshi", "I"),
    ("GL086858E27687N", "Dudh lake 4",   "Dudh Koshi", "I"),
    ("GL086925E27898N", "Imja Tsho",     "Dudh Koshi", "I"),
    ("GL086612E27779N", "Lumding",       "Dudh Koshi", "I"),
    ("GL086476E27861N", "Tsho Rolpa",    "Tama Koshi", "I"),
    ("GL085630E28162N", "Trishuli lake", "Trishuli",   "I"),
    ("GL084485E28488N", "Thulagi",       "Marsyangdi", "I"),
      ("GL082673E29802N", "Mugu lake",     "Mugu",       "II"),
    ("GL085494E28508N", "Kyirong lake (Tibet)", "Trishuli", "II"),
]


def coordinates(lake_id):
    """'GL086476E27861N' -> (86.476, 27.861)  i.e. (longitude, latitude)"""
    lon = int(lake_id[2:8]) / 1000
    lat = int(lake_id[9:14]) / 1000
    return lon, lat
