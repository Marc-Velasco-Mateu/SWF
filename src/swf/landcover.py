"""ESA CCI land cover legend and class groups, shared by the notebooks and the harmonisation pipeline.

The ESA CCI / C3S land cover maps use the UN-LCCS legend (codes 0-220, names in the
ESACCI_LC_legend.json file next to the map). ESA_GROUPS gathers the codes into broader groups
for maps and summaries (first defined in notebooks/02_Raw_satellite_exploration.ipynb, section 6).
Flooded vegetation (160, 170, 180) and water (210) are groups of their own, since they are the
classes closest to surface water.

Grouped values are the position of the group in ESA_GROUPS (0, 1, ...); ESA_GROUP_FILL (255)
marks a code without a group (only 0, "no_data").
"""

import json
import re
from pathlib import Path

import numpy as np

ESA_WATER = 210                     # covers ocean and inland water alike
ESA_FLOODED = (160, 170, 180)       # tree cover flooded (fresh/brackish, saline), shrub/herbaceous flooded
ESA_NO_DATA = 0
ESA_GROUP_FILL = 255

ESA_GROUPS = {     # group: (ESA CCI codes, colour)
    "cropland": ((10, 11, 12, 20, 30), "#f0e442"),
    "mosaic natural vegetation": ((40,), "#c8b45a"),
    "broadleaved forest": ((50, 60, 61, 62), "#1b7837"),
    "needleleaved forest": ((70, 71, 72, 80, 81, 82), "#00441b"),
    "mixed forest": ((90,), "#5aae61"),
    "mosaic tree/shrub/herbaceous": ((100, 110), "#a6d96a"),
    "shrubland": ((120, 121, 122), "#b2945c"),
    "grassland": ((130,), "#fdb863"),
    "lichens and mosses": ((140,), "#d9c4e6"),
    "sparse vegetation": ((150, 151, 152, 153), "#f6e8c3"),
    "flooded vegetation": (ESA_FLOODED, "#35978f"),
    "urban": ((190,), "#d7191c"),
    "bare areas": ((200, 201, 202), "#e0e0e0"),
    "water": ((ESA_WATER,), "#2166ac"),
    "snow and ice": ((220,), "#ffffff"),
}


def esa_group_lut():
    """uint8 lookup table of 256 entries: ESA code -> group index (ESA_GROUP_FILL if no group)."""
    lut = np.full(256, ESA_GROUP_FILL, np.uint8)
    for gi, (codes, _) in enumerate(ESA_GROUPS.values()):
        lut[list(codes)] = gi
    return lut


def esa_group(codes):
    """Group index (uint8) of each ESA code of an integer array."""
    return esa_group_lut()[np.asarray(codes).astype(np.uint8)]


def load_esa_legend(path):
    """{code: name} from the ESA CCI legend JSON (keys are the codes as strings)."""
    return {int(k): str(v) for k, v in json.loads(Path(path).read_text()).items()}


def _meaning(name):
    """A CF flag_meanings word: only [A-Za-z0-9_], every run of other characters replaced by a
    single "_", no leading or trailing "_"."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_")


def _unique_meanings(names):
    """CF words of `names`, made unique by appending _2, _3, ... to repeated words."""
    out, seen = [], set()
    for name in names:
        word = _meaning(name) or "unnamed"
        cand, n = word, 1
        while cand in seen:
            n += 1
            cand = f"{word}_{n}"
        seen.add(cand)
        out.append(cand)
    return out


def esa_class_flag_attrs(legend):
    """CF flag_values / flag_meanings of the ESA class codes, from the legend dict."""
    codes = sorted(legend)
    return {"flag_values": np.array(codes, np.uint8),
            "flag_meanings": " ".join(_unique_meanings(legend[c] for c in codes))}


def esa_group_flag_attrs():
    """CF flag_values / flag_meanings of the ESA groups (ESA_GROUP_FILL = no group)."""
    names = list(ESA_GROUPS)
    return {"flag_values": np.array(list(range(len(names))) + [ESA_GROUP_FILL], np.uint8),
            "flag_meanings": " ".join(_unique_meanings(names + ["no_group"]))}
