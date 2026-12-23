"""Aggregate one day of the DLR Global WaterPack (GWP, 250 m) to the project's 0.25 deg grid.

GWP is a north-up lon/lat grid (EPSG:4326, 1/480 deg, 172 800 x 86 400 px, lon -180..180,
lat 90..-90), so each 0.25 deg cell of the WindSat grid (windsat_grid.py) is an exact block
of 120 x 120 pixels: every count is a plain block sum, with no reprojection and no weights.
The three layers are read together in strips of STRIP rows on a thread pool, and the result
is turned to the WindSat orientation (rows south -> north, lon 0..360).

Layer codes (inferred from the data in notebooks/01_Data.ipynb, sec. 3.4):
    water        0 / 1 (no gaps: unobserved pixels are gap-filled from other dates)
    obs          1 observed, 0 gap-filled (both inside the "domain" where water can occur),
                 101 land outside the domain (also all land north of 70 N), 102 ocean
    reliability  0..100 inside the domain (share of observed days in a 31-day window),
                 101/102 as obs

Stored per cell (see VARIABLES): the pixel counts, the reliability sum and derived fractions.
gwp_swf = water / all land of the cell (as LPDR fw; notebook 01, sec. 3.6), NaN where the cell
has no land or its centre is outside 70 S..70 N (the product does not map water there).

It started as a port of the full-resolution pass of the raw-data notebook (now notebook 01, which
maps its output in sec. 3.6); it is used by process_gwp.py
(one day per Slurm array task) and check_gwp.py.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import rasterio
import xarray as xr
from rasterio.windows import Window

from download_gwp import HEIGHT, LAYER_SUFFIX, STEM, WIDTH
from windsat_grid import LAT, LON, NLAT, NLON

CELL = 120                       # 250 m pixels per 0.25 deg cell side
CELL_PIXELS = CELL * CELL        # 14 400 pixels per cell
STRIP = 480                      # rows read per strip (4 cell rows, 1 deg)
COVERAGE_LAT = 70.0              # GWP maps water only in 70 S .. 70 N
OBS_CODES = (0, 1, 101, 102)
LAYERS = ("water", "obs", "reliability")
LAYER_KEY = {"water": "main", "obs": "obs", "reliability": "reliability"}   # names in download_gwp.py

# Variable name -> (dtype, long_name, units, definition)
COUNTS = {
    "gwp_n_obs": ("uint16", "pixels observed on the day (obs = 1)", "1", "count(obs == 1)"),
    "gwp_n_gap": ("uint16", "pixels in the domain, gap-filled (obs = 0)", "1", "count(obs == 0)"),
    "gwp_n_outside": ("uint16", "land pixels outside the water domain (obs = 101)", "1", "count(obs == 101)"),
    "gwp_n_ocean": ("uint16", "ocean pixels (obs = 102)", "1", "count(obs == 102)"),
    "gwp_n_water_obs": ("uint16", "water pixels, observed", "1", "count(water == 1 & obs == 1)"),
    "gwp_n_water_gap": ("uint16", "water pixels, gap-filled", "1", "count(water == 1 & obs == 0)"),
    "gwp_rel_sum": ("uint32", "sum of reliability over the domain pixels", "1",
                    "sum(reliability where obs in {0, 1})"),
}
DERIVED = {
    "gwp_swf": ("surface water fraction of the cell's land", "1",
                "(gwp_n_water_obs + gwp_n_water_gap) / (gwp_n_obs + gwp_n_gap + gwp_n_outside); "
                "NaN if the cell has no land or its centre is outside 70S..70N"),
    "gwp_obs_frac": ("share of the domain observed on the day", "1",
                     "gwp_n_obs / (gwp_n_obs + gwp_n_gap); NaN if the cell has no domain pixel"),
    "gwp_rel_mean": ("mean reliability over the domain", "percent",
                     "gwp_rel_sum / (gwp_n_obs + gwp_n_gap); NaN if the cell has no domain pixel"),
    "gwp_gapfilled_water_frac": ("share of the day's water that is gap-filled", "1",
                                 "gwp_n_water_gap / (gwp_n_water_obs + gwp_n_water_gap); "
                                 "NaN if the cell has no water pixel"),
    "gwp_land_frac": ("land share of the cell (domain + outside the domain)", "1",
                      "(gwp_n_obs + gwp_n_gap + gwp_n_outside) / 14400"),
}
VARIABLES = list(COUNTS) + list(DERIVED)

# Consistency counters (pixels), stored as global attributes "check_<name>".
# FATAL ones mean an unknown encoding: the day is not written.
FATAL_CHECKS = ("obs_unexpected", "water_unexpected", "reliability_over_100_in_domain")
WARN_CHECKS = ("water_where_outside", "no_water_where_ocean")
CHECKS = FATAL_CHECKS + WARN_CHECKS


def raw_name(day, layer):
    """File name of a GWP layer ('water', 'obs', 'reliability' or 'json') for a day."""
    stem = STEM.format(day)
    return stem + ".json" if layer == "json" else stem + LAYER_SUFFIX[LAYER_KEY[layer]]


def coverage_mask():
    """Boolean (NLAT, NLON) mask, True where the cell centre is inside 70 S .. 70 N."""
    return np.broadcast_to((np.abs(LAT) < COVERAGE_LAT)[:, None], (NLAT, NLON))


def _strip(paths, i):
    """Counts of strip i (STRIP rows), north-up from -180, shape (STRIP // CELL, WIDTH // CELL)."""
    with rasterio.open(paths["water"]) as a, rasterio.open(paths["obs"]) as b, \
            rasterio.open(paths["reliability"]) as c:
        win = Window(0, i * STRIP, WIDTH, STRIP)
        w, o, r = (s.read(1, window=win) for s in (a, b, c))
    nr, nc = STRIP // CELL, WIDTH // CELL

    def blk(m, dtype=np.uint16):
        return m.reshape(nr, CELL, nc, CELL).sum(axis=(1, 3), dtype=np.uint32).astype(dtype)

    gap, obs, out, ocean = (o == 0), (o == 1), (o == 101), (o == 102)
    water = w == 1
    domain = gap | obs
    counts = {"gwp_n_obs": blk(obs), "gwp_n_gap": blk(gap), "gwp_n_outside": blk(out),
              "gwp_n_ocean": blk(ocean), "gwp_n_water_obs": blk(water & obs),
              "gwp_n_water_gap": blk(water & gap),
              "gwp_rel_sum": blk(np.where(domain, r, 0), np.uint32)}
    checks = {"obs_unexpected": int((~(domain | out | ocean)).sum()),
              "water_unexpected": int((w > 1).sum()),
              "reliability_over_100_in_domain": int((domain & (r > 100)).sum()),
              "water_where_outside": int((out & (w != 0)).sum()),
              "no_water_where_ocean": int((ocean & ~water).sum())}
    return i, counts, checks


def to_windsat(a):
    """North-up array from -180 deg -> WindSat orientation (rows south -> north, lon 0..360)."""
    return np.roll(a[::-1, :], NLON // 2, axis=1)


def aggregate_day(paths, workers=1):
    """Block counts of one day on the WindSat grid.

    paths: {"water", "obs", "reliability"} -> GeoTIFF path. Returns (counts, checks, seconds):
    counts {variable: (NLAT, NLON) array} in WindSat orientation, checks {name: pixels}.
    """
    for k in LAYERS:
        with rasterio.open(paths[k]) as src:
            if (src.width, src.height, src.count, src.dtypes[0]) != (WIDTH, HEIGHT, 1, "uint8"):
                raise ValueError(f"{paths[k]}: unexpected grid {src.width}x{src.height}, {src.dtypes}")
            t = src.transform
            if not (np.isclose(t.a, 1 / 480) and np.isclose(t.e, -1 / 480)
                    and np.isclose(t.c, -180) and np.isclose(t.f, 90)):
                raise ValueError(f"{paths[k]}: unexpected transform {t}")
    t0 = time.time()
    rows = STRIP // CELL
    counts = {k: np.zeros((NLAT, NLON), COUNTS[k][0]) for k in COUNTS}
    checks = dict.fromkeys(CHECKS, 0)
    with ThreadPoolExecutor(workers) as pool:
        for i, c, chk in pool.map(lambda i: _strip(paths, i), range(HEIGHT // STRIP)):
            for k, v in c.items():
                counts[k][i * rows:(i + 1) * rows] = v
            for k, v in chk.items():
                checks[k] += v
    return {k: to_windsat(v) for k, v in counts.items()}, checks, time.time() - t0


def derived_fields(c):
    """Derived float32 fractions (DERIVED) from the counts."""
    f = {k: c[k].astype(np.float64) for k in COUNTS}
    land = f["gwp_n_obs"] + f["gwp_n_gap"] + f["gwp_n_outside"]
    domain = f["gwp_n_obs"] + f["gwp_n_gap"]
    water = f["gwp_n_water_obs"] + f["gwp_n_water_gap"]

    def ratio(num, den, ok=True):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((den > 0) & ok, num / den, np.nan).astype(np.float32)

    return {"gwp_swf": ratio(water, land, coverage_mask()),
            "gwp_obs_frac": ratio(f["gwp_n_obs"], domain),
            "gwp_rel_mean": ratio(f["gwp_rel_sum"], domain),
            "gwp_gapfilled_water_frac": ratio(f["gwp_n_water_gap"], water),
            "gwp_land_frac": (land / CELL_PIXELS).astype(np.float32)}


def build_dataset(counts, checks, day, meta):
    """xarray Dataset of one day: counts + derived fields, with attributes. meta: global attrs."""
    data = {**counts, **derived_fields(counts)}
    ds = xr.Dataset(coords={"lat": ("lat", LAT.astype(np.float32), {"units": "degrees_north",
                                                                    "standard_name": "latitude"}),
                            "lon": ("lon", LON.astype(np.float32), {"units": "degrees_east",
                                                                   "standard_name": "longitude"}),
                            "time": np.datetime64(day.isoformat(), "ns")})
    for k, (dtype, long_name, units, definition) in COUNTS.items():
        ds[k] = (("lat", "lon"), data[k].astype(dtype),
                 {"long_name": long_name, "units": units, "definition": definition})
    for k, (long_name, units, definition) in DERIVED.items():
        ds[k] = (("lat", "lon"), data[k], {"long_name": long_name, "units": units, "definition": definition})
    ds.attrs = {
        "title": "DLR Global WaterPack daily, aggregated to the 0.25 deg WindSat grid",
        "source": "DLR Global WaterPack (GWP_P1D), daily, 250 m; Klein et al. (2017), "
                  "Remote Sensing of Environment 198, 345-362, doi:10.1016/j.rse.2017.06.045; CC-BY 4.0",
        "date": day.isoformat(),
        "grid": "RSS WindSat 0.25 deg map grid: 1440 x 720, rows south -> north, lon 0..360 (windsat_grid.py)",
        "aggregation": "exact 120 x 120 block counts of the 1/480 deg pixels (no reprojection)",
        "coverage": f"GWP maps water only in {COVERAGE_LAT:g}S..{COVERAGE_LAT:g}N: gwp_swf is NaN outside",
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **{f"check_{k}": int(v) for k, v in checks.items()},
        **meta,
    }
    return ds


def write_dataset(ds, path, complevel=4):
    """Write to <path>.part (zlib + shuffle, one chunk per variable), then rename. Returns MB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    enc = {k: {"zlib": True, "complevel": complevel, "shuffle": True, "chunksizes": (NLAT, NLON)}
           for k in VARIABLES}
    for k in DERIVED:
        enc[k]["_FillValue"] = np.float32(np.nan)
    for k in COUNTS:
        enc[k]["_FillValue"] = None
    ds.to_netcdf(part, encoding=enc, engine="netcdf4")
    part.replace(path)
    return path.stat().st_size / 1e6


def output_problems(path):
    """List of problems of a written daily file (empty list = valid)."""
    try:
        with xr.open_dataset(path, engine="netcdf4", mask_and_scale=True) as ds:
            missing = [k for k in VARIABLES if k not in ds]
            if missing:
                return [f"missing variables {missing}"]
            if ds.sizes.get("lat") != NLAT or ds.sizes.get("lon") != NLON:
                return [f"unexpected shape {dict(ds.sizes)}"]
            c = {k: ds[k].values.astype(np.int64) for k in COUNTS}
            swf = ds["gwp_swf"].values
            checks = {k: ds.attrs.get(f"check_{k}") for k in FATAL_CHECKS}
    except Exception as exc:
        return [f"does not open: {type(exc).__name__}: {exc}"]
    problems = []
    total = c["gwp_n_obs"] + c["gwp_n_gap"] + c["gwp_n_outside"] + c["gwp_n_ocean"]
    if (bad := int((total != CELL_PIXELS).sum())):
        problems.append(f"{bad} cells whose obs counts do not add up to {CELL_PIXELS}")
    if (bad := int((c["gwp_n_water_obs"] > c["gwp_n_obs"]).sum() + (c["gwp_n_water_gap"] > c["gwp_n_gap"]).sum())):
        problems.append(f"{bad} cells with more water than domain pixels")
    if (bad := int((c["gwp_rel_sum"] > 100 * (c["gwp_n_obs"] + c["gwp_n_gap"])).sum())):
        problems.append(f"{bad} cells with mean reliability > 100")
    if (bad := int(((swf < 0) | (swf > 1)).sum())):
        problems.append(f"{bad} cells with gwp_swf outside [0, 1]")
    if (bad := int(np.isfinite(swf[~coverage_mask()]).sum())):
        problems.append(f"{bad} cells with gwp_swf outside 70S..70N")
    if any(v is None or int(v) != 0 for v in checks.values()):
        problems.append(f"nonzero or missing fatal checks {checks}")
    return problems
