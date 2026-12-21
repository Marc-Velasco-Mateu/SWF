"""Daily harmonisation of WindSat, LPDR and static land cover on the project's 0.25 deg grid.

Production logic shared by scripts/run_harmonisation.py (one day per Slurm array task) and
notebooks/03_Harmonisation.ipynb (single-day test), so both run exactly the same code. It is a
cleaned-up port of the MSc thesis notebook (1-Data_preprocessing.ipynb, sections 0.3 and 3, in
the thesis repository https://github.com/marcvem2AED/TFM_MCD_MarcVelascoMateu); the differences are listed in the docstrings and in the README written next to the data.

Target grid: the RSS WindSat daily map grid (windsat_grid.py): 1440 x 720 cells, longitude
0.125..359.875 E, latitude -89.875..89.875 N, rows south -> north.

Pipeline for one day (harmonise_day):
  1. Input paths from the config; a day without a required input is skipped (not an error).
  2. LPDR data + QA GeoTIFFs (EASE-Grid v1, 25 km) reprojected in memory to the target grid,
     nearest neighbour by default (thesis: gdal.Warp, resampleAlg="near"); fill -> NaN.
  3. WindSat: one node (swath_sector) and look per pass, the configured bands, V/H, and the
     ERA5 fields collocated by RSS (windsat.era5_vars: skin temperature, TCWV, 2 m air temperature).
  4. Overpass matching: each pass pairs one LPDR overpass with one WindSat node.
  5. Physics features from the thesis: atmospheric corrections, emissivity, LUT reference land
     emissivity and SWF (De Lannoy et al., 2016; LUT part skipped if no LUT path is set).
  6. QC masks (LPDR QA bits, WindSat quality_flag bits), stored as 0/1 variables.
  7. Frequency/polarisation unravelled into flat variables (tbtoa19H, ...), passes stacked on a
     "pass" dimension, static land cover added (GLWD v2, IGBP, ESA CCI with an automatic
     orientation check), written as compressed NetCDF-4.

Placeholder:
  TODO(L2PAD): reprojection backend "l2pad" (CIMR L2PAD utility, not in the repository yet).

All functions take their settings as arguments (the parsed config dict); there are no paths
and no global state in this module.
"""

import hashlib
import os
import resource
import sys
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import yaml
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_dilation

from windsat_grid import LAT, LON, NLAT, NLON, RES

# The project package (src/swf) is not installed in the environment: make it importable
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from swf.landcover import (ESA_GROUP_FILL, ESA_GROUPS, ESA_WATER, esa_class_flag_attrs,  # noqa: E402
                           esa_group, esa_group_flag_attrs, load_esa_legend)

# Warp target: the WindSat grid written north-up from -180 deg (a standard GeoTIFF-style grid);
# to_windsat_layout() turns it into the WindSat layout (south -> north, lon from 0 deg).
WARP_CRS = "EPSG:4326"
WARP_TRANSFORM = from_origin(-180.0, 90.0, RES, RES)
LPDR_QA_VAR = "lpdr_quality_flag"

VAR_ATTRS = {
    "fw": {"long_name": "LPDR fractional open water (snow/ice corrected)", "units": "1"},
    "fwns": {"long_name": "LPDR fractional open water, no snow correction", "units": "1"},
    "Tair": {"long_name": "LPDR air temperature: daily minimum (D pass) / maximum (A pass)", "units": "K"},
    "PWV": {"long_name": "LPDR precipitable water vapour", "units": "mm"},
    "VOD": {"long_name": "LPDR vegetation optical depth", "units": "Np"},
    "VOD_norm": {"long_name": "LPDR VOD normalised to [0, 1] (VOD / vod_raw_max)", "units": "1"},
    "vsm": {"long_name": "LPDR volumetric soil moisture", "units": "cm3 cm-3"},
    "VPD": {"long_name": "LPDR vapour pressure deficit", "units": "Pa"},
    LPDR_QA_VAR: {"long_name": "LPDR QA bit flags (reprojected, nearest)", "units": "1",
                  "comment": "255 = outside the retrieval domain / no data"},
    "lpdr_qc_ok": {"long_name": "1 where no LPDR QA bad bit is set", "units": "1"},
    "ws_quality_flag": {"long_name": "WindSat 32-bit quality control flag", "units": "1"},
    "windsat_qc_ok": {"long_name": "1 where no WindSat quality_flag bad bit is set", "units": "1"},
    "ws_time": {"long_name": "WindSat observation time", "units": "seconds since 2000-01-01 00:00:00"},
    "ws_local_solar_time": {"long_name": "WindSat observation local solar time", "units": "hours"},
    "tbboa_1st_order": {"long_name": "bottom-of-atmosphere TB, first order (TBtoa - TBup) / tau",
                        "units": "K"},
    "tbboa_de_lannoy": {"long_name": "bottom-of-atmosphere TB, De Lannoy et al. (2016) two-stream",
                        "units": "K"},
    "emiss_de_lannoy": {"long_name": "surface emissivity tbboa_de_lannoy / surtep_ERA5", "units": "1"},
    "ref_land_emis_H": {"long_name": "LUT reference land emissivity, H pol (De Lannoy et al., 2016)",
                        "units": "1"},
    "ref_land_emis_V": {"long_name": "LUT reference land emissivity, V pol (De Lannoy et al., 2016)",
                        "units": "1"},
    "fwns_calculated": {"long_name": "surface water fraction from emissivity (De Lannoy et al., 2016)",
                        "units": "1", "comment": "clipped to [0, 1]"},
    "glwd_class": {"long_name": "GLWD v2 dominant class (0 dryland, 1-33 waterbody/wetland)",
                   "units": "1", "comment": "255 = no data"},
    "glwd_wetland_pct": {"long_name": "GLWD v2 total wetland area of the cell", "units": "percent",
                         "comment": "255 = no data"},
    "igbp_class": {"long_name": "MODIS IGBP majority land cover class", "units": "1",
                   "comment": "0 water, 1-16 land classes, 255 unclassified"},
    "land_mask": {"long_name": "1 where IGBP class is land (1-16)", "units": "1"},
    "coastal_mask": {"long_name": "1 for land cells with an IGBP water cell among their 8 neighbours",
                     "units": "1"},
    # ESA CCI land cover: source, year, version and flag attributes are added in load_landcover
    "esa_cci_class": {"long_name": "ESA CCI land cover class (UN-LCCS legend code)", "units": "1"},
    "esa_cci_group": {"long_name": "ESA CCI land cover group (codes grouped as in swf.landcover.ESA_GROUPS)",
                      "units": "1"},
    "esa_cci_land_mask": {"long_name": "1 where the ESA CCI land mask is land", "units": "1",
                          "flag_values": np.array([0, 1], np.uint8), "flag_meanings": "not_land land",
                          "comment": "From the ESA CCI land mask file, which is exactly class != 210. Class 210 "
                                     "(water) covers both ocean and inland water, so lakes and large rivers are "
                                     "0 (not land) as well as the ocean."},
}
# ERA5 fields of the WindSat file: long_name and units are copied from the source variable in
# select_windsat; these attributes are added to them.
ERA5_SOURCE = "ERA5 collocated by RSS in the WindSat daily TB_TOA maps"
ERA5_FILL = -9999.0
ERA5_INDEPENDENT = ("Independent of LPDR: can replace LPDR {lpdr} as ancillary input in the circularity "
                    "experiment. {note}")
VAR_ATTRS.update({
    "tcwv_ERA5": {"comment": ERA5_INDEPENDENT.format(
        lpdr="PWV", note="kg m-2 is equivalent to mm of precipitable water.")},
    "t2m_ERA5": {"comment": ERA5_INDEPENDENT.format(
        lpdr="Tair", note="Value at the WindSat observation, whereas LPDR Tair is the daily minimum (D pass) "
                          "or maximum (A pass), so a bias between them is expected.")},
})
# Variables with (pol, band) dimensions, unravelled into <name><band><pol>
FREQPOL_VARS = ["tbtoa", "tran", "tbup", "tbdw", "tbboa_1st_order", "tbboa_de_lannoy", "emiss_de_lannoy"]


# ---------------------------------------------------------------------------
# Config, dates and paths
# ---------------------------------------------------------------------------
def load_config(path, repo_root=None):
    """Parse the YAML config. period.start/end become datetime.date objects, and relative LUT
    paths (physics.lut_h / lut_v) are resolved against `repo_root` (default: the parent of the
    config's folder, i.e. the repository root for scripts/harmonisation_config.yaml)."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k in ("start", "end"):
        v = cfg["period"][k]
        cfg["period"][k] = v if isinstance(v, date) else date.fromisoformat(str(v))
    root = Path(repo_root) if repo_root else path.resolve().parent.parent
    for k in ("lut_h", "lut_v"):
        v = cfg.get("physics", {}).get(k)
        if v and not Path(v).is_absolute():
            cfg["physics"][k] = str(root / v)
    return cfg


def config_hash(path):
    """Short SHA-256 of the config file, stored in each output for provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def date_range(cfg):
    """All days of the configured period, both ends included."""
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def date_for_index(cfg, idx):
    """Day of array task `idx` (0 = period start). IndexError outside the period."""
    days = date_range(cfg)
    if not 0 <= idx < len(days):
        raise IndexError(f"index {idx} outside the period (0..{len(days) - 1})")
    return days[idx]


def index_for_date(cfg, day):
    """Array task index of `day`. IndexError outside the period."""
    idx = (day - cfg["period"]["start"]).days
    date_for_index(cfg, idx)
    return idx


def input_paths(cfg, day):
    """{key: Path} of every input of the day: "windsat", "lpdr_<overpass>", "lpdr_<overpass>_qa"."""
    lp, ws = cfg["inputs"]["lpdr"], cfg["inputs"]["windsat"]
    lpdr_dir = Path(lp["dir"].format(year=day.year))
    paths = {"windsat": Path(ws["dir"]) / ws["file"].format(date=day)}
    for p in cfg["passes"]:
        o = p["lpdr_overpass"]
        paths[f"lpdr_{o}"] = lpdr_dir / lp["data"].format(date=day, overpass=o)
        paths[f"lpdr_{o}_qa"] = lpdr_dir / lp["qa"].format(date=day, overpass=o)
    return paths


def missing_inputs(paths):
    """Keys of the inputs whose file does not exist."""
    return [k for k, p in paths.items() if not Path(p).is_file()]


def missing_required(cfg, missing):
    """Missing inputs that make the day impossible (config `required`, matched by key prefix)."""
    return [k for k in missing if any(k == r or k.startswith(f"{r}_") for r in cfg.get("required", []))]


def output_path(cfg, day, out_dir=None):
    """Output file of the day: <out_dir or output.dir>/<subdir>/<filename>."""
    o = cfg["output"]
    return Path(out_dir or o["dir"]) / o.get("subdir", "").format(date=day) / o["filename"].format(date=day)


def peak_rss_mb():
    """Peak resident memory of this process (MB), for sizing Slurm --mem."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---------------------------------------------------------------------------
# Grid and reprojection
# ---------------------------------------------------------------------------
def to_windsat_layout(a):
    """North-up array with columns from -180 deg -> WindSat layout (south -> north, lon from 0 deg).

    Works on the last two axes. Column j of the -180 grid (lon -179.875 + 0.25 j) moves to
    column j + 720 (mod 1440) of the WindSat grid (lon 0.125 + 0.25 k).
    """
    return np.roll(a[..., ::-1, :], NLON // 2, axis=-1)


def resampling_method(cfg, var):
    """Resampling method of an LPDR variable (QA flags are always nearest)."""
    if var == LPDR_QA_VAR:
        return "nearest"
    r = cfg.get("resampling", {})
    return (r.get("overrides") or {}).get(var, r.get("default", "nearest"))


def reproject_to_grid(arr, src_transform, src_crs, method="nearest", src_nodata=None, dst_nodata=None,
                      n_threads=1, backend="rasterio"):
    """Reproject a 2-D array onto the WindSat grid; returns (NLAT, NLON) in WindSat layout.

    backend "rasterio": rasterio.warp.reproject, i.e. the GDAL warp engine the thesis called
    through gdal.Warp (reprojection to EPSG:4326 at 0.25 deg). The thesis warped to a grid
    starting at 0 deg and then fixed the latitudes by negating them; here the warp goes to a
    standard north-up grid from -180 deg and to_windsat_layout() flips and rolls it.
    backend "l2pad": TODO(L2PAD), see _reproject_l2pad.
    """
    if backend == "l2pad":
        return _reproject_l2pad(arr, src_transform, src_crs, method, src_nodata, dst_nodata)
    if backend != "rasterio":
        raise ValueError(f"unknown reprojection backend {backend!r} (use 'rasterio' or 'l2pad')")
    dst = np.full((NLAT, NLON), dst_nodata if dst_nodata is not None else 0, dtype=arr.dtype)
    reproject(source=arr, destination=dst, src_transform=src_transform, src_crs=src_crs,
              src_nodata=src_nodata, dst_transform=WARP_TRANSFORM, dst_crs=WARP_CRS,
              dst_nodata=dst_nodata, resampling=Resampling[method], num_threads=max(1, int(n_threads)))
    return to_windsat_layout(dst)


def _reproject_l2pad(arr, src_transform, src_crs, method, src_nodata, dst_nodata):
    """TODO(L2PAD): reprojection with the CIMR L2PAD utility.

    Add the utility to scripts/ (e.g. scripts/l2pad_reproject.py), import it here and return an
    (NLAT, NLON) array in the WindSat layout (see to_windsat_layout), with dst_nodata where the
    source has no data, so it is a drop-in replacement for the rasterio backend.
    """
    raise NotImplementedError(
        "TODO(L2PAD): the CIMR L2PAD reprojection utility is not in the repository yet. Add it to "
        "scripts/, call it in harmonisation._reproject_l2pad, or set reprojection.backend: rasterio.")


# ---------------------------------------------------------------------------
# LPDR
# ---------------------------------------------------------------------------
def read_lpdr_native(data_path, qa_path, cfg):
    """Raw LPDR data (bands, rows, cols) and QA (rows, cols) on the native EASE-Grid v1.

    Returns a dict with "data", "qa", "transform" and "crs". The files carry no CRS, so the
    config's inputs.lpdr.crs is used when the file has none.
    """
    lp = cfg["inputs"]["lpdr"]
    with rasterio.open(data_path) as src:
        data = src.read()
        transform, crs = src.transform, src.crs or CRS.from_user_input(lp["crs"])
    with rasterio.open(qa_path) as src:
        qa = src.read(1)
        if src.transform != transform:
            raise ValueError(f"{qa_path}: QA grid differs from the data grid")
    return {"data": data, "qa": qa, "transform": transform, "crs": crs}


def _empty_grid(fill, dtype):
    return np.full((NLAT, NLON), fill, dtype=dtype)


def load_lpdr(data_path, qa_path, cfg, n_threads=1):
    """LPDR variables of one overpass on the WindSat grid, as a Dataset (lat, lon).

    Bands are named from inputs.lpdr.bands (band 1 `fw` is kept, unlike the thesis), fill
    (-999) becomes NaN, VOD_norm = VOD / vod_raw_max is added (the thesis overwrote VOD with it)
    and the QA band is reprojected with nearest neighbour (255 = no data). If either path is
    None, all variables are NaN and the QA is 255 (missing input).
    """
    lp = cfg["inputs"]["lpdr"]
    backend = cfg.get("reprojection", {}).get("backend", "rasterio")
    fill, qa_fill = np.float32(lp["fill"]), np.uint8(lp["qa_fill"])
    out = {}
    if data_path is None or qa_path is None:
        for name in lp["bands"].values():
            out[name] = _empty_grid(np.nan, np.float32)
        out[LPDR_QA_VAR] = _empty_grid(qa_fill, np.uint8)
    else:
        nat = read_lpdr_native(data_path, qa_path, cfg)
        for band, name in lp["bands"].items():
            a = reproject_to_grid(nat["data"][int(band) - 1].astype(np.float32), nat["transform"], nat["crs"],
                                  resampling_method(cfg, name), fill, fill, n_threads, backend)
            out[name] = np.where(a <= fill + 1, np.nan, a).astype(np.float32)
        out[LPDR_QA_VAR] = reproject_to_grid(nat["qa"].astype(np.uint8), nat["transform"], nat["crs"],
                                             "nearest", qa_fill, qa_fill, n_threads, backend)
    ds = xr.Dataset({k: (("lat", "lon"), v) for k, v in out.items()}, coords=grid_coords())
    if "VOD" in ds:
        ds["VOD_norm"] = (ds["VOD"] / np.float32(lp["vod_raw_max"])).astype(np.float32)
    return _set_attrs(ds)


# ---------------------------------------------------------------------------
# WindSat
# ---------------------------------------------------------------------------
def grid_coords():
    """CF coordinates of the WindSat grid."""
    return {"lat": ("lat", LAT, {"units": "degrees_north", "long_name": "latitude (cell centre)"}),
            "lon": ("lon", LON, {"units": "degrees_east", "long_name": "longitude (cell centre)"})}


def open_windsat(path):
    """Open a WindSat daily file lazily (times kept as seconds since 2000, fill -> NaN)."""
    ds = xr.open_dataset(path, decode_times=False)
    lat, lon = ds["latitude"].values, ds["longitude"].values
    if not (np.allclose(lat, LAT) and np.allclose(lon, LON)):
        raise ValueError(f"{path}: grid differs from windsat_grid.py")
    return ds


def era5_variables(cfg):
    """{source name: output name} of the ERA5 fields taken from the WindSat file (windsat.era5_vars).

    surtep_ERA5 must be there under its own name: the physics features use it.
    """
    era5 = dict(cfg["windsat"].get("era5_vars") or {"surtep_ERA5": "surtep_ERA5"})
    if era5.get("surtep_ERA5") != "surtep_ERA5":
        raise ValueError("windsat.era5_vars must map surtep_ERA5 to surtep_ERA5 (used by the physics features)")
    return era5


def windsat_land_fraction(ds):
    """WindSat fland_10 as a (lat, lon) array in the WindSat layout: the maximum over nodes and
    looks, NaN where the cell was never observed that day. Reference for the land cover checks."""
    a = ds["fland_10"]
    a = a.transpose("latitude_grid", "longitude_grid", ...).values.reshape(NLAT, NLON, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN cells
        return np.nanmax(a, axis=-1)


def select_windsat(ds, cfg, sector):
    """One node (swath_sector) and look of a WindSat file, loaded, as a Dataset (pol, band, lat, lon).

    tbtoa has 4 polarizations (V, H, S3, S4) on dim `polarization`; tran/tbup/tbdw have V, H on
    `polarization_dual`. Both are selected with the config's pol indices and renamed to `pol`
    (the thesis subset `polarization` on every variable and renamed polarization_dual to
    polarization afterwards). Bands are selected on `frequency_band` and renamed to `band`.
    The ERA5 fields of windsat.era5_vars (per swath_sector only) are renamed to their output
    names, with long_name and units of the source variable; no QC is applied to them.
    """
    w = cfg["windsat"]
    bands, pols = [int(b) for b in w["bands"]], [int(p) for p in w["pols"]]
    node = {"swath_sector": int(sector), "look_direction": int(w["look"])}
    v = {"tbtoa": ds["tbtoa"].isel(node).isel(polarization=pols, frequency_band=bands)}
    for name in ("tran", "tbup", "tbdw"):
        v[name] = (ds[name].isel(node).isel(polarization_dual=pols, frequency_band=bands)
                   .rename(polarization_dual="polarization"))
    v["eia"] = ds["eia"].isel(node).isel(frequency_band=bands)
    v["ws_time"] = ds["time"].isel(node).isel(frequency_band=int(w["time_band"]))
    v["ws_quality_flag"] = ds["quality_flag"].isel(node)
    for name in ("fland_06", "fland_10"):
        v[name] = ds[name].isel(node)
    for src, dst in era5_variables(cfg).items():
        da = ds[src].isel(swath_sector=int(sector))
        v[dst] = da.where(da > ERA5_FILL + 1)            # -9999 fill -> NaN (also if not declared as _FillValue)
        v[dst].attrs = {"long_name": da.attrs.get("long_name", src), "units": da.attrs.get("units", ""),
                        "source": ERA5_SOURCE, "source_variable": src}
    out = xr.Dataset(v)
    out = out.drop_vars([c for c in out.coords])        # no coordinate variables are kept from the file
    for name in out.variables:
        out[name].encoding = {}                         # source chunking/fill must not reach the output
    out = out.rename({"latitude_grid": "lat", "longitude_grid": "lon", "polarization": "pol",
                      "frequency_band": "band"})
    out = out.assign_coords(pol=[str(p) for p in w["pols"].values()],
                            band=[str(b) for b in w["bands"].values()], **grid_coords()).load()
    utc_h = (out["ws_time"] % 86400) / 3600
    out["ws_local_solar_time"] = ((utc_h + out["lon"] / 15) % 24).astype(np.float32)
    return _set_attrs(out)


# ---------------------------------------------------------------------------
# Physics features (thesis, De Lannoy et al., 2016)
# ---------------------------------------------------------------------------
def atmospheric_corrections(ds):
    """Add tbboa_1st_order = (TBtoa - TBup) / tau and the De Lannoy (2016) two-stream TBboa:
    Ts * [TBtoa / tau - (1 + 1/tau) TBup] / (Ts - TBup), with Ts = surtep_ERA5."""
    tau, up, ts = ds["tran"], ds["tbup"], ds["surtep_ERA5"]
    return ds.assign(
        tbboa_1st_order=((ds["tbtoa"] - up) / tau).astype(np.float32),
        tbboa_de_lannoy=(ts * (ds["tbtoa"] / tau - up * (1 + 1 / tau)) / (ts - up)).astype(np.float32))


def emissivity(ds):
    """Add emiss_de_lannoy = tbboa_de_lannoy / surtep_ERA5 (per band and pol)."""
    return ds.assign(emiss_de_lannoy=(ds["tbboa_de_lannoy"] / ds["surtep_ERA5"]).astype(np.float32))


def bin_index(values, edges):
    """Bin of each value for half-open bins [edges[i], edges[i+1]); -1 outside or NaN."""
    values = np.asarray(values)
    idx = np.digitize(values, edges) - 1
    ok = np.isfinite(values) & (values >= edges[0]) & (values < edges[-1])
    return np.where(ok, idx, -1)


def read_lut(path, sm_bins, vod_bins):
    """De Lannoy (2016) LUT CSV (rows = SM bins, columns = VOD bins) as a float array."""
    lut = pd.read_csv(path, index_col=0).to_numpy(dtype=float)
    expected = (len(sm_bins) - 1, len(vod_bins) - 1)
    if lut.shape != expected:
        raise ValueError(f"{path}: LUT shape {lut.shape}, expected {expected} from the bin edges")
    return lut


def lut_lookup(sm, vod, lut, sm_bins, vod_bins):
    """Reference land emissivity of each pixel from its soil moisture and VOD bins.

    NaN where either value is outside the LUT bins. (The thesis indexed the LUT with -1 for an
    out-of-range bin, which picks the last bin, and nulled only pixels with both out of range.)
    """
    i, j = bin_index(sm, sm_bins), bin_index(vod, vod_bins)
    out = np.full(np.shape(sm), np.nan, np.float32)
    ok = (i >= 0) & (j >= 0)
    out[ok] = lut[i[ok], j[ok]]
    return out


def lut_features(ds, cfg):
    """Add ref_land_emis_H/V and fwns_calculated if the LUT paths are set (physics.lut_h / lut_v).

    fwns_calculated = (e_ref_land,H - e_H) / (e_ref_land,H - e_ref_water,H) at band
    physics.swf_band, clipped to [0, 1]. Returns (ds, status string).
    """
    ph = cfg["physics"]
    if not ph.get("lut_h") or not ph.get("lut_v"):
        return ds, "skipped (physics.lut_h / lut_v not set in the config)"
    for pol, key in (("H", "lut_h"), ("V", "lut_v")):
        lut = read_lut(ph[key], ph["sm_bins"], ph["vod_bins"])
        ds[f"ref_land_emis_{pol}"] = (("lat", "lon"), lut_lookup(ds["vsm"].values, ds["VOD_norm"].values,
                                                                 lut, ph["sm_bins"], ph["vod_bins"]))
    ref = ds["ref_land_emis_H"]
    e_h = ds["emiss_de_lannoy"].sel(pol="H", band=str(ph["swf_band"]), drop=True)
    swf = (ref - e_h) / (ref - np.float32(ph["ref_water_emiss_h"]))
    ds["fwns_calculated"] = swf.clip(0, 1).astype(np.float32)
    return ds, f"computed (lut_h={ph['lut_h']}, lut_v={ph['lut_v']})"


def unravel_freqpol(ds, names):
    """Replace each (pol, band) variable by flat variables <name><band><pol> (e.g. tbtoa19H),
    and each (band) variable by <name><band> (e.g. eia19)."""
    new = {}
    for name in names:
        if name not in ds:
            continue
        da = ds[name]
        for b in ds["band"].values:
            if "pol" in da.dims:
                for p in ds["pol"].values:
                    new[f"{name}{b}{p}"] = da.sel(band=b, pol=p, drop=True)
            else:
                new[f"{name}{b}"] = da.sel(band=b, drop=True)
    return ds.drop_vars([n for n in names if n in ds]).assign(new).drop_vars(["band", "pol"])


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------
def bit_mask(flags, bad_bits, fill=None):
    """uint8 mask: 1 where none of `bad_bits` is set (and the value is not `fill`), else 0."""
    f = np.asarray(flags).astype(np.int64)
    bad = np.zeros(f.shape, bool)
    for b in bad_bits:
        bad |= ((f >> int(b)) & 1).astype(bool)
    if fill is not None:
        bad |= f == fill
    return (~bad).astype(np.uint8)


def add_qc(ds, cfg):
    """Add lpdr_qc_ok and windsat_qc_ok; with qc.mask_data, also null the data where they are 0."""
    qc = cfg["qc"]
    ds["lpdr_qc_ok"] = (("lat", "lon"), bit_mask(ds[LPDR_QA_VAR].values, qc["lpdr_qa_bad_bits"],
                                                 fill=cfg["inputs"]["lpdr"]["qa_fill"]))
    ds["windsat_qc_ok"] = (("lat", "lon"), bit_mask(ds["ws_quality_flag"].values, qc["windsat_qf_bad_bits"]))
    if qc.get("mask_data"):
        lpdr_vars = list(cfg["inputs"]["lpdr"]["bands"].values()) + ["VOD_norm"]
        for v in ds.data_vars:
            if ds[v].dtype.kind == "f" and v not in ("ws_time",):
                gate = "lpdr_qc_ok" if v in lpdr_vars else "windsat_qc_ok"
                ds[v] = ds[v].where(ds[gate] == 1)
    return _set_attrs(ds)


# ---------------------------------------------------------------------------
# Overpass matching and assembly
# ---------------------------------------------------------------------------
def pair_pass(lpdr_ds, ws_ds, cfg):
    """Merge one LPDR overpass with one WindSat node on the grid (join="exact", as the thesis)
    and add the physics features and QC masks. Returns (Dataset (lat, lon), LUT status)."""
    ds = xr.merge([ws_ds, lpdr_ds], join="exact", compat="override")
    ds = emissivity(atmospheric_corrections(ds))
    ds, lut_status = lut_features(ds, cfg)
    ds = add_qc(ds, cfg)
    ds = unravel_freqpol(ds, FREQPOL_VARS + ["eia"])
    return ds, lut_status


def orient_array(a, flip_ns=False, roll_180=False):
    """Stored 0.25 deg array -> WindSat layout: flip_ns if its rows are north -> south, roll_180
    if its columns start at -180 deg."""
    a = a[::-1] if flip_ns else a
    return np.roll(a, NLON // 2, axis=1) if roll_180 else a


def orientation_scores(stored_land, ref_land, valid):
    """Agreement (fraction of `valid` cells) between a stored land mask, oriented with each of the
    four (flip_ns, roll_180) combinations, and a reference land mask in the WindSat layout."""
    return {(f, r): float((orient_array(stored_land, f, r)[valid] == ref_land[valid]).mean())
            for f in (False, True) for r in (False, True)}


def check_orientation(key, stored_land, ref_land, valid, orientation, ref_name):
    """Raise ValueError if the configured orientation of `key` is not the best of the four
    combinations against the reference land mask; otherwise return a one-line summary."""
    scores = orientation_scores(stored_land, ref_land, valid)
    conf = (bool(orientation.get("flip_ns")), bool(orientation.get("roll_180")))
    best = max(scores, key=scores.get)
    table = ", ".join(f"flip_ns={f} roll_180={r}: {100 * s:.1f} %" for (f, r), s in scores.items())
    if scores[conf] < scores[best]:
        raise ValueError(f"{key}: configured orientation flip_ns={conf[0]} roll_180={conf[1]} is not the best "
                         f"against {ref_name} ({table}). Fix inputs.landcover.orientation.{key} in the config.")
    second = max(s for k, s in scores.items() if k != conf)
    return (f"checked against {ref_name}: {100 * scores[conf]:.1f} % agreement on {int(valid.sum())} cells "
            f"(best of the 4 flip/roll combinations; next best {100 * second:.1f} %)")


def load_landcover(cfg, fland=None):
    """Static land cover on the WindSat grid, as a Dataset (lat, lon).

    GLWD v2 replaces the thesis's GLWD v1 HDF5 files. The thesis added a coastal class (34) to
    the GLWD classes; here the coastal cells are a separate flag, coastal_mask: land cells (IGBP
    1-16) with an IGBP water cell (class 0) among their 8 neighbours (binary dilation, wrapping
    around in longitude).

    ESA CCI land cover (year inputs.landcover.esa_cci_year): esa_cci_class (UN-LCCS code),
    esa_cci_group (swf.landcover.ESA_GROUPS) and esa_cci_land_mask. The orientation of both ESA
    rasters is checked against a reference land mask: WindSat `fland` >= 0.5 where observed (a
    (lat, lon) land fraction from windsat_land_fraction) if given, else the IGBP land mask.
    """
    lc = cfg["inputs"]["landcover"]

    def orient(a, key):
        if a.shape != (NLAT, NLON):
            raise ValueError(f"{key}: shape {a.shape}, expected {(NLAT, NLON)}")
        return orient_array(a, **lc["orientation"][key])

    with rasterio.open(lc["glwd_main"]) as r:
        glwd_main = orient(r.read(1), "glwd_main")
    with rasterio.open(lc["glwd_pct"]) as r:
        glwd_pct = orient(r.read(1), "glwd_pct")
    with netCDF4.Dataset(lc["igbp"]) as nc:
        nc.set_auto_mask(False)
        igbp = orient(np.asarray(nc[lc["igbp_variable"]][:]).astype(np.uint8), "igbp")

    land = (igbp != 0) & (igbp != 255)
    water = igbp == 0
    padded = np.pad(water, ((1, 1), (1, 1)), mode="wrap")
    padded[0, :] = padded[-1, :] = False                          # no wrap across the poles
    near_water = binary_dilation(padded, structure=np.ones((3, 3), bool))[1:-1, 1:-1]
    ds = xr.Dataset({"glwd_class": (("lat", "lon"), glwd_main.astype(np.uint8)),
                     "glwd_wetland_pct": (("lat", "lon"), glwd_pct.astype(np.uint8)),
                     "igbp_class": (("lat", "lon"), igbp),
                     "land_mask": (("lat", "lon"), land.astype(np.uint8)),
                     "coastal_mask": (("lat", "lon"), (land & near_water).astype(np.uint8))},
                    coords=grid_coords())
    ds = _set_attrs(ds)
    return ds.merge(load_esa_cci(cfg, ref_land=land if fland is None else None, fland=fland))


def load_esa_cci(cfg, ref_land=None, fland=None):
    """ESA CCI land cover variables (lat, lon): esa_cci_class, esa_cci_group, esa_cci_land_mask.

    The orientation of the class map (as class != 210) and of the land mask file is checked
    against WindSat fland >= 0.5 (where finite) if `fland` is given, else against `ref_land`
    (the IGBP land mask, all cells); a wrong configured orientation raises ValueError.
    """
    lc = cfg["inputs"]["landcover"]
    legend = load_esa_legend(lc["esa_cci_legend"])
    with rasterio.open(lc["esa_cci"]) as r:
        esa_raw = r.read(1)
    with rasterio.open(lc["esa_cci_landmask"]) as r:
        esa_land_raw = r.read(1) == 1                              # NaN / 0 -> not land
    for key, a in (("esa_cci", esa_raw), ("esa_cci_landmask", esa_land_raw)):
        if a.shape != (NLAT, NLON):
            raise ValueError(f"{key}: shape {a.shape}, expected {(NLAT, NLON)}")
    if esa_raw.dtype != np.uint8:
        raise ValueError(f"esa_cci: dtype {esa_raw.dtype}, expected uint8 UN-LCCS codes")

    if fland is not None:
        ref, valid, ref_name = np.asarray(fland) >= 0.5, np.isfinite(fland), "WindSat fland_10 >= 0.5"
    elif ref_land is not None:
        ref, valid, ref_name = np.asarray(ref_land, bool), np.ones((NLAT, NLON), bool), "the IGBP land mask"
    else:
        raise ValueError("load_esa_cci needs fland or ref_land for the orientation check")
    checks = {key: check_orientation(key, stored, ref, valid, lc["orientation"][key], ref_name)
              for key, stored in (("esa_cci", esa_raw != ESA_WATER), ("esa_cci_landmask", esa_land_raw))}

    esa = orient_array(esa_raw, **lc["orientation"]["esa_cci"])
    esa_land = orient_array(esa_land_raw, **lc["orientation"]["esa_cci_landmask"])
    unknown = sorted(set(np.unique(esa).tolist()) - set(legend))
    if unknown:
        raise ValueError(f"esa_cci: codes {unknown} are not in the legend {lc['esa_cci_legend']}")

    year, version = int(lc["esa_cci_year"]), str(lc["esa_cci_version"])
    common = {"source": f"ESA CCI / C3S global land cover {year} ({version}), on the 0.25 deg WindSat grid",
              "year": year, "version": version,
              "comment_period": f"Map year {year}, which differs from the data period "
                                f"{cfg['period']['start']}..{cfg['period']['end']}"}
    groups = "; ".join(f"{i} {name}: {', '.join(str(c) for c in codes)}"
                       for i, (name, (codes, _)) in enumerate(ESA_GROUPS.items()))
    ds = xr.Dataset({"esa_cci_class": (("lat", "lon"), esa.astype(np.uint8)),
                     "esa_cci_group": (("lat", "lon"), esa_group(esa)),
                     "esa_cci_land_mask": (("lat", "lon"), esa_land.astype(np.uint8))},
                    coords=grid_coords())
    ds = _set_attrs(ds)
    ds["esa_cci_class"].attrs.update(esa_class_flag_attrs(legend), **common, source_file=str(lc["esa_cci"]),
                                     legend_file=str(lc["esa_cci_legend"]), orientation_check=checks["esa_cci"])
    ds["esa_cci_group"].attrs.update(esa_group_flag_attrs(), **common,
                                     comment=f"group: ESA codes. {groups}. {ESA_GROUP_FILL} = code without group")
    ds["esa_cci_land_mask"].attrs.update(**common, source_file=str(lc["esa_cci_landmask"]),
                                         orientation_check=checks["esa_cci_landmask"])
    return ds


def harmonise_day(day, cfg, n_threads=1, landcover=None, provenance=None):
    """Harmonise one day. Returns (Dataset or None, report dict).

    The Dataset has dims (time=1, pass, lat, lon) for the daily variables and (lat, lon) for
    land cover. It is None if a required input is missing (report["skipped"] = True); a missing
    LPDR file of one pass only leaves that pass's LPDR variables as NaN (report["missing"]).
    `landcover` (from load_landcover) can be passed to avoid re-reading it (otherwise it is read
    and its ESA orientation checked against the day's WindSat fland_10); `provenance` is a
    dict of extra global attributes (e.g. git commit, config hash).
    """
    paths = input_paths(cfg, day)
    missing = missing_inputs(paths)
    report = {"date": str(day), "inputs": {k: str(p) for k, p in paths.items()}, "missing": missing,
              "skipped": False, "timings_s": {}}
    req = missing_required(cfg, missing)
    if req:
        report.update(skipped=True, reason=f"missing required input(s): {', '.join(req)}")
        return None, report

    t0 = datetime.now()
    passes, lut_status = [], None
    ws = open_windsat(paths["windsat"])
    try:
        # Land cover; the ESA orientation is checked against this day's WindSat land fraction
        lc = landcover if landcover is not None else load_landcover(cfg, fland=windsat_land_fraction(ws))
        report["timings_s"]["landcover"] = (datetime.now() - t0).total_seconds()
        for p in cfg["passes"]:
            o = p["lpdr_overpass"]
            t = datetime.now()
            have_lpdr = f"lpdr_{o}" not in missing and f"lpdr_{o}_qa" not in missing
            lpdr = load_lpdr(paths[f"lpdr_{o}"] if have_lpdr else None,
                             paths[f"lpdr_{o}_qa"] if have_lpdr else None, cfg, n_threads)
            report["timings_s"][f"lpdr_{p['name']}"] = (datetime.now() - t).total_seconds()
            t = datetime.now()
            wsd = select_windsat(ws, cfg, p["windsat_sector"])
            report["timings_s"][f"windsat_{p['name']}"] = (datetime.now() - t).total_seconds()
            t = datetime.now()
            pds, lut_status = pair_pass(lpdr, wsd, cfg)
            report["timings_s"][f"pair_{p['name']}"] = (datetime.now() - t).total_seconds()
            passes.append(pds)
    finally:
        ws.close()

    names = [p["name"] for p in cfg["passes"]]
    ds = xr.concat(passes, dim="pass", join="exact").assign_coords(**{"pass": names})
    ds = ds.expand_dims(time=pd.DatetimeIndex([pd.Timestamp(day)]))
    ds = xr.merge([ds, lc], join="exact")
    ds["pass"].attrs.update(long_name="overpass pair",
                            comment="; ".join(f"{p['name']}: LPDR {p['lpdr_overpass']} + WindSat swath_sector "
                                              f"{p['windsat_sector']}" for p in cfg["passes"]))
    report["lut_features"] = lut_status
    ds.attrs = global_attributes(cfg, day, report, provenance)
    report["timings_s"]["total"] = (datetime.now() - t0).total_seconds()
    return ds, report


def global_attributes(cfg, day, report, provenance=None):
    """Global attributes: description, grid, methods and provenance of one daily file."""
    res = cfg.get("resampling", {})
    lc_cfg = cfg["inputs"]["landcover"]
    attrs = {
        "title": f"SWF harmonised WindSat + LPDR + land cover on the 0.25 deg WindSat grid, {day}",
        "date": str(day),
        "grid": "WindSat 0.25 deg, 1440 x 720, lon 0.125..359.875 E, lat -89.875..89.875 N (south -> north)",
        "sources": "RSS WindSat daily TB maps V01.0 (unfiltered), with collocated ERA5 fields; "
                   "LPDR v3.1 (Du & Kimball, NTSG); GLWD v2 (Lehner et al., 2025); MODIS IGBP land cover; "
                   f"ESA CCI / C3S land cover {lc_cfg['esa_cci_year']} ({lc_cfg['esa_cci_version']})",
        "esa_cci_landcover": f"ESA CCI / C3S land cover map of {lc_cfg['esa_cci_year']} "
                             f"({lc_cfg['esa_cci_version']}): the map year differs from the data period "
                             f"{cfg['period']['start']}..{cfg['period']['end']}",
        "era5_ancillary": f"{', '.join(f'{d} (from {s})' for s, d in era5_variables(cfg).items())}: {ERA5_SOURCE}, "
                          "per pass, no QC applied. Independent of LPDR, so tcwv_ERA5 and t2m_ERA5 can replace "
                          "LPDR PWV and Tair in the circularity experiment",
        "passes": "; ".join(f"{p['name']}: LPDR {p['lpdr_overpass']} + WindSat swath_sector {p['windsat_sector']}, "
                            f"look {cfg['windsat']['look']}" for p in cfg["passes"]),
        "reprojection_backend": cfg.get("reprojection", {}).get("backend", "rasterio"),
        "lpdr_resampling": f"default {res.get('default', 'nearest')}, overrides {res.get('overrides') or {}}, "
                           f"QA nearest",
        "lpdr_qa_bad_bits": str(cfg["qc"]["lpdr_qa_bad_bits"]),
        "windsat_qf_bad_bits": str(cfg["qc"]["windsat_qf_bad_bits"]),
        "qc_mask_data": str(bool(cfg["qc"].get("mask_data"))),
        "lut_features": str(report.get("lut_features")),
        "input_files": "; ".join(f"{k}={v}" for k, v in report["inputs"].items() if k not in report["missing"]),
        "missing_inputs": ", ".join(report["missing"]) or "none",
        "history": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} scripts/harmonisation.py",
    }
    if attrs["reprojection_backend"] == "rasterio":
        attrs["todo"] = ("TODO(L2PAD): LPDR reprojected with GDAL warp (rasterio) until the CIMR L2PAD "
                         "utility is added")
    attrs.update({k: str(v) for k, v in (provenance or {}).items()})
    return attrs


def _set_attrs(ds):
    for v in ds.data_vars:
        if v in VAR_ATTRS:
            ds[v].attrs.update(VAR_ATTRS[v])
    return ds


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def encoding_for(ds, complevel=4):
    """NetCDF encoding: zlib on every variable, NaN fill for floats, no fill for integer flags."""
    enc = {}
    for v in ds.data_vars:
        e = {"zlib": True, "complevel": int(complevel)}
        e["_FillValue"] = np.float32(np.nan) if ds[v].dtype == np.float32 else (
            np.nan if ds[v].dtype.kind == "f" else None)
        enc[v] = e
    enc["time"] = {"units": "days since 1970-01-01", "calendar": "standard"}
    return enc


def write_dataset(ds, path, complevel=4):
    """Write to <path>.part and rename, so a final file is always complete. Returns the size (MB).

    Folders are created as needed (e.g. the per-year folder of the shared databases disk).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    ds = ds.copy()
    for v in ds.variables:
        ds[v].encoding = {}
    ds.to_netcdf(part, engine="netcdf4", format="NETCDF4", encoding=encoding_for(ds, complevel))
    os.replace(part, path)
    return path.stat().st_size / 1e6


def is_valid_output(path):
    """True if the file exists and opens as NetCDF with the expected grid size."""
    try:
        with netCDF4.Dataset(path) as nc:
            return len(nc.dimensions["lat"]) == NLAT and len(nc.dimensions["lon"]) == NLON
    except Exception:
        return False


def readme_text(cfg, provenance=None, n_days=None):
    """Markdown README of the published dataset (written next to the daily folder)."""
    o, ph, lc = cfg["output"], cfg["physics"], cfg["inputs"]["landcover"]
    lut = "computed" if ph.get("lut_h") and ph.get("lut_v") else "NOT computed (LUT paths not set)"
    prov = "\n".join(f"- {k}: {v}" for k, v in (provenance or {}).items())
    return f"""# SWF harmonised dataset (WindSat + ERA5 + LPDR + land cover, 0.25 deg, daily)

Produced by the SWF project (`scripts/run_harmonisation.py`, logic in `scripts/harmonisation.py`,
settings in `scripts/harmonisation_config.yaml`). One NetCDF-4 file per day:

    {o['dir']}/{o.get('subdir', '')}/{o['filename']}

Period: {cfg['period']['start']} .. {cfg['period']['end']}{f' ({n_days} daily files)' if n_days else ''}.
Days without a WindSat file have no output.

## Grid
RSS WindSat 0.25 deg grid: 1440 x 720, `lon` 0.125..359.875 E, `lat` -89.875..89.875 N (rows south -> north).

## Dimensions
- `time` (1), `pass` ({', '.join(p['name'] for p in cfg['passes'])}), `lat`, `lon`.
- Each pass pairs one LPDR overpass with one WindSat node:
{chr(10).join(f"  - {p['name']}: LPDR `{p['lpdr_overpass']}` + WindSat swath_sector {p['windsat_sector']}" for p in cfg['passes'])}

## Variables
- WindSat (look {cfg['windsat']['look']}): `tbtoa<band><pol>`, `tran`, `tbup`, `tbdw`, `eia<band>`,
  `fland_06`, `fland_10`, `ws_quality_flag`, `ws_time` (s since 2000-01-01), `ws_local_solar_time`;
  bands {', '.join(str(b) for b in cfg['windsat']['bands'].values())}, pols {', '.join(cfg['windsat']['pols'].values())}.
- ERA5 fields collocated by RSS in the WindSat files, per pass, no QC applied:
  {', '.join(f'`{d}` (`{s}`)' for s, d in era5_variables(cfg).items())}. `tcwv_ERA5` is the total column water
  vapour (kg m-2 = mm), `t2m_ERA5` the 2 m air temperature (K). They are independent of LPDR, so they can
  replace LPDR `PWV` and `Tair` in the circularity experiment (LPDR `Tair` is a daily minimum (D) or
  maximum (A), not an instantaneous value).
- LPDR v3.1 reprojected from EASE-Grid v1 25 km ({cfg.get('reprojection', {}).get('backend')} backend,
  {cfg.get('resampling', {}).get('default', 'nearest')} resampling): {', '.join(cfg['inputs']['lpdr']['bands'].values())},
  `VOD_norm`, `lpdr_quality_flag`.
- Physics (De Lannoy et al., 2016): `tbboa_1st_order*`, `tbboa_de_lannoy*`, `emiss_de_lannoy*`;
  LUT-based `ref_land_emis_H/V`, `fwns_calculated`: {lut}.
- QC: `lpdr_qc_ok` (QA bad bits {cfg['qc']['lpdr_qa_bad_bits']}), `windsat_qc_ok` (quality_flag bad bits
  {cfg['qc']['windsat_qf_bad_bits']}); data are {'nulled where QC fails' if cfg['qc'].get('mask_data') else 'not masked'}.
- Static land cover: `glwd_class`, `glwd_wetland_pct` (GLWD v2), `igbp_class`, `land_mask`, `coastal_mask`
  (IGBP); `esa_cci_class` (UN-LCCS code, names in `flag_meanings`), `esa_cci_group` (grouped classes;
  flooded vegetation 160-180 and water 210 are groups of their own), `esa_cci_land_mask` (ESA CCI land
  mask; class 210 covers both ocean and inland water).
- The ESA CCI land cover map is of **{lc['esa_cci_year']}** ({lc['esa_cci_version']}), which differs from the data
  period ({cfg['period']['start']} .. {cfg['period']['end']}).

## Status / known placeholders
- TODO(L2PAD): LPDR is reprojected with GDAL warp (rasterio) until the CIMR L2PAD utility is added.
- LUT features are {lut}; open-water reference emissivity (18.7 GHz H) {ph['ref_water_emiss_h']}.
- LPDR QA bit meanings still to be verified against the LPDR v3 user guide.

## Provenance
{prov or '- see the global attributes of each file'}
"""
