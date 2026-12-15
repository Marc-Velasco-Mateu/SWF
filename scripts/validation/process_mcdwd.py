#!/usr/bin/env python
"""Download one day of MCDWD_L3 C61 (MODIS daily flood/water product, 250 m) and aggregate it
to the project's 0.25 deg grid.

MCDWD_L3 collection 61 is distributed by LAADS DAAC as one HDF4-EOS file per tile and day, MCDWD_L3.A{YYYY}{DOY}.h{HH}v{VV}.061.{production}.hdf (~290 tiles, ~4 GB per
day), under https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/61/MCDWD_L3/{YYYY}/{DOY}/.
The collection is not in NASA CMR (only the NRT collections from 2021 on are, checked
2026-12-14), so earthaccess search cannot be used. Instead, the tiles are taken from the
public LAADS listing {DOY}.json and downloaded with an Earthdata-authenticated session from
earthaccess (credentials from ~/.netrc). Without valid credentials, LAADS answers with the
Earthdata login page (HTML, status 200).

Layers (EOS grid Grid_Water_Composite, from a real file, MCDWD_L3.A2018196.h18v04.061.*.hdf;
GDAL names HDF4_EOS:EOS_GRID:"<file>":Grid_Water_Composite:<name>):
    Flood_1Day_250m, FloodCS_1Day_250m, Flood_2Day_250m, Flood_3Day_250m   flood classes
    WaterCounts_{1Day,2Day,3Day}_250m, WaterCountsCS_1Day_250m,
    ValidCounts_{1Day,2Day,3Day}_250m, ValidCountsCS_1Day_250m,
    TotalCounts_{1Day,2Day,3Day}_250m                                      counts (not used)

Steps for --date:
  1. Skip the day if its output NetCDF already exists and opens.
  2. Download all tiles into {tmp-root}/{YYYY-MM-DD}/ with the shared logic of
     ../download_utils.py (valid files skipped, .part files, Content-Length check, report in
     logs/mcdwd_missing_<date>_<date>.txt). Only transient network errors (timeouts,
     connection errors, HTTP 5xx/429) are retried, up to 3 times. Each file is validated,
     and two errors abort the whole run at once, without retries:
       a. the file is not HDF4 (magic bytes 0e031301 missing): almost always the Earthdata
          login page, i.e. a credentials / LAADS authorization problem (also HTTP 401/403);
       b. the file is HDF4 but the flood layer of --composite is missing: the available
          subdatasets are printed.
  3. Resolve the flood layer of --composite (COMPOSITE_SDS below) by exact name in the
     subdataset list. On the first tile, check the georeferencing read from the EOS grid
     subdataset (stop if the geotransform is the identity), and log its CRS, transform and
     bounds (compared with the 10 x 10 deg lat/lon tile expected from hXXvYY).
  4. Count pixels per 0.25 deg cell (../modis_sinusoidal.py; one tile per process, the
     number of processes from SLURM_CPUS_PER_TASK). Flood layer values:
         0 no water -> land;  1 surface water, 2 recurring flood, 3 flood -> water;
         255 insufficient data -> invalid (any other value is also invalid and logged).
  5. Write {out-dir}/swf_ref_mcdwd_{composite}_{YYYYMMDD}_025deg.nc with
         swf_ref_mcdwd  = water pixels / valid pixels   (NaN where no valid pixel)
         valid_frac     = valid pixels / total pixels   (NaN where the cell has no MCDWD pixel)
         n_valid_pixels = valid pixels
     on the WindSat grid with a time dimension of length 1. No ocean/coastal/Arctic masks
     are applied (they are not defined yet in the project).
  6. Delete the day's temporary folder with the raw HDF files. It is kept if any step fails,
     so a re-run only downloads what is missing.

Use --inspect to download only the first tile of the day, print its SDS names and the
flood layer's metadata, and exit. For tests, --download-only stops after step 2 and the
georeferencing check of step 3 (raw files kept, existing output ignored), and --keep-raw
skips step 6.

Exit code is 0 if the day was processed or skipped, 1 otherwise.

Example:
    SLURM_CPUS_PER_TASK=4 python -u scripts/validation/process_mcdwd.py --date 2018-07-01 --composite 2day
"""

import argparse
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path

import earthaccess
import netCDF4
import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/, for shared modules
from download_utils import (FatalDownloadError, log, run_downloads, set_session_factory,  # noqa: E402
                            setup_umask, summarize)
from modis_sinusoidal import NCELLS, check_georef, count_tile, find_subdataset, list_subdatasets  # noqa: E402
from windsat_grid import LAT, LON, NLAT, NLON  # noqa: E402

LAADS_URL = "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/61/MCDWD_L3/{d:%Y}/{d:%j}"
DEFAULT_TMP = "/data/users/mvelasco/watermint/validation/mcdwd/tmp"
DEFAULT_OUT = "/data/users/mvelasco/watermint/validation/reference_025/mcdwd"

HDF4_MAGIC = bytes.fromhex("0e031301")
EOS_GRID = "Grid_Water_Composite"
# --composite -> SDS name of its flood layer in EOS_GRID (exact names, from a real C61 file)
COMPOSITE_SDS = {
    "1day": "Flood_1Day_250m",
    "1day_cs": "FloodCS_1Day_250m",         # 1-day, cloud-shadow masked
    "2day": "Flood_2Day_250m",
    "3day": "Flood_3Day_250m",
}
LAND_VALUES = (0,)                  # no water
WATER_VALUES = (1, 2, 3)            # surface water, recurring flood, flood
INVALID = 255                       # insufficient data
LISTING_RETRIES = 3
TRANSIENT = (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError)


def sds_key(sds_name):
    """Suffix of the GDAL subdataset name, matched exactly: '<EOS grid>:<SDS name>'."""
    return f"{EOS_GRID}:{sds_name}"


def mcdwd_validator(sds_name):
    """Validation of a downloaded tile for the flood layer `sds_name`.

    Raises FatalDownloadError (the run is aborted, no retries) if
      a. the file does not start with the HDF4 magic bytes (an HTML login page, usually), or
      b. it is HDF4 but has no subdataset ending in ':Grid_Water_Composite:<sds_name>'.
    Returns False (failed, not retried) if it has the magic bytes but GDAL cannot open it.
    """
    def validate(path):
        name = os.path.basename(path).removesuffix(".part")
        with open(path, "rb") as f:
            head = f.read(200)
        if head[:4] != HDF4_MAGIC:
            raise FatalDownloadError(
                f"{name} is not an HDF4 file (first bytes {head[:4].hex()}, expected {HDF4_MAGIC.hex()}; "
                f"starts with {head[:80].decode('latin-1')!r}). This is almost certainly the Earthdata "
                f"login page: check ~/.netrc and that the LAADS DAAC application is authorized in your "
                f"Earthdata profile.")
        try:
            subs = list_subdatasets(path)
        except Exception as exc:
            log(f"{name}: HDF4 magic bytes present but GDAL cannot open it: {exc}")
            return False
        try:
            find_subdataset(path, sds_key(sds_name), exact=True, subdatasets=subs)
        except ValueError:
            raise FatalDownloadError(
                f"{name} is a valid HDF4 file but has no subdataset '...:{sds_key(sds_name)}'. "
                f"Available subdatasets:\n    " + "\n    ".join(subs)) from None
        return True
    return validate


def is_valid_netcdf(path):
    try:
        with netCDF4.Dataset(path, "r"):
            return True
    except Exception:
        return False


def list_day(day):
    """Names of the day's .hdf files from the public LAADS listing (None if the day has no folder)."""
    url = LAADS_URL.format(d=day) + ".json"
    for attempt in range(LISTING_RETRIES + 1):
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 404:
                return None
            if resp.status_code < 500:
                resp.raise_for_status()     # other 4xx: not transient, raised at once
                return sorted(f["name"] for f in resp.json()["content"] if f["name"].endswith(".hdf"))
            err = f"HTTP {resp.status_code}"
        except TRANSIENT as exc:
            err = f"{type(exc).__name__}: {exc}"
        log(f"Listing {url}: attempt {attempt + 1}/{LISTING_RETRIES + 1} failed: {err}")
        if attempt < LISTING_RETRIES:
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"could not list {url}")


def expected_tile_bounds(name):
    """(west, south, east, north) of the 10 x 10 deg lat/lon tile named hXXvYY, or None."""
    m = re.search(r"\.h(\d\d)v(\d\d)\.", name)
    if not m:
        return None
    h, v = int(m.group(1)), int(m.group(2))
    return (-180 + 10 * h, 90 - 10 * (v + 1), -180 + 10 * (h + 1), 90 - 10 * v)


def check_first_tile(path, sds_name):
    """Check and log the georeferencing of the flood layer of one tile.

    Returns the CRS to assume for tiles without one (EPSG:4326 if GDAL reports no CRS but the
    bounds are lon/lat), or None if the dataset's own CRS is used. Raises ValueError if the
    geotransform is the identity or rotated, or if there is no CRS and the bounds are not lon/lat.
    """
    sub = find_subdataset(path, sds_key(sds_name), exact=True)
    with rasterio.open(sub) as src:
        log(f"Georeferencing of {sub}:")
        log(f"    size {src.width} x {src.height}, dtype {src.dtypes[0]}, nodata {src.nodata}")
        log(f"    CRS: {src.crs.to_string() if src.crs else None}")
        log(f"    transform: {tuple(src.transform)[:6]}")
        check_georef(src)
        b = src.bounds
        log(f"    bounds: west {b.left:.6f}, south {b.bottom:.6f}, east {b.right:.6f}, north {b.top:.6f}")
        log(f"    pixel size: {src.res[0]!r} x {src.res[1]!r}")
        crs = src.crs
    exp = expected_tile_bounds(os.path.basename(path))
    if exp:
        diff = max(abs(a - e) for a, e in zip((b.left, b.bottom, b.right, b.top), exp))
        log(f"    expected 10 deg lat/lon tile from the name: {exp} -> "
            + ("match" if diff < 1e-6 else f"WARNING: differs by up to {diff:.6g}"))
    if crs is None:
        if -180 <= b.left < b.right <= 180 and -90 <= b.bottom < b.top <= 90:
            log("    WARNING: GDAL reports no CRS; the bounds are lon/lat, so EPSG:4326 is assumed")
            return "EPSG:4326"
        raise ValueError("no CRS and the bounds are not lon/lat")
    return None


def aggregate_tile(path, sds_name, default_crs=None):
    """Counts per 0.25 deg cell for one tile, or {"name", "error"} if it cannot be processed."""
    name = os.path.basename(path)
    try:
        res = count_tile(find_subdataset(path, sds_key(sds_name), exact=True), LAND_VALUES, WATER_VALUES,
                         default_crs=default_crs)
        return {"name": name, **res}
    except Exception as exc:
        return {"name": name, "error": f"{type(exc).__name__}: {exc}"}


def inspect(path, sds_name):
    """Print the SDS names of one tile and the metadata of the selected flood layer."""
    log(f"SDS in {os.path.basename(path)}:")
    for s in list_subdatasets(path):
        log(f"    {s.rsplit(':', 1)[-1]!r:40s} {s}")
    sub = find_subdataset(path, sds_key(sds_name), exact=True)
    with rasterio.open(sub) as src:
        v = src.read(1)
        log(f"Selected layer: {sub}")
        log(f"    shape {src.shape}, dtype {src.dtypes[0]}, nodata {src.nodata}, CRS {src.crs}")
        log(f"    transform {tuple(src.transform)[:6]}")
        log(f"    tags {src.tags(1)}")
    vals, counts = np.unique(v, return_counts=True)
    log(f"    values: {dict(zip(vals.tolist(), counts.tolist()))}")


def parse_args():
    p = argparse.ArgumentParser(description="Download one day of MCDWD_L3 C61 and aggregate it to 0.25 deg.")
    p.add_argument("--date", required=True, type=date.fromisoformat, help="day to process (YYYY-MM-DD)")
    p.add_argument("--composite", choices=sorted(COMPOSITE_SDS), default="2day",
                   help="flood composite to use (default 2day)")
    p.add_argument("--tmp-root", default=DEFAULT_TMP, help=f"raw tiles go to <tmp-root>/<date>/ (default {DEFAULT_TMP})")
    p.add_argument("--out-dir", default=DEFAULT_OUT, help=f"output folder (default {DEFAULT_OUT})")
    p.add_argument("--download-workers", type=int, default=4, help="number of parallel downloads")
    p.add_argument("--sleep", type=float, default=0.5, help="pause after each server request, per worker (s)")
    p.add_argument("--inspect", action="store_true",
                   help="download only the first tile, print its SDS names and the layer metadata, and exit")
    p.add_argument("--download-only", action="store_true",
                   help="download the day's raw HDF files and stop (no aggregation, raw files kept)")
    p.add_argument("--keep-raw", action="store_true",
                   help="do not delete the raw HDF files after the aggregation")
    args = p.parse_args()
    if args.download_workers < 1:
        p.error("--download-workers must be >= 1")
    return args


def main():
    setup_umask()
    args = parse_args()
    day, sds_name = args.date, COMPOSITE_SDS[args.composite]
    workers = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    out_file = Path(args.out_dir) / f"swf_ref_mcdwd_{args.composite}_{day:%Y%m%d}_025deg.nc"
    tmp_dir = Path(args.tmp_root) / f"{day}"

    log(f"Day {day} (DOY {day:%j}), composite {args.composite} -> SDS {sds_name!r}")
    log(f"Source: {LAADS_URL.format(d=day)}/")
    log(f"Temporary folder: {tmp_dir}")
    log(f"Output: {out_file}")
    log(f"Download workers: {args.download_workers}, processes: {workers} "
        f"(SLURM_CPUS_PER_TASK={os.environ.get('SLURM_CPUS_PER_TASK', 'unset')})")

    if not (args.inspect or args.download_only) and out_file.exists() and is_valid_netcdf(out_file):
        log("Output already exists and opens: day skipped")
        return 0

    # ---- 1. download -------------------------------------------------------------------
    names = list_day(day)
    if not names:
        log(f"ERROR: no MCDWD_L3 tiles listed for {day}")
        return 1
    if args.inspect:
        names = names[:1]
    log(f"Tiles listed: {len(names)}")

    auth = earthaccess.login(strategy="netrc")
    if not auth or not auth.authenticated:
        log("ERROR: Earthdata login with ~/.netrc failed")
        return 1
    set_session_factory(earthaccess.get_requests_https_session)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    base = LAADS_URL.format(d=day)
    validator = mcdwd_validator(sds_name)
    tasks = [{"key": n,
              "url": f"{base}/{n}",
              "final_path": str(tmp_dir / n),
              "sleep": args.sleep,
              "validate": validator,
              "invalid_msg": "HDF4 file that GDAL cannot open",
              "retry_invalid": False}
             for n in names]
    t0 = time.time()
    try:
        results = run_downloads(tasks, args.download_workers)
    except FatalDownloadError as exc:
        log(f"ERROR: run aborted: {exc}")
        log(f"Files already downloaded are kept in {tmp_dir}")
        return 1
    rc = summarize(results, day, day, "mcdwd_missing", time.time() - t0, item="granules")
    tiles = [str(tmp_dir / n) for n in names if (tmp_dir / n).exists()]
    if rc != 0 or len(tiles) != len(names):
        log(f"ERROR: {len(tiles)}/{len(names)} tiles available; raw files kept in {tmp_dir} for a re-run")
        return 1

    # ---- 2. layer mapping -------------------------------------------------------------
    if args.inspect or args.download_only:
        if args.inspect:
            inspect(tiles[0], sds_name)
        try:
            check_first_tile(tiles[0], sds_name)
        except ValueError as exc:
            log(f"ERROR: georeferencing check failed: {exc}")
            return 1
        if args.download_only:
            log(f"--download-only: {len(tiles)} raw tiles kept in {tmp_dir}; no aggregation")
        return 0
    log(f"SDS in {os.path.basename(tiles[0])}: {[s.rsplit(':', 1)[-1] for s in list_subdatasets(tiles[0])]}")
    log(f"Flood layer for {args.composite}: {find_subdataset(tiles[0], sds_key(sds_name), exact=True)}")
    try:
        default_crs = check_first_tile(tiles[0], sds_name)
    except ValueError as exc:
        log(f"ERROR: georeferencing check failed: {exc}; raw files kept in {tmp_dir}")
        return 1

    # ---- 3. aggregation ---------------------------------------------------------------
    n_total, n_valid, n_water = (np.zeros(NCELLS, np.int64) for _ in range(3))
    values = np.zeros(256, np.int64)
    n_offmap, n_offmap_valid, failed = 0, 0, []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(aggregate_tile, t, sds_name, default_crs) for t in tiles]
        for done, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            if "error" in res:
                failed.append(res["name"])
                log(f"[{done}/{len(tiles)}] {res['name']}: FAILED: {res['error']}")
                continue
            n_total[res["idx"]] += res["n_total"]
            n_valid[res["idx"]] += res["n_valid"]
            n_water[res["idx"]] += res["n_water"]
            values += res["values"]
            n_offmap += res["n_offmap"]
            n_offmap_valid += res["n_offmap_valid"]
            nt, nv, nw = (int(res[k].sum()) for k in ("n_total", "n_valid", "n_water"))
            log(f"[{done}/{len(tiles)}] {res['name']}: {nt} px, {nv} valid, {nw} water")

    log("=" * 60)
    log(f"Tiles aggregated: {len(tiles) - len(failed)}, failed: {len(failed)} ({(time.time() - t0) / 60:.1f} min)")
    log("Pixel values: " + ", ".join(f"{k}: {int(values[k])}" for k in (*LAND_VALUES, *WATER_VALUES, INVALID)))
    other = {int(k): int(values[k]) for k in np.flatnonzero(values)
             if k not in (*LAND_VALUES, *WATER_VALUES, INVALID)}
    if other:
        log(f"Unexpected values (treated as invalid): {other}")
    log(f"Pixels outside the valid lon/lat domain (dropped): {n_offmap}, of which valid: {n_offmap_valid}")
    if failed:
        log(f"Failed tiles: {', '.join(failed)}")
        log(f"ERROR: output not written; raw files kept in {tmp_dir}")
        return 1

    # ---- 4. output --------------------------------------------------------------------
    nt2, nv2, nw2 = (a.reshape(NLAT, NLON) for a in (n_total, n_valid, n_water))
    with np.errstate(invalid="ignore", divide="ignore"):
        swf = np.where(nv2 > 0, nw2 / nv2, np.nan).astype(np.float32)
        vfrac = np.where(nt2 > 0, nv2 / nt2, np.nan).astype(np.float32)
    log(f"Cells with MCDWD pixels: {int((nt2 > 0).sum())}, with valid pixels: {int((nv2 > 0).sum())} / {NCELLS}")

    dims = ("time", "lat", "lon")
    ds = xr.Dataset(
        {"swf_ref_mcdwd": (dims, swf[None], {
            "long_name": f"surface water fraction from MCDWD_L3 C61, {args.composite} composite",
            "units": "1",
            "comment": "water pixels (values 1, 2, 3) / valid pixels (values 0, 1, 2, 3); "
                       "NaN where no valid pixel"}),
         "valid_frac": (dims, vfrac[None], {
             "long_name": "fraction of MCDWD 250 m pixels in the cell with valid data",
             "units": "1",
             "comment": "valid pixels / all MCDWD pixels in the cell (255 = insufficient data is invalid); "
                        "NaN where the cell has no MCDWD pixel"}),
         "n_valid_pixels": (dims, nv2[None].astype(np.int32), {
             "long_name": "number of valid MCDWD 250 m pixels in the cell", "units": "1"})},
        coords={"time": ("time", pd.DatetimeIndex([pd.Timestamp(day)])),
                "lat": ("lat", LAT, {"units": "degrees_north", "long_name": "latitude (cell centre)"}),
                "lon": ("lon", LON, {"units": "degrees_east", "long_name": "longitude (cell centre)"})},
        attrs={"title": f"MCDWD_L3 C61 surface water fraction on the 0.25 deg WindSat grid, {day}",
               "source": f"MCDWD_L3 collection 61 (LAADS DAAC), SDS {sds_key(sds_name)!r}",
               "composite": args.composite,
               "date": f"{day}",
               "n_tiles": len(tiles),
               "flood_values": "0 no water (land); 1 surface water, 2 recurring flood, 3 flood (water); "
                               "255 insufficient data (invalid)",
               "method": "pixel centres from the EOS grid geotransform (reprojected to lon/lat with "
                         "pyproj if the CRS is projected), counted in the 0.25 deg cell containing them",
               "grid": "WindSat 0.25 deg, 1440 x 720, lon 0.125..359.875 E, lat -89.875..89.875 N (south -> north)",
               "masks": "none applied (no ocean/coastal/Arctic masks)",
               "history": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} scripts/validation/process_mcdwd.py"})
    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    for v in ("swf_ref_mcdwd", "valid_frac"):
        encoding[v]["_FillValue"] = np.float32(np.nan)
    encoding["time"] = {"units": "days since 1970-01-01"}

    out_file.parent.mkdir(parents=True, exist_ok=True)
    part = out_file.with_name(out_file.name + ".part")
    ds.to_netcdf(part, engine="netcdf4", encoding=encoding)
    os.replace(part, out_file)
    log(f"Written {out_file} ({out_file.stat().st_size / 1e6:.1f} MB)")

    if args.keep_raw:
        log(f"--keep-raw: raw tiles kept in {tmp_dir}")
    else:
        shutil.rmtree(tmp_dir)
        log(f"Removed raw tiles in {tmp_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
