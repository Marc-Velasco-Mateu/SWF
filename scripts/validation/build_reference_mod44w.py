#!/usr/bin/env python
"""Aggregate MOD44W v061 (250 m land/water mask) to the project's 0.25 deg grid.

For every MOD44W tile of --year in --in-dir (downloaded by download_mod44w.py):
  - read the HDF4-EOS `Water_mask` layer (0 = land, 1 = water, 250 = fill; any other
    value is also treated as invalid and counted in the log);
  - compute the centre of each 250 m pixel in MODIS sinusoidal coordinates from the
    tile's geotransform and reproject it to lon/lat with pyproj;
  - assign each pixel to the 0.25 deg cell that contains its centre (windsat_grid.py)
    and count valid and water pixels per cell.
The per-tile counting is shared with process_mcdwd.py in ../modis_sinusoidal.py.
Tiles are read in strips of rows and processed in parallel, one tile per process; the
number of processes is read from SLURM_CPUS_PER_TASK (1 if unset).

Output: {out-dir}/swf_ref_mod44w_{year}_025deg.nc on the WindSat grid (lat south -> north,
lon 0..360), with
  - swf_ref_mod44w : water pixels / valid pixels (fill excluded from the denominator),
                     NaN where a cell has no valid pixel;
  - n_valid_pixels : number of valid (0 or 1) 250 m pixels in the cell.
No ocean/coastal/Arctic masks are applied (they are not defined yet in the project).
The file is written to .part and renamed, and is not written if any tile fails.

Exit code is 1 if no tile is found or some tile could not be read.

Example:
    SLURM_CPUS_PER_TASK=8 python -u scripts/validation/build_reference_mod44w.py --year 2018 \\
        --in-dir /data/users/mvelasco/watermint/validation/mod44w/2018 \\
        --out-dir /data/users/mvelasco/watermint/validation/reference_025
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/, for shared modules
from download_utils import log, setup_umask  # noqa: E402
from modis_sinusoidal import NCELLS, count_tile, find_subdataset  # noqa: E402
from windsat_grid import LAT, LON, NLAT, NLON  # noqa: E402

DEFAULT_IN = "/data/users/mvelasco/watermint/validation/mod44w/{year}"
DEFAULT_OUT = "/data/users/mvelasco/watermint/validation/reference_025"
WATER_MASK_SDS = "water_mask"   # HDF4-EOS SDS "Water_mask" (matched ignoring case; not water_mask_QA)
LAND, WATER, FILL = 0, 1, 250


def aggregate_tile(path):
    """Counts per 0.25 deg cell for one tile, or {"name", "error"} if it cannot be processed."""
    name = os.path.basename(path)
    try:
        res = count_tile(find_subdataset(path, WATER_MASK_SDS), (LAND,), (WATER,))
        return {"name": name, **res}
    except Exception as exc:
        return {"name": name, "error": f"{type(exc).__name__}: {exc}"}


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate MOD44W to the 0.25 deg project grid.")
    p.add_argument("--year", type=int, default=2018, help="year of the MOD44W tiles (default 2018)")
    p.add_argument("--in-dir", help=f"folder with the tiles (default {DEFAULT_IN.format(year='<year>')})")
    p.add_argument("--out-dir", default=DEFAULT_OUT, help=f"output folder (default {DEFAULT_OUT})")
    args = p.parse_args()
    args.in_dir = args.in_dir or DEFAULT_IN.format(year=args.year)
    return args


def main():
    setup_umask()
    args = parse_args()
    workers = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    tiles = sorted(str(p) for p in Path(args.in_dir).glob(f"MOD44W.A{args.year}001.*.hdf"))
    out_file = Path(args.out_dir) / f"swf_ref_mod44w_{args.year}_025deg.nc"

    log(f"Input: {args.in_dir} ({len(tiles)} tiles for {args.year})")
    log(f"Output: {out_file}")
    log(f"Workers: {workers} (SLURM_CPUS_PER_TASK={os.environ.get('SLURM_CPUS_PER_TASK', 'unset')})")
    if not tiles:
        log("ERROR: no tiles found")
        sys.exit(1)

    n_valid = np.zeros(NCELLS, np.int64)
    n_water = np.zeros(NCELLS, np.int64)
    values = np.zeros(256, np.int64)
    n_offmap, n_offmap_valid, failed = 0, 0, []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(aggregate_tile, t) for t in tiles]
        for done, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            if "error" in res:
                failed.append(res["name"])
                log(f"[{done}/{len(tiles)}] {res['name']}: FAILED: {res['error']}")
                continue
            n_valid[res["idx"]] += res["n_valid"]
            n_water[res["idx"]] += res["n_water"]
            values += res["values"]
            n_offmap += res["n_offmap"]
            n_offmap_valid += res["n_offmap_valid"]
            nv, nw = int(res["n_valid"].sum()), int(res["n_water"].sum())
            log(f"[{done}/{len(tiles)}] {res['name']}: {nv} valid px ({nw} water) "
                f"in {res['idx'].size} cells")

    log("=" * 60)
    log(f"Tiles processed: {len(tiles) - len(failed)}, failed: {len(failed)} ({(time.time() - t0) / 60:.1f} min)")
    log(f"Pixel values: land {values[LAND]}, water {values[WATER]}, fill {values[FILL]}")
    other = {int(k): int(values[k]) for k in np.flatnonzero(values) if k not in (LAND, WATER, FILL)}
    if other:
        log(f"Unexpected values (treated as invalid): {other}")
    log(f"Pixels outside the sinusoidal domain (dropped): {n_offmap}, of which valid: {n_offmap_valid}")
    if failed:
        log(f"Failed tiles: {', '.join(failed)}")
        log("ERROR: output not written because some tiles failed")
        sys.exit(1)

    n_valid2d = n_valid.reshape(NLAT, NLON)
    with np.errstate(invalid="ignore", divide="ignore"):
        swf = np.where(n_valid2d > 0, n_water.reshape(NLAT, NLON) / n_valid2d, np.nan).astype(np.float32)
    log(f"Cells with valid pixels: {int((n_valid2d > 0).sum())} / {NCELLS}; "
        f"max valid px per cell: {int(n_valid2d.max())}")

    ds = xr.Dataset(
        {"swf_ref_mod44w": (("lat", "lon"), swf, {
            "long_name": "surface water fraction from MOD44W v061",
            "units": "1",
            "comment": "water pixels / valid pixels (0 = land, 1 = water); fill (250) and other "
                       "values excluded from the denominator; NaN where no valid pixel"}),
         "n_valid_pixels": (("lat", "lon"), n_valid2d.astype(np.int32), {
             "long_name": "number of valid MOD44W 250 m pixels in the cell",
             "units": "1"})},
        coords={"lat": ("lat", LAT, {"units": "degrees_north", "long_name": "latitude (cell centre)"}),
                "lon": ("lon", LON, {"units": "degrees_east", "long_name": "longitude (cell centre)"})},
        attrs={"title": f"MOD44W v061 surface water fraction on the 0.25 deg WindSat grid, {args.year}",
               "source": "MOD44W v061 (MODIS/Terra Land Water Mask, yearly L3 global 250 m SIN grid), "
                         "layer Water_mask",
               "year": args.year,
               "n_tiles": len(tiles),
               "method": "pixel centres reprojected from MODIS sinusoidal to lon/lat (pyproj) and "
                         "counted in the 0.25 deg cell containing them",
               "grid": "WindSat 0.25 deg, 1440 x 720, lon 0.125..359.875 E, lat -89.875..89.875 N (south -> north)",
               "masks": "none applied (no ocean/coastal/Arctic masks)",
               "history": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} "
                          f"scripts/validation/build_reference_mod44w.py"})
    encoding = {"swf_ref_mod44w": {"zlib": True, "complevel": 4, "_FillValue": np.float32(np.nan)},
                "n_valid_pixels": {"zlib": True, "complevel": 4}}

    out_file.parent.mkdir(parents=True, exist_ok=True)
    part = out_file.with_name(out_file.name + ".part")
    ds.to_netcdf(part, engine="netcdf4", encoding=encoding)
    os.replace(part, out_file)
    log(f"Written {out_file} ({out_file.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
