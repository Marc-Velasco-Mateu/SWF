#!/usr/bin/env python
"""Download the DLR Global WaterPack (GWP) daily product for a range of dates.

For each day, the selected GeoTIFF layers are downloaded from the DLR file server:

    main        GWP.OSWF.DAILY.{YYYYMMDD}.v1.tif              binary open surface water (~30 MB)
    obs         GWP.OSWF.DAILY.{YYYYMMDD}.v1.obs.tif          observation layer (~106 MB)
    reliability GWP.OSWF.DAILY.{YYYYMMDD}.v1.reliability.tif  reliability layer (~150 MB)

plus the STAC item of the day, saved as GWP.OSWF.DAILY.{YYYYMMDD}.v1.json. The file
server does not hold the JSON: it comes from DLR's STAC API (collection GWP_P1D).
Overviews and thumbnails are not downloaded.

Files keep their original names and go to {dest}/daily/{YYYY}/{MM}/. Validation never
reads a full raster (172800 x 86400 pixels): a GeoTIFF must open with rasterio, have the
expected grid, and return one 512 x 512 window from its last (bottom-right) tile, which
sits at the end of the file and catches truncation. The JSON must load and carry the
expected item id. The download logic (.part files, Content-Length check, retries,
404 handling, parallel workers, summary, report in logs/) is in download_utils.py.

Exit code is 1 only if some download failed; files missing on the server do not count.

Example:
    python -u scripts/download_gwp.py --start 2017-01-01 --end 2017-01-31 \\
        --dest /media/disk/databases/GlobalWaterPack
"""

import argparse
import json
import os
import sys
import time
from datetime import date, timedelta

import rasterio
from rasterio.windows import Window

from download_utils import log, run_downloads, setup_umask, summarize

BASE_URL = "https://download.geoservice.dlr.de/GWP/files/daily/"
STAC_ITEM_URL = "https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/GWP_P1D/items/{stem}"
STEM = "GWP.OSWF.DAILY.{:%Y%m%d}.v1"
LAYER_SUFFIX = {"main": ".tif", "obs": ".obs.tif", "reliability": ".reliability.tif"}
WIDTH, HEIGHT = 172800, 86400
CHECK_WINDOW = 512


def is_valid_gwp_tif(path):
    """Open the GeoTIFF, check its grid and read one small window (never the full raster)."""
    try:
        with rasterio.open(path) as src:
            if (src.count, src.dtypes[0], src.width, src.height) != (1, "uint8", WIDTH, HEIGHT):
                return False
            if src.crs is None or src.crs.to_epsg() != 4326:
                return False
            win = Window(WIDTH - CHECK_WINDOW, HEIGHT - CHECK_WINDOW, CHECK_WINDOW, CHECK_WINDOW)
            src.read(1, window=win)
        return True
    except Exception:
        return False


def json_validator(expected_id):
    def is_valid_stac_json(path):
        try:
            with open(path) as f:
                return json.load(f).get("id") == expected_id
        except Exception:
            return False
    return is_valid_stac_json


def parse_args():
    p = argparse.ArgumentParser(description="Download the DLR Global WaterPack daily product.")
    p.add_argument("--start", required=True, type=date.fromisoformat, help="first date (YYYY-MM-DD)")
    p.add_argument("--end", required=True, type=date.fromisoformat, help="last date, inclusive (YYYY-MM-DD)")
    p.add_argument("--dest", required=True, help="root folder; files go to <dest>/daily/YYYY/MM/")
    p.add_argument("--layers", default="main,obs,reliability",
                   help=f"comma-separated GeoTIFF layers from {sorted(LAYER_SUFFIX)} (the STAC JSON is always fetched)")
    p.add_argument("--workers", type=int, default=4, help="number of parallel downloads")
    p.add_argument("--sleep", type=float, default=0.5, help="pause after each server request, per worker (s)")
    args = p.parse_args()
    if args.end < args.start:
        p.error("--end is before --start")
    if args.workers < 1:
        p.error("--workers must be >= 1")
    args.layers = [x.strip() for x in args.layers.split(",") if x.strip()]
    unknown = sorted(set(args.layers) - set(LAYER_SUFFIX))
    if unknown or not args.layers:
        p.error(f"unknown or empty --layers: {unknown}; choose from {sorted(LAYER_SUFFIX)}")
    return args


def main():
    setup_umask()
    args = parse_args()

    days = [args.start + timedelta(days=i) for i in range((args.end - args.start).days + 1)]
    log(f"Period {args.start} .. {args.end}: {len(days)} days")
    log(f"Layers: {', '.join(args.layers)} + STAC JSON")
    log(f"Source: {BASE_URL} (GeoTIFF), {STAC_ITEM_URL.format(stem='...')} (JSON)")
    log(f"Destination: {args.dest}/daily/YYYY/MM/")
    log(f"Workers: {args.workers}, sleep: {args.sleep} s")

    tasks = []
    for d in days:
        stem = STEM.format(d)
        folder = os.path.join(args.dest, "daily", f"{d:%Y}", f"{d:%m}")
        os.makedirs(folder, exist_ok=True)
        for layer in args.layers:
            name = stem + LAYER_SUFFIX[layer]
            tasks.append({"key": f"{d} {layer}",
                          "url": f"{BASE_URL}{d:%Y/%m/%d}/{name}",
                          "final_path": os.path.join(folder, name),
                          "sleep": args.sleep,
                          "validate": is_valid_gwp_tif,
                          "invalid_msg": "downloaded GeoTIFF failed the rasterio check"})
        tasks.append({"key": f"{d} json",
                      "url": STAC_ITEM_URL.format(stem=stem),
                      "final_path": os.path.join(folder, stem + ".json"),
                      "sleep": args.sleep,
                      "validate": json_validator(stem),
                      "invalid_msg": "downloaded JSON does not load or has the wrong item id"})

    log(f"Files to check: {len(tasks)}")
    t_start = time.time()
    results = run_downloads(tasks, args.workers)
    sys.exit(summarize(results, args.start, args.end, "gwp_missing", time.time() - t_start, item="files"))


if __name__ == "__main__":
    main()
