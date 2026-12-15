#!/usr/bin/env python
"""Download all MOD44W v061 (MODIS/Terra land/water mask, yearly, 250 m) granules for one year.

MOD44W is one HDF4-EOS file per MODIS sinusoidal tile and year, named
MOD44W.A{YYYY}001.h{HH}v{VV}.061.{production}.hdf. Granules are found with earthaccess
(NASA CMR) and downloaded flat into --out-dir. Earthdata credentials are read from
~/.netrc (machine urs.earthdata.nasa.gov).

The download logic is shared with the other downloaders in ../download_utils.py:
  - the local file exists and opens as HDF4 with a water_mask layer -> skipped;
  - the local file exists but is corrupt/truncated                  -> deleted and downloaded again;
  - the server answers 404                                          -> "missing on server" (no retry);
  - any other error                                                 -> up to 3 retries with backoff.
Files are streamed to <name>.part, checked against Content-Length and validated before
being renamed. A summary and logs/mod44w_missing_<year>-01-01_<year>-12-31.txt close the run.

For tests, --tile hXXvYY keeps only one tile and --max-granules N the first N files.

Exit code is 1 if no granule is found or some download failed.

Example:
    python -u scripts/validation/download_mod44w.py --year 2018 \\
        --out-dir /data/users/mvelasco/watermint/validation/mod44w/2018
    python -u scripts/validation/download_mod44w.py --year 2018 --tile h18v04    # one tile
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import earthaccess
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/, for download_utils
from download_utils import (FatalDownloadError, log, run_downloads, set_session_factory,  # noqa: E402
                            setup_umask, summarize)

SHORT_NAME = "MOD44W"
VERSION = "061"
DEFAULT_OUT = "/data/users/mvelasco/watermint/validation/mod44w/{year}"


def is_valid_mod44w(path):
    """True if the file opens as HDF4 and lists a water_mask subdataset."""
    try:
        with rasterio.open(path) as src:
            return any(s.lower().endswith(":water_mask") for s in src.subdatasets)
    except Exception:
        return False


def parse_args():
    p = argparse.ArgumentParser(description="Download MOD44W v061 granules for one year.")
    p.add_argument("--year", type=int, default=2018, help="year of the yearly product (default 2018)")
    p.add_argument("--out-dir", help=f"destination folder (default {DEFAULT_OUT.format(year='<year>')})")
    p.add_argument("--workers", type=int, default=4, help="number of parallel downloads")
    p.add_argument("--sleep", type=float, default=0.5, help="pause after each server request, per worker (s)")
    p.add_argument("--tile", help="only this tile, e.g. h18v04 (for tests)")
    p.add_argument("--max-granules", type=int, help="download at most N granules, in file-name order (for tests)")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be >= 1")
    if args.max_granules is not None and args.max_granules < 1:
        p.error("--max-granules must be >= 1")
    if args.tile and not re.fullmatch(r"h\d\dv\d\d", args.tile):
        p.error("--tile must look like hXXvYY, e.g. h18v04")
    args.out_dir = args.out_dir or DEFAULT_OUT.format(year=args.year)
    return args


def main():
    setup_umask()
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    start, end = f"{args.year}-01-01", f"{args.year}-12-31"

    log(f"Product: {SHORT_NAME} v{VERSION}, year {args.year}")
    log(f"Destination: {args.out_dir}")
    log(f"Workers: {args.workers}, sleep: {args.sleep} s")

    auth = earthaccess.login(strategy="netrc")
    if not auth or not auth.authenticated:
        log("ERROR: Earthdata login with ~/.netrc failed")
        sys.exit(1)

    granules = earthaccess.search_data(short_name=SHORT_NAME, version=VERSION, temporal=(start, end))
    # One file per tile; the A{year}001 tag guards against neighbouring years whose
    # temporal extent touches the search window.
    tag = f".A{args.year}001."
    urls = sorted({u for g in granules for u in g.data_links(access="external")
                   if u.endswith(".hdf") and tag in os.path.basename(u)})
    log(f"Granules found in CMR: {len(granules)}; HDF files for {args.year}: {len(urls)}")
    if args.tile:
        urls = [u for u in urls if f".{args.tile}." in os.path.basename(u)]
        log(f"Restricted to tile {args.tile}: {len(urls)} file(s)")
    if args.max_granules is not None:
        urls = urls[:args.max_granules]
        log(f"Restricted to the first {args.max_granules} granule(s): {len(urls)} file(s)")
    if not urls:
        log("ERROR: no granules found")
        sys.exit(1)

    set_session_factory(earthaccess.get_requests_https_session)
    tasks = [{"key": os.path.basename(u),
              "url": u,
              "final_path": os.path.join(args.out_dir, os.path.basename(u)),
              "sleep": args.sleep,
              "validate": is_valid_mod44w,
              "invalid_msg": "downloaded file does not open as HDF4 with a water_mask layer"}
             for u in urls]
    t_start = time.time()
    try:
        results = run_downloads(tasks, args.workers)
    except FatalDownloadError as exc:
        log(f"ERROR: run aborted: {exc}")
        sys.exit(1)
    sys.exit(summarize(results, start, end, "mod44w_missing", time.time() - t_start, item="granules"))


if __name__ == "__main__":
    main()
