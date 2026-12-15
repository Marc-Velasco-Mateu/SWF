#!/usr/bin/env python
"""Download RSS WindSat daily TB maps (0.25 deg) for a range of dates.

One file per day, named RSS_WINDSAT_DAILY_TBTOA_MAPS_{YYYY}_{MM}_{DD}.nc, is
downloaded flat into --dest. Several days are downloaded in parallel (--workers),
because the server limits bandwidth per connection, not in total.

For each day:
  - the local file exists and opens with netCDF4.Dataset -> skipped;
  - the local file exists but is corrupt/truncated       -> deleted and downloaded again;
  - the server answers 404                               -> "missing on server" (no retry);
  - any other error                                      -> up to 3 retries with backoff.

Downloads are streamed to <name>.part, checked against Content-Length and opened with
netCDF4 before being renamed to the final name, so a final .nc file is always complete.
The download logic is shared with other downloaders in download_utils.py.

Exit code is 1 only if some download failed; dates missing on the server do not count.

Example:
    python -u scripts/download_windsat.py --start 2017-01-01 --end 2017-12-31 \\
        --dest /media/disk/databases/Windsat/Daily_TBToA_unfiltered \\
        --base-url https://data.remss.com/TB/intercalibration/windsat_TB_maps_daily_025deg_unfiltered/
"""

import argparse
import os
import sys
import time
from datetime import date, timedelta

import netCDF4

from download_utils import log, run_downloads, setup_umask, summarize

FILE_PATTERN = "RSS_WINDSAT_DAILY_TBTOA_MAPS_{:%Y_%m_%d}.nc"


def is_valid_netcdf(path):
    """True if the file opens with netCDF4.Dataset."""
    try:
        with netCDF4.Dataset(path, "r"):
            return True
    except Exception:
        return False


def parse_args():
    p = argparse.ArgumentParser(description="Download RSS WindSat daily TB maps.")
    p.add_argument("--start", required=True, type=date.fromisoformat, help="first date (YYYY-MM-DD)")
    p.add_argument("--end", required=True, type=date.fromisoformat, help="last date, inclusive (YYYY-MM-DD)")
    p.add_argument("--dest", required=True, help="destination folder (flat layout)")
    p.add_argument("--base-url", required=True, help="URL of the server folder")
    p.add_argument("--sleep", type=float, default=0.5, help="pause after each server request, per worker (s)")
    p.add_argument("--workers", type=int, default=4, help="number of parallel downloads")
    args = p.parse_args()
    if args.end < args.start:
        p.error("--end is before --start")
    if args.workers < 1:
        p.error("--workers must be >= 1")
    if not args.base_url.endswith("/"):
        args.base_url += "/"
    return args


def main():
    setup_umask()
    args = parse_args()
    os.makedirs(args.dest, exist_ok=True)

    days = [args.start + timedelta(days=i) for i in range((args.end - args.start).days + 1)]
    log(f"Period {args.start} .. {args.end}: {len(days)} days")
    log(f"Source: {args.base_url}")
    log(f"Destination: {args.dest}")
    log(f"Workers: {args.workers}, sleep: {args.sleep} s")

    tasks = [{"key": d,
              "url": args.base_url + FILE_PATTERN.format(d),
              "final_path": os.path.join(args.dest, FILE_PATTERN.format(d)),
              "sleep": args.sleep,
              "validate": is_valid_netcdf,
              "invalid_msg": "downloaded file does not open with netCDF4"}
             for d in days]
    t_start = time.time()
    results = run_downloads(tasks, args.workers)
    sys.exit(summarize(results, args.start, args.end, "windsat_missing", time.time() - t_start))


if __name__ == "__main__":
    main()
