#!/usr/bin/env python
"""Download raw MODIS water products (MOD44W v061 or MCDWD_L3 C61) for a range of dates.

Plain downloader: no validation, no aggregation, no processing. Files keep their original
names and go to {out-dir}/{YYYY}/{DOY}/, the same layout as the LAADS archive (and as the
other products in /media/disk/databases/MODIS/).

  MOD44W  yearly land/water mask, 250 m, one HDF4 file per sinusoidal tile and year
          (DOY 001). Granules are found with earthaccess (CMR), short_name MOD44W, version 061.
  MCDWD   daily flood/water product MCDWD_L3 C61, 250 m, ~290 HDF4 tiles per day (~4 GB).
          Not in CMR: files are listed from the LAADS DAAC archive
          https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/61/MCDWD_L3/<year>/<doy>.json

Earthdata credentials are read from ~/.netrc, and downloads use the earthaccess HTTPS session.
Files that already exist are skipped. Each file is written to <name>.part and renamed when
complete, so an interrupted download never looks like an existing file. An HTML response
(the Earthdata login page) is reported as failed and not saved.

Exit code is 1 if some download failed.

Example:
    python -u scripts/download_modis.py --product MCDWD --start 2018-07-15 --end 2018-07-21 \\
        --out-dir /media/disk/databases/MODIS/MCDWD_L3
"""

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta

import earthaccess
import requests

LAADS_MCDWD = "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/61/MCDWD_L3/{d:%Y}/{d:%j}"
CHUNK_SIZE = 1024 * 1024  # 1 MB
TIMEOUT = 60  # seconds

_thread_local = threading.local()


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def session():
    """One earthaccess HTTPS session per thread."""
    if not hasattr(_thread_local, "session"):
        _thread_local.session = earthaccess.get_requests_https_session()
    return _thread_local.session


def subdir(name):
    """{YYYY}/{DOY} from the A{YYYY}{DOY} tag of a MODIS file name."""
    tag = name.split(".")[1]            # e.g. A2018196
    return os.path.join(tag[1:5], tag[5:8])


def mod44w_files(start, end):
    """(name, url) of the MOD44W v061 granules in [start, end], from CMR."""
    granules = earthaccess.search_data(short_name="MOD44W", version="061",
                                       temporal=(f"{start}", f"{end}T23:59:59"))
    urls = {u for g in granules for u in g.data_links(access="external") if u.endswith(".hdf")}
    years = range(start.year, end.year + 1)
    files = [(os.path.basename(u), u) for u in urls]
    # Yearly product: keep the files of the requested years only
    return sorted(f for f in files if int(subdir(f[0])[:4]) in years)


def mcdwd_files(start, end):
    """(name, url) of the MCDWD_L3 tiles of every day in [start, end], from the LAADS listings."""
    files = []
    for i in range((end - start).days + 1):
        d = start + timedelta(days=i)
        base = LAADS_MCDWD.format(d=d)
        resp = requests.get(base + ".json", timeout=TIMEOUT)
        if resp.status_code == 404:
            log(f"{d}: no folder on LAADS")
            continue
        resp.raise_for_status()
        names = sorted(f["name"] for f in resp.json()["content"] if f["name"].endswith(".hdf"))
        log(f"{d}: {len(names)} files listed")
        files += [(n, f"{base}/{n}") for n in names]
    return files


def download(name, url, out_dir):
    """Download one file unless it exists. Returns (name, status, nbytes, error)."""
    path = os.path.join(out_dir, subdir(name), name)
    if os.path.exists(path):
        return name, "skipped", 0, None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    try:
        nbytes = 0
        with session().get(url, stream=True, timeout=TIMEOUT) as resp:
            resp.raise_for_status()
            # Without valid credentials LAADS answers 200 with the Earthdata login page:
            # never save it under the .hdf name (later runs would skip it as existing)
            if resp.headers.get("Content-Type", "").startswith("text/html"):
                raise IOError(f"got an HTML page from {resp.url} instead of the file: check ~/.netrc "
                              f"and that the LAADS DAAC application is authorized in your Earthdata profile")
            with open(part, "wb") as f:
                for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                    f.write(chunk)
                    nbytes += len(chunk)
        os.replace(part, path)
        return name, "downloaded", nbytes, None
    except Exception as exc:
        if os.path.exists(part):
            os.remove(part)
        return name, "failed", 0, f"{type(exc).__name__}: {exc}"


def parse_args():
    p = argparse.ArgumentParser(description="Download raw MOD44W v061 or MCDWD_L3 C61 files.")
    p.add_argument("--product", required=True, choices=["MOD44W", "MCDWD"])
    p.add_argument("--start", required=True, type=date.fromisoformat, help="first date (YYYY-MM-DD)")
    p.add_argument("--end", required=True, type=date.fromisoformat, help="last date, inclusive (YYYY-MM-DD)")
    p.add_argument("--out-dir", required=True, help="root folder; files go to <out-dir>/YYYY/DOY/")
    p.add_argument("--workers", type=int, default=4, help="number of parallel downloads")
    args = p.parse_args()
    if args.end < args.start:
        p.error("--end is before --start")
    if args.workers < 1:
        p.error("--workers must be >= 1")
    return args


def main():
    os.umask(0o002)   # group-writable files in the shared databases folders
    args = parse_args()
    log(f"Product {args.product}, {args.start} .. {args.end}")
    log(f"Destination: {args.out_dir}/YYYY/DOY/")

    earthaccess.login(strategy="netrc")
    files = mod44w_files(args.start, args.end) if args.product == "MOD44W" else mcdwd_files(args.start, args.end)
    log(f"Files to check: {len(files)} (workers: {args.workers})")

    t0 = time.time()
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    total = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, n, u, args.out_dir) for n, u in files]
        for fut in as_completed(futures):
            name, status, nbytes, error = fut.result()
            counts[status] += 1
            total += nbytes
            if status == "downloaded":
                log(f"{name}  {nbytes / 1e6:.1f} MB")
            elif status == "failed":
                log(f"{name}  FAILED: {error}")

    log("=" * 60)
    log(f"Files: {len(files)}  downloaded {counts['downloaded']}, skipped (existing) {counts['skipped']}, "
        f"failed {counts['failed']}")
    log(f"Total downloaded: {total / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f} min")
    sys.exit(1 if counts["failed"] else 0)


if __name__ == "__main__":
    main()
