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

Exit code is 1 only if some download failed; dates missing on the server do not count.

Example:
    python -u scripts/download_windsat.py --start 2017-01-01 --end 2017-12-31 \\
        --dest /media/disk/databases/Windsat/Daily_TBToA \\
        --base-url https://data.remss.com/TB/intercalibration/windsat_TB_maps_daily_025deg/
"""

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import netCDF4
import requests

FILE_PATTERN = "RSS_WINDSAT_DAILY_TBTOA_MAPS_{:%Y_%m_%d}.nc"
CHUNK_SIZE = 1024 * 1024  # 1 MB
TIMEOUT = 60  # seconds, for connect and for each read
MAX_RETRIES = 3  # retries after the first attempt
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"

_log_lock = threading.Lock()
_thread_local = threading.local()


def log(msg):
    """Print a timestamped line; the lock keeps lines from different threads apart."""
    with _log_lock:
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def get_session():
    """One requests.Session per worker thread (sessions are not thread-safe)."""
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


def is_valid_netcdf(path):
    """True if the file opens with netCDF4.Dataset."""
    try:
        with netCDF4.Dataset(path, "r"):
            return True
    except Exception:
        return False


def remove_if_exists(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def download(url, final_path, sleep):
    """Download url to final_path through a .part file.

    Returns (status, nbytes) with status in {"downloaded", "missing", "failed"}.
    """
    part_path = final_path + ".part"
    name = os.path.basename(final_path)
    for attempt in range(MAX_RETRIES + 1):
        if attempt > 0:
            wait = 2 ** attempt  # 2, 4, 8 s
            log(f"{name}: retry {attempt}/{MAX_RETRIES} in {wait} s")
            time.sleep(wait)
        try:
            with get_session().get(url, stream=True, timeout=TIMEOUT) as resp:
                if resp.status_code == 404:
                    return "missing", 0
                resp.raise_for_status()
                expected = resp.headers.get("Content-Length")
                nbytes = 0
                with open(part_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        f.write(chunk)
                        nbytes += len(chunk)
            if expected is not None and nbytes != int(expected):
                raise IOError(f"size mismatch: got {nbytes} B, Content-Length {expected} B")
            if not is_valid_netcdf(part_path):
                raise IOError("downloaded file does not open with netCDF4")
            os.replace(part_path, final_path)
            return "downloaded", nbytes
        except Exception as exc:
            remove_if_exists(part_path)
            log(f"{name}: attempt {attempt + 1}/{MAX_RETRIES + 1} failed: {exc}")
        finally:
            time.sleep(sleep)  # be polite to the server after every request
    return "failed", 0


def process_day(day, dest, base_url, sleep):
    """Skip, or (re)download, the file of one day. Returns (day, status, nbytes, seconds)."""
    t0 = time.time()
    name = FILE_PATTERN.format(day)
    final_path = os.path.join(dest, name)
    remove_if_exists(final_path + ".part")  # leftover from an interrupted run

    if os.path.exists(final_path):
        if is_valid_netcdf(final_path):
            return day, "skipped", 0, time.time() - t0
        log(f"{name}: local file is corrupt or truncated, deleting and downloading again")
        os.remove(final_path)

    status, nbytes = download(base_url + name, final_path, sleep)
    return day, status, nbytes, time.time() - t0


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
    os.umask(0o002)  # group-writable files in the shared databases folder
    args = parse_args()
    os.makedirs(args.dest, exist_ok=True)

    days = [args.start + timedelta(days=i) for i in range((args.end - args.start).days + 1)]
    log(f"Period {args.start} .. {args.end}: {len(days)} days")
    log(f"Source: {args.base_url}")
    log(f"Destination: {args.dest}")
    log(f"Workers: {args.workers}, sleep: {args.sleep} s")

    counts = {"downloaded": 0, "skipped": 0, "missing": 0, "failed": 0}
    missing, failed = [], []
    total_bytes = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_day, d, args.dest, args.base_url, args.sleep) for d in days]
        for done, fut in enumerate(as_completed(futures), start=1):
            day, status, nbytes, seconds = fut.result()
            counts[status] += 1
            total_bytes += nbytes
            if status == "missing":
                missing.append(day)
                msg = "not available on server"
            elif status == "failed":
                failed.append(day)
                msg = f"FAILED after {MAX_RETRIES + 1} attempts"
            elif status == "downloaded":
                msg = f"downloaded {nbytes / 1e6:.1f} MB in {seconds:.0f} s"
            else:
                msg = "skipped (already valid)"
            log(f"[{done}/{len(days)}] {day}: {msg}")

    missing.sort()
    failed.sort()
    elapsed = time.time() - t_start
    log("=" * 60)
    log(f"Summary for {args.start} .. {args.end} ({elapsed / 3600:.2f} h)")
    log(f"  downloaded           : {counts['downloaded']}")
    log(f"  skipped (valid)      : {counts['skipped']}")
    log(f"  missing on server    : {counts['missing']}")
    log(f"  failed               : {counts['failed']}")
    log(f"  total downloaded     : {total_bytes / 1e9:.2f} GB")
    if missing:
        log(f"  missing dates: {', '.join(str(d) for d in missing)}")
    if failed:
        log(f"  failed dates : {', '.join(str(d) for d in failed)}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    report = LOG_DIR / f"windsat_missing_{args.start}_{args.end}.txt"
    with open(report, "w") as f:
        f.write("# missing on server (404)\n")
        f.writelines(f"{d}\n" for d in missing)
        f.write("# failed\n")
        f.writelines(f"{d}\n" for d in failed)
    log(f"Missing/failed dates written to {report}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
