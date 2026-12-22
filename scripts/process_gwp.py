#!/usr/bin/env python
"""Download, aggregate to 0.25 deg, and (outside the pilot months) delete ONE day of GWP.

The DLR Global WaterPack daily product is ~315 MB per day at 250 m (~230 GB for 2017-2018),
but the project only uses it on the 0.25 deg WindSat grid (~3.5 MB per day). For the day given
by --date, or by --idx (index into --start..--end; this is the Slurm array task id):

  1. If the output already exists and passes the checks, the day is skipped.
  2. The raw files (water, obs and reliability GeoTIFFs + STAC JSON) are found or downloaded:
       - days in --keep-raw (default: the pilot months, January and July 2017) use, and if
         needed download, <dest>/daily/YYYY/MM/; these files are never deleted;
       - other days reuse a complete copy in <dest>/daily/YYYY/MM/ if there is one (read
         only), else are downloaded into <staging>/YYYYMMDD/.
     Downloads use download_utils.py (.part files, size check, retries, 404 = missing) and the
     validators of download_gwp.py.
  3. The day is aggregated (gwp_aggregate.py), written to <name>.part, renamed and checked.
  4. Only then is <staging>/YYYYMMDD/ deleted. Nothing else is ever deleted.

Output: <dest>/daily_025deg/YYYY/gwp_swf_YYYYMMDD_025deg.nc (or <out-dir>/YYYY/... for tests).
Variables and formulas: gwp_aggregate.py and the README (--write-readme).

Exit codes: 0 done, skipped, or missing on the server (logged as MISSING, and a marker
<output>.missing listing the missing files is written for check_gwp.py); 1 real error
(failed download, unexpected codes in the data, invalid output); 2 bad arguments.

Other actions:
    --count          print the number of days in the period (array size N = count - 1) and exit
    --write-readme   write <output root>/README.md and exit

Examples:
    python -u scripts/process_gwp.py --date 2017-07-16 --out-dir /data/users/mvelasco/watermint/gwp_025/_test
    python -u scripts/process_gwp.py --idx $SLURM_ARRAY_TASK_ID --n-workers $SLURM_CPUS_PER_TASK
"""

import argparse
import json
import os
import resource
import shutil
import sys
import time
import traceback
from datetime import date, timedelta
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import gwp_aggregate as ga  # noqa: E402
from download_gwp import BASE_URL, STAC_ITEM_URL, STEM, is_valid_gwp_tif, json_validator  # noqa: E402
from download_utils import FatalDownloadError, log, run_downloads, setup_umask  # noqa: E402
from run_harmonisation import git_commit  # noqa: E402

DEFAULT_DEST = Path("/media/disk/databases/GlobalWaterPack")
DEFAULT_START, DEFAULT_END = date(2017, 1, 1), date(2018, 12, 31)
DEFAULT_KEEP_RAW = "2017-01-01:2017-01-31,2017-07-01:2017-07-31"
OUT_NAME = "gwp_swf_{:%Y%m%d}_025deg.nc"
MISSING_SUFFIX = ".missing"      # marker next to the output of a day missing on the server


def parse_periods(text):
    """'a:b,c:d' -> [(date a, date b), (date c, date d)]."""
    periods = []
    for item in filter(None, (x.strip() for x in text.split(","))):
        a, b = item.split(":")
        periods.append((date.fromisoformat(a), date.fromisoformat(b)))
    return periods


def parse_args():
    p = argparse.ArgumentParser(description="Download, aggregate to 0.25 deg and clean up one day of GWP.")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--date", type=date.fromisoformat, help="day to process (YYYY-MM-DD)")
    g.add_argument("--idx", type=int, help="index of the day in --start..--end (0 = --start)")
    g.add_argument("--count", action="store_true", help="print the number of days in the period and exit")
    g.add_argument("--write-readme", action="store_true", help="write the README of the output folder and exit")
    p.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START, help=f"period start (default {DEFAULT_START})")
    p.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END, help=f"period end, inclusive (default {DEFAULT_END})")
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                   help=f"GWP root: raw in <dest>/daily/, output in <dest>/daily_025deg/ (default {DEFAULT_DEST})")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="write the output under this folder instead of <dest>/daily_025deg (tests)")
    p.add_argument("--staging", type=Path, default=None,
                   help="temporary raw folder (default <dest>/_staging, or <out-dir>/../_staging with --out-dir)")
    p.add_argument("--keep-raw", default=DEFAULT_KEEP_RAW,
                   help=f"'start:end,...' periods whose raw files are kept in <dest>/daily/ (default {DEFAULT_KEEP_RAW})")
    p.add_argument("--overwrite", action="store_true", help="redo the day even if a valid output exists")
    p.add_argument("--n-workers", type=int, default=None, help="threads (default SLURM_CPUS_PER_TASK, else 1)")
    p.add_argument("--download-workers", type=int, default=1,
                   help="parallel downloads per day (default 1: DLR answers HTTP 429 above ~4 connections, "
                        "and the array job already runs 4 days at once)")
    p.add_argument("--sleep", type=float, default=0.5, help="pause after each server request (s)")
    args = p.parse_args()
    if not (args.date or args.idx is not None or args.count or args.write_readme):
        p.error("one of --date, --idx, --count or --write-readme is required")
    if args.end < args.start:
        p.error("--end is before --start")
    if args.n_workers is None:
        args.n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    if args.n_workers < 1 or args.download_workers < 1:
        p.error("--n-workers and --download-workers must be >= 1")
    try:
        args.keep_raw = parse_periods(args.keep_raw)
    except ValueError as exc:
        p.error(f"bad --keep-raw: {exc}")
    args.out_root = args.out_dir or args.dest / "daily_025deg"
    if args.staging is None:
        args.staging = (args.out_dir.parent / "_staging") if args.out_dir else args.dest / "_staging"
    return args


def output_path(out_root, day):
    return out_root / f"{day:%Y}" / OUT_NAME.format(day)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def readme_text(args, n_days):
    rows = [f"| `{k}` | {dt} | {ln} | `{d}` |" for k, (dt, ln, _, d) in ga.COUNTS.items()]
    rows += [f"| `{k}` | float32 | {ln}{'' if u == '1' else f' ({u})'} | `{d}` |"
             for k, (ln, u, d) in ga.DERIVED.items()]
    keep = ", ".join(f"{a} .. {b}" for a, b in args.keep_raw)
    return f"""# DLR Global WaterPack, daily, aggregated to 0.25 deg

One NetCDF-4 file per day, `YYYY/gwp_swf_YYYYMMDD_025deg.nc`, for {args.start} .. {args.end} ({n_days} days).

- **Source:** DLR Global WaterPack daily (STAC collection `GWP_P1D`), 250 m (1/480 deg), EPSG:4326.
  Klein, I., Gessner, U., Dietz, A., & Kuenzer, C. (2017). Global WaterPack - A 250 m resolution dataset
  revealing the daily dynamics of global inland water bodies. *Remote Sensing of Environment*, 198, 345-362.
  https://doi.org/10.1016/j.rse.2017.06.045. Licence CC-BY 4.0.
- **Grid:** the project's 0.25 deg grid (RSS WindSat maps): 1440 x 720, rows south -> north, lon 0..360.
  Each cell is an exact block of 120 x 120 GWP pixels (14 400): counts are plain block sums, no reprojection.
- **Raw files kept:** only {keep}, in `../daily/YYYY/MM/`. Other days were downloaded, aggregated and deleted;
  re-download them with `scripts/download_gwp.py` if needed.
- **Coverage:** GWP maps water only in 70 S .. 70 N (north of 70 N all land is coded 101). `gwp_swf` is NaN
  for cells whose centre is outside that band, and for cells without land (open ocean).
- **Codes** (inferred in `notebooks/02_Raw_satellite_exploration.ipynb`, sec. 3.2): obs 1 = observed,
  0 = gap-filled (both in the "domain" where water can occur), 101 = land outside the domain, 102 = ocean.
  The water layer has no gaps.
- **Code:** `scripts/process_gwp.py`, `scripts/gwp_aggregate.py` (repository SWF, commit {git_commit()}).

| Variable | Type | Meaning | Definition |
|---|---|---|---|
""" + "\n".join(rows) + """

Global attributes `check_*` count anomalous pixels of the day: `check_obs_unexpected`,
`check_water_unexpected` and `check_reliability_over_100_in_domain` must be 0 (else the day is not
written); `check_water_where_outside` and `check_no_water_where_ocean` are only warnings.
"""


def raw_tasks(day, folder, sleep):
    """download_utils tasks for the three layers and the STAC JSON of a day, into folder."""
    tasks = []
    for layer in ga.LAYERS:
        name = ga.raw_name(day, layer)
        tasks.append({"key": f"{day} {layer}", "url": f"{BASE_URL}{day:%Y/%m/%d}/{name}",
                      "final_path": str(folder / name), "sleep": sleep, "validate": is_valid_gwp_tif,
                      "invalid_msg": "downloaded GeoTIFF failed the rasterio check"})
    stem = STEM.format(day)
    tasks.append({"key": f"{day} json", "url": STAC_ITEM_URL.format(stem=stem),
                  "final_path": str(folder / ga.raw_name(day, "json")), "sleep": sleep,
                  "validate": json_validator(stem),
                  "invalid_msg": "downloaded JSON does not load or has the wrong item id"})
    return tasks


def complete_raw(day, folder):
    """True if folder holds all valid raw files of the day (quick checks, no full read)."""
    stem = STEM.format(day)
    return (all(is_valid_gwp_tif(str(folder / ga.raw_name(day, k))) for k in ga.LAYERS)
            and json_validator(stem)(str(folder / ga.raw_name(day, "json"))))


def remove_staging(staging_root, folder):
    """Delete a day's staging folder, refusing anything that is not <staging_root>/<YYYYMMDD>."""
    folder, root = folder.resolve(), staging_root.resolve()
    if folder.parent != root or not folder.name.isdigit():
        raise RuntimeError(f"refusing to delete {folder}: not a day folder of {root}")
    shutil.rmtree(folder, ignore_errors=False)
    log(f"Raw files deleted: {folder}")


def main():
    args = parse_args()
    setup_umask()
    n_days = (args.end - args.start).days + 1

    if args.count:
        print(n_days)
        return 0
    if args.write_readme:
        readme = args.out_root / "README.md"
        readme.parent.mkdir(parents=True, exist_ok=True)
        readme.write_text(readme_text(args, n_days))
        log(f"README written: {readme}")
        return 0

    if args.idx is not None:
        if not 0 <= args.idx < n_days:
            log(f"ERROR: index {args.idx} outside 0..{n_days - 1} ({args.start} .. {args.end})")
            return 2
        day = args.start + timedelta(days=args.idx)
    else:
        day = args.date
    keep = any(a <= day <= b for a, b in args.keep_raw)
    out = output_path(args.out_root, day)
    daily_dir = args.dest / "daily" / f"{day:%Y}" / f"{day:%m}"
    log(f"Day {day} (index {(day - args.start).days} of 0..{n_days - 1}), keep raw: {keep}")
    log(f"Output: {out}")
    log(f"Threads: {args.n_workers}, parallel downloads: {args.download_workers}")

    if out.exists() and not args.overwrite:
        problems = ga.output_problems(out)
        if not problems:
            log("Output already exists and is valid: day skipped (use --overwrite to redo it)")
            return 0
        log(f"Existing output is not valid ({'; '.join(problems)}): it will be rewritten")

    t0 = time.time()
    staged = None
    try:
        # 1. Raw files
        if keep:
            raw_dir = daily_dir
        elif complete_raw(day, daily_dir):
            raw_dir = daily_dir
            log(f"Complete raw copy found in {daily_dir}: used read-only, not deleted")
        else:
            raw_dir = staged = args.staging / f"{day:%Y%m%d}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        log(f"Raw folder: {raw_dir}{' (staging, deleted at the end)' if staged else ' (kept)'}")
        t = time.time()
        results = run_downloads(raw_tasks(day, raw_dir, args.sleep), args.download_workers)
        status = {k: s for k, s, _, _ in results}
        gb = sum(n for _, _, n, _ in results) / 1e9
        t_download = time.time() - t
        log(f"Download: {gb:.2f} GB in {t_download:.0f} s ({', '.join(f'{k.split()[-1]} {s}' for k, s in status.items())})")
        if any(s == "missing" for s in status.values()):
            missing = [k for k, s in status.items() if s == "missing"]
            log(f"MISSING on server: {', '.join(missing)} (day not processed; not an error)")
            marker = out.with_name(out.name + MISSING_SUFFIX)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("\n".join(missing) + "\n")
            if staged:
                remove_staging(args.staging, staged)
            return 0
        if any(s == "failed" for s in status.values()):
            log("ERROR: some download failed; the staging folder is kept so a rerun resumes")
            return 1

        # 2. Aggregation
        paths = {k: raw_dir / ga.raw_name(day, k) for k in ga.LAYERS}
        counts, checks, t_agg = ga.aggregate_day(paths, args.n_workers)
        log(f"Aggregation: {t_agg:.0f} s; checks (pixels): {checks}")
        fatal = {k: checks[k] for k in ga.FATAL_CHECKS if checks[k]}
        if fatal:
            log(f"ERROR: unexpected codes in the data {fatal}: day not written, raw files kept")
            return 1
        warn = {k: checks[k] for k in ga.WARN_CHECKS if checks[k]}
        if warn:
            log(f"WARNING: inconsistent pixels {warn} (stored as check_* attributes)")

        # 3. Write and check
        stac = json.loads((raw_dir / ga.raw_name(day, "json")).read_text())
        meta = {"source_stac_id": stac.get("id", ""),
                "source_files": ", ".join(f"{p.name} ({p.stat().st_size} B)" for p in paths.values()),
                "raw_kept": int(keep or not staged),
                "code": "SWF scripts/process_gwp.py + scripts/gwp_aggregate.py", "git_commit": git_commit()}
        ds = ga.build_dataset(counts, checks, day, meta)
        t = time.time()
        size_mb = ga.write_dataset(ds, out)
        log(f"Written {out} ({size_mb:.2f} MB) in {time.time() - t:.1f} s")
        out.with_name(out.name + MISSING_SUFFIX).unlink(missing_ok=True)
        problems = ga.output_problems(out)
        if problems:
            log(f"ERROR: the written file fails the checks: {'; '.join(problems)}; raw files kept")
            return 1
        sw = ds["gwp_swf"].values
        log(f"gwp_swf: {int((sw > 0).sum())} cells with water, mean over land cells {float(sw[sw >= 0].mean()):.4f}")

        # 4. Clean up
        if staged:
            remove_staging(args.staging, staged)
    except FatalDownloadError as exc:
        log(f"ERROR: download aborted: {exc}")
        return 1
    except Exception:
        log(f"ERROR while processing {day}:\n{traceback.format_exc()}")
        return 1
    finally:
        log(f"Elapsed {time.time() - t0:.1f} s, peak RSS {peak_rss_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
