#!/usr/bin/env python
"""Harmonise ONE day (WindSat + LPDR + land cover on the 0.25 deg WindSat grid) and write it.

Runs the logic of scripts/harmonisation.py for the day given by --date, or by --idx (index into
the config's period, 0 = period.start; this is the Slurm array task id). Output:
    <output.dir>/<YYYY>/swf_harmonised_<YYYYMMDD>_025deg.nc
i.e. /media/disk/databases/SWF_harmonised/daily/<YYYY>/ with the default config, or under
--out-dir for tests. Files are written to <name>.part and renamed when complete.

Resumable: a day whose output already exists and opens is skipped (use --overwrite to redo it).
A day with a missing required input (e.g. no WindSat file) is logged and skipped. Both exit
with code 0; only real errors (unreadable input, exception) exit with 1, bad arguments with 2.

Threads: --n-workers (default SLURM_CPUS_PER_TASK, else 1) sets OMP_NUM_THREADS,
OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and GDAL_NUM_THREADS before numpy is imported, and is the
GDAL warp thread count. All the node's CPUs are never used by default.

Other actions:
    --count          print the number of days in the period (array size N = count - 1) and exit
    --write-readme   write the dataset README (output.readme, or <out-dir>/../README.md) and exit

Examples:
    python -u scripts/run_harmonisation.py --date 2018-07-16 --out-dir /data/users/mvelasco/watermint/harmonised/_test
    python -u scripts/run_harmonisation.py --idx $SLURM_ARRAY_TASK_ID --n-workers $SLURM_CPUS_PER_TASK
"""

import argparse
import os
import subprocess
import sys
import time
import traceback
from datetime import date
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
DEFAULT_CONFIG = SCRIPTS / "harmonisation_config.yaml"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "GDAL_NUM_THREADS")


def parse_args():
    p = argparse.ArgumentParser(description="Harmonise one day onto the 0.25 deg WindSat grid.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"YAML config (default {DEFAULT_CONFIG})")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--date", type=date.fromisoformat, help="day to process (YYYY-MM-DD)")
    g.add_argument("--idx", type=int, help="index of the day in the config period (0 = period start)")
    g.add_argument("--count", action="store_true", help="print the number of days in the period and exit")
    g.add_argument("--write-readme", action="store_true", help="write the dataset README and exit")
    p.add_argument("--overwrite", action="store_true", help="redo the day even if a valid output exists")
    p.add_argument("--n-workers", type=int, default=None,
                   help="threads to use (default SLURM_CPUS_PER_TASK, else 1)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="write under this folder instead of output.dir (tests); the <YYYY> subfolder is kept")
    args = p.parse_args()
    if not (args.date or args.idx is not None or args.count or args.write_readme):
        p.error("one of --date, --idx, --count or --write-readme is required")
    if args.n_workers is None:
        args.n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    if args.n_workers < 1:
        p.error("--n-workers must be >= 1")
    return args


def git_commit():
    """Commit of the repository (with '-dirty' if there are uncommitted changes), or 'unknown'."""
    try:
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (rev + ("-dirty" if dirty else "")) or "unknown"
    except Exception:
        return "unknown"


def main():
    args = parse_args()
    # Thread limits must be set before numpy/GDAL are loaded
    for var in THREAD_VARS:
        os.environ[var] = str(args.n_workers)

    sys.path.insert(0, str(SCRIPTS))
    import harmonisation as hm                     # noqa: E402  (after the thread settings)
    from download_utils import log, setup_umask    # noqa: E402

    setup_umask()                                  # group-writable files in the shared databases folder
    cfg = hm.load_config(args.config)
    days = hm.date_range(cfg)
    provenance = {"code": "SWF scripts/harmonisation.py", "git_commit": git_commit(),
                  "config": str(args.config.resolve()), "config_sha256": hm.config_hash(args.config)}

    if args.count:
        print(len(days))
        return 0

    if args.write_readme:
        readme = (args.out_dir.parent / "README.md") if args.out_dir else Path(cfg["output"]["readme"])
        readme.parent.mkdir(parents=True, exist_ok=True)
        readme.write_text(hm.readme_text(cfg, provenance, n_days=len(days)))
        log(f"README written: {readme}")
        return 0

    try:
        if args.idx is not None:
            day = hm.date_for_index(cfg, args.idx)
            idx = args.idx
        else:
            idx = hm.index_for_date(cfg, args.date)
            day = args.date
    except IndexError as exc:
        log(f"ERROR: {exc} (period {cfg['period']['start']} .. {cfg['period']['end']})")
        return 2

    out = hm.output_path(cfg, day, args.out_dir)
    log(f"Day {day} (index {idx} of 0..{len(days) - 1}), config {args.config}")
    log(f"Output: {out}")
    log(f"Workers/threads: {args.n_workers} (SLURM_CPUS_PER_TASK={os.environ.get('SLURM_CPUS_PER_TASK', 'unset')})")
    log(f"Reprojection backend: {cfg.get('reprojection', {}).get('backend')}, "
        f"LPDR resampling: {cfg.get('resampling', {}).get('default')}")

    if out.exists() and not args.overwrite:
        if hm.is_valid_output(out):
            log("Output already exists and opens: day skipped (use --overwrite to redo it)")
            return 0
        log("Existing output does not open: it will be rewritten")

    t0 = time.time()
    try:
        ds, report = hm.harmonise_day(day, cfg, n_threads=args.n_workers, provenance=provenance)
        for key, path in report["inputs"].items():
            log(f"    input {key:12s} {'MISSING ' if key in report['missing'] else ''}{path}")
        if ds is None:
            log(f"SKIPPED: {report['reason']} (no output written; not an error)")
            return 0
        if report["missing"]:
            log(f"WARNING: missing optional input(s) {', '.join(report['missing'])}: their variables are NaN")
        log(f"LUT features: {report['lut_features']}")
        log("Timings (s): " + ", ".join(f"{k} {v:.1f}" for k, v in report["timings_s"].items()))
        log(f"Dataset: {dict(ds.sizes)}, {len(ds.data_vars)} variables")
        t = time.time()
        size_mb = hm.write_dataset(ds, out, cfg["output"].get("complevel", 4))
        log(f"Written {out} ({size_mb:.1f} MB) in {time.time() - t:.1f} s")
        if not hm.is_valid_output(out):
            log("ERROR: the written file does not reopen")
            return 1
    except Exception:
        log(f"ERROR while processing {day}:\n{traceback.format_exc()}")
        return 1
    finally:
        log(f"Elapsed {time.time() - t0:.1f} s, peak RSS {hm.peak_rss_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
