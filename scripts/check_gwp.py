#!/usr/bin/env python
"""List the GWP days that are missing or failed in the 0.25 deg aggregation, and the array
indices to relaunch slurm/process_gwp_array.slurm with.

For each day of --start..--end (index 0 = --start; same defaults as process_gwp.py):
    ok                 output exists and passes gwp_aggregate.output_problems
    missing_on_server  no output and a <output>.missing marker: the server answered 404;
                       relaunching will not help unless DLR adds the file
    missing_output     no output: the task failed, timed out or never ran
    invalid_output     the output fails the checks, or a <name>.part file was left behind
The last two are printed as Slurm array indices, compressed into ranges, with the sbatch
command to relaunch them (invalid ones with OVERWRITE=1).

It also reports leftover folders in the staging area (raw files of failed days, which a
relaunch reuses), and the disk use of the output and of the raw files kept in <dest>/daily/.
With --quick only the existence of the outputs is checked (no content checks).

Exit code: 0 if nothing has to be relaunched, 1 otherwise.

Example:
    python -u scripts/check_gwp.py
    python -u scripts/check_gwp.py --out-dir /data/users/mvelasco/watermint/gwp_025/_test
"""

import argparse
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import gwp_aggregate as ga  # noqa: E402
from process_gwp import (DEFAULT_DEST, DEFAULT_END, DEFAULT_START, MISSING_SUFFIX,  # noqa: E402
                         output_path)

RELAUNCH = ("missing_output", "invalid_output")


def as_ranges(indices):
    """[0, 1, 2, 5, 7, 8] -> '0-2,5,7-8' (Slurm --array syntax)."""
    out, start, prev = [], None, None
    for i in sorted(indices):
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append(f"{start}-{prev}" if prev > start else f"{start}")
            start = prev = i
    if start is not None:
        out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(out)


def day_status(out_root, day, quick=False):
    """(status, problems) of one day."""
    out = output_path(out_root, day)
    if out.with_name(out.name + ".part").exists():
        return "invalid_output", ["leftover .part file"]
    if out.exists():
        problems = [] if quick else ga.output_problems(out)
        return ("invalid_output" if problems else "ok"), problems
    marker = out.with_name(out.name + MISSING_SUFFIX)
    if marker.exists():
        return "missing_on_server", marker.read_text().split()
    return "missing_output", []


def du_gb(folder, pattern="*"):
    return sum(p.stat().st_size for p in folder.rglob(pattern) if p.is_file()) / 1e9 if folder.exists() else 0.0


def main():
    p = argparse.ArgumentParser(description="Check the GWP 0.25 deg daily outputs and list the days to relaunch.")
    p.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    p.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    p.add_argument("--out-dir", type=Path, default=None, help="check this folder instead of <dest>/daily_025deg")
    p.add_argument("--staging", type=Path, default=None, help="staging folder (default as in process_gwp.py)")
    p.add_argument("--max-running", type=int, default=4, help="%%N throttle in the printed sbatch command")
    p.add_argument("--quick", action="store_true", help="only check that the outputs exist")
    args = p.parse_args()
    out_root = args.out_dir or args.dest / "daily_025deg"
    staging = args.staging or ((args.out_dir.parent / "_staging") if args.out_dir else args.dest / "_staging")

    # Keys are array indices of slurm/process_gwp_array.slurm, i.e. counted from DEFAULT_START
    if args.start < DEFAULT_START:
        p.error(f"--start must not be before {DEFAULT_START} (the array job's index 0)")
    off = (args.start - DEFAULT_START).days
    days = {off + i: args.start + timedelta(days=i) for i in range((args.end - args.start).days + 1)}
    result = {i: day_status(out_root, d, args.quick) for i, d in days.items()}
    status = {i: r[0] for i, r in result.items()}
    counts = Counter(status.values())

    print(f"Period {args.start} .. {args.end}: {len(days)} days (array indices {off}-{off + len(days) - 1})")
    print(f"Output folder: {out_root}")
    print(f"Content checks: {'skipped (--quick)' if args.quick else 'on'}")
    for s in ("ok", "missing_on_server", *RELAUNCH):
        print(f"  {s:18s} {counts.get(s, 0)}")
    for s in ("missing_on_server", *RELAUNCH):
        sel = [i for i, v in status.items() if v == s]
        if sel:
            print(f"\n{s} ({len(sel)}):")
            for i in sel:
                probs = result[i][1]
                print(f"  idx {i:4d}  {days[i]}" + (f"  {'; '.join(probs[:3])}{' ...' if len(probs) > 3 else ''}"
                                                   if probs else ""))

    print(f"\nDisk use: output {du_gb(out_root, '*.nc'):.2f} GB, raw kept in {args.dest / 'daily'} "
          f"{du_gb(args.dest / 'daily'):.1f} GB")
    leftovers = sorted(x.name for x in staging.iterdir() if x.is_dir()) if staging.exists() else []
    if leftovers:
        print(f"Staging leftovers in {staging} ({len(leftovers)} days, {du_gb(staging):.1f} GB): "
              f"{', '.join(leftovers[:20])}{' ...' if len(leftovers) > 20 else ''}")
        print("  They are reused by a relaunch and deleted when the day succeeds.")
    else:
        print(f"Staging leftovers: none ({staging})")

    todo = [i for i, v in status.items() if v == "missing_output"]
    bad = [i for i, v in status.items() if v == "invalid_output"]
    if not todo and not bad:
        print("\nNothing to relaunch.")
        return 0
    out_export = f",OUT_DIR={args.out_dir}" if args.out_dir else ""
    if todo:
        ranges = as_ranges(todo)
        export = f" --export=ALL{out_export}" if out_export else ""
        print(f"\nArray indices to relaunch: {ranges}")
        print(f"Relaunch with:\n  cd {SCRIPTS.parent} && sbatch --array={ranges}%{args.max_running}{export} "
              f"slurm/process_gwp_array.slurm")
    if bad:
        ranges = as_ranges(bad)
        print(f"\nArray indices whose file fails the checks: {ranges}")
        print(f"Rewrite them with:\n  cd {SCRIPTS.parent} && sbatch --array={ranges}%{args.max_running} "
              f"--export=ALL,OVERWRITE=1{out_export} slurm/process_gwp_array.slurm")
    return 1


if __name__ == "__main__":
    sys.exit(main())
