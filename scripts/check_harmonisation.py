#!/usr/bin/env python
"""List the days of the harmonisation period that are missing or failed, and the array indices
to relaunch.

For each day of the config period (index 0 = period.start), the status is:
    ok              output exists and opens
    missing_input   a required input (e.g. the WindSat file) does not exist: no output is
                    expected, and relaunching will not help
    missing_output  inputs are there but no output: the task failed, timed out or never ran
    invalid_output  the output does not open, or a <name>.part file was left behind
The last two are printed as Slurm array indices, compressed into ranges, with the sbatch
command to relaunch them.

Exit code: 0 if nothing has to be relaunched, 1 otherwise.

Example:
    python -u scripts/check_harmonisation.py --config scripts/harmonisation_config.yaml
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import harmonisation as hm  # noqa: E402

RELAUNCH = ("missing_output", "invalid_output")


def day_status(cfg, day, out_dir=None):
    """Status of one day (see the module docstring)."""
    out = hm.output_path(cfg, day, out_dir)
    if out.with_name(out.name + ".part").exists():
        return "invalid_output"
    if out.exists():
        return "ok" if hm.is_valid_output(out) else "invalid_output"
    paths = hm.input_paths(cfg, day)
    if hm.missing_required(cfg, hm.missing_inputs(paths)):
        return "missing_input"
    return "missing_output"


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


def main():
    p = argparse.ArgumentParser(description="Check the harmonised daily outputs and list the days to relaunch.")
    p.add_argument("--config", type=Path, default=SCRIPTS / "harmonisation_config.yaml")
    p.add_argument("--out-dir", type=Path, default=None, help="check this folder instead of output.dir")
    p.add_argument("--max-running", type=int, default=8, help="%%N throttle in the printed sbatch command")
    args = p.parse_args()

    cfg = hm.load_config(args.config)
    days = hm.date_range(cfg)
    status = {i: day_status(cfg, d, args.out_dir) for i, d in enumerate(days)}
    counts = Counter(status.values())

    print(f"Period {days[0]} .. {days[-1]}: {len(days)} days (array indices 0-{len(days) - 1})")
    print(f"Output folder: {args.out_dir or cfg['output']['dir']}")
    for s in ("ok", "missing_input", "missing_output", "invalid_output"):
        print(f"  {s:15s} {counts.get(s, 0)}")

    for s in ("missing_input", *RELAUNCH):
        sel = [i for i, v in status.items() if v == s]
        if sel:
            print(f"\n{s} ({len(sel)}):")
            for i in sel:
                print(f"  idx {i:4d}  {days[i]}")

    todo = [i for i, v in status.items() if v in RELAUNCH]
    if not todo:
        print("\nNothing to relaunch.")
        return 0
    ranges = as_ranges(todo)
    export = f" --export=ALL,OUT_DIR={args.out_dir}" if args.out_dir else ""
    print(f"\nArray indices to relaunch: {ranges}")
    print(f"Relaunch with:\n  cd {SCRIPTS.parent} && sbatch --array={ranges}%{args.max_running}{export} "
          f"slurm/harmonisation_array.slurm")
    return 1


if __name__ == "__main__":
    sys.exit(main())
