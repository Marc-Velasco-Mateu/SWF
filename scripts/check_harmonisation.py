#!/usr/bin/env python
"""List the days of the harmonisation period that are missing or failed, and the array indices
to relaunch.

For each day of the config period (index 0 = period.start), the status is:
    ok              output exists and opens
    missing_input   a required input (e.g. the WindSat file) does not exist: no output is
                    expected, and relaunching will not help
    missing_output  inputs are there but no output: the task failed, timed out or never ran
    invalid_output  the output does not open, or a <name>.part file was left behind
    bad_content     the output opens but fails the content checks below (e.g. a file written
                    before variables were added, or values out of their physical range)
The last three are printed as Slurm array indices, compressed into ranges, with the sbatch
command to relaunch them (bad_content days with OVERWRITE=1, since their file exists).

Content checks (skipped with --no-content), on every existing output:
    - every variable of EXPECTED_VARS is present with its dtype;
    - allowed codes of the ESA CCI land cover (legend codes, group indices, 0/1 mask);
    - physical ranges of the ERA5 fields (at most --range-tolerance % of valid cells outside),
      and at least one valid value in each pass where tbtoa19H has valid values (a pass without
      any WindSat observation is a data gap, not a failed task).

Exit code: 0 if nothing has to be relaunched, 1 otherwise.

Example:
    python -u scripts/check_harmonisation.py --config scripts/harmonisation_config.yaml
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import netCDF4
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import harmonisation as hm  # noqa: E402  (also makes src/swf importable)
from swf.landcover import ESA_GROUP_FILL, ESA_GROUPS, load_esa_legend  # noqa: E402

RELAUNCH = ("missing_output", "invalid_output", "bad_content")

# Variables every output must have, with their dtype. The last five (ESA CCI land cover and the
# ERA5 fields) are also checked for allowed codes / physical ranges in CONTENT_CHECKS.
EXPECTED_VARS = {
    "tbtoa19H": "float32", "surtep_ERA5": "float32", "fw": "float32", "vsm": "float32",
    "PWV": "float32", "Tair": "float32", "lpdr_quality_flag": "uint8", "lpdr_qc_ok": "uint8",
    "windsat_qc_ok": "uint8", "glwd_class": "uint8", "igbp_class": "uint8", "land_mask": "uint8",
    "coastal_mask": "uint8",
    "esa_cci_class": "uint8", "esa_cci_group": "uint8", "esa_cci_land_mask": "uint8",
    "tcwv_ERA5": "float32", "t2m_ERA5": "float32",
}
WINDSAT_REF = "tbtoa19H"     # WindSat variable that tells whether a pass was observed at all
# codes: allowed values ("legend" = the codes of inputs.landcover.esa_cci_legend);
# range: physical bounds of a per-pass float variable
CONTENT_CHECKS = {
    "esa_cci_class": {"codes": "legend"},
    "esa_cci_group": {"codes": list(range(len(ESA_GROUPS))) + [ESA_GROUP_FILL]},
    "esa_cci_land_mask": {"codes": [0, 1]},
    "tcwv_ERA5": {"range": (0.0, 100.0)},      # kg m-2; 80 was too tight (2017-10-20 reaches 88 in humid tropics)
    "t2m_ERA5": {"range": (180.0, 335.0)},     # K
}


def content_problems(path, legend_codes, range_tolerance_pct=0.01):
    """List of problems of an existing output (empty if it passes the content checks)."""
    problems = []
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        for v, dtype in EXPECTED_VARS.items():
            if v not in nc.variables:
                problems.append(f"{v}: missing")
            elif nc[v].dtype != np.dtype(dtype):
                problems.append(f"{v}: dtype {nc[v].dtype}, expected {dtype}")
        # Passes in which WindSat observed something (tbtoa19H valid): an ERA5 field without any
        # valid value in another pass is a WindSat gap, which relaunching will not fix
        ws_seen = None
        if WINDSAT_REF in nc.variables:
            tb = nc[WINDSAT_REF]
            if "pass" in tb.dimensions:
                tb_a = tb[:]
                k = tb.dimensions.index("pass")
                ws_seen = np.isfinite(np.moveaxis(tb_a, k, 0).reshape(tb_a.shape[k], -1)).any(axis=1)
        for v, chk in CONTENT_CHECKS.items():
            if v not in nc.variables:
                continue
            a = nc[v][:]
            if "codes" in chk:
                allowed = legend_codes if chk["codes"] == "legend" else chk["codes"]
                bad = sorted(set(np.unique(a).tolist()) - set(allowed))
                if bad:
                    problems.append(f"{v}: codes not allowed {bad[:10]}")
            if "range" in chk:
                dims = nc[v].dimensions
                if "pass" not in dims:
                    problems.append(f"{v}: no pass dimension ({dims})")
                    continue
                per_pass = np.moveaxis(a, dims.index("pass"), 0).reshape(a.shape[dims.index("pass")], -1)
                empty = [i for i, row in enumerate(per_pass)
                         if not np.isfinite(row).any() and ws_seen is not None and ws_seen[i]]
                if empty:
                    problems.append(f"{v}: no valid value in pass index {empty}, although {WINDSAT_REF} has some")
                val = a[np.isfinite(a)]
                lo, hi = chk["range"]
                out_pct = 100 * ((val < lo) | (val > hi)).mean() if val.size else 0.0
                if out_pct > range_tolerance_pct:
                    problems.append(f"{v}: {out_pct:.3f} % of valid cells outside {lo}..{hi} "
                                    f"(min {val.min():.2f}, max {val.max():.2f})")
    return problems


def day_status(cfg, day, out_dir=None, legend_codes=None, range_tolerance_pct=0.01):
    """(status, problems) of one day (see the module docstring). Content is checked only if
    `legend_codes` is given."""
    out = hm.output_path(cfg, day, out_dir)
    if out.with_name(out.name + ".part").exists():
        return "invalid_output", []
    if out.exists():
        if not hm.is_valid_output(out):
            return "invalid_output", []
        if legend_codes is None:
            return "ok", []
        try:
            problems = content_problems(out, legend_codes, range_tolerance_pct)
        except Exception as exc:                       # unreadable variable: treat as invalid
            return "invalid_output", [f"read error: {exc}"]
        return ("bad_content" if problems else "ok"), problems
    paths = hm.input_paths(cfg, day)
    if hm.missing_required(cfg, hm.missing_inputs(paths)):
        return "missing_input", []
    return "missing_output", []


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
    p.add_argument("--no-content", action="store_true", help="only check that the outputs open (faster)")
    p.add_argument("--range-tolerance", type=float, default=0.01,
                   help="max %% of valid cells outside a physical range before a day fails (default 0.01)")
    args = p.parse_args()

    cfg = hm.load_config(args.config)
    days = hm.date_range(cfg)
    legend = None if args.no_content else sorted(load_esa_legend(cfg["inputs"]["landcover"]["esa_cci_legend"]))
    result = {i: day_status(cfg, d, args.out_dir, legend, args.range_tolerance) for i, d in enumerate(days)}
    status = {i: r[0] for i, r in result.items()}
    counts = Counter(status.values())

    print(f"Period {days[0]} .. {days[-1]}: {len(days)} days (array indices 0-{len(days) - 1})")
    print(f"Output folder: {args.out_dir or cfg['output']['dir']}")
    print(f"Content checks: {'skipped (--no-content)' if args.no_content else 'on'}")
    for s in ("ok", "missing_input", "missing_output", "invalid_output", "bad_content"):
        print(f"  {s:15s} {counts.get(s, 0)}")

    for s in ("missing_input", *RELAUNCH):
        sel = [i for i, v in status.items() if v == s]
        if sel:
            print(f"\n{s} ({len(sel)}):")
            for i in sel:
                probs = result[i][1]
                print(f"  idx {i:4d}  {days[i]}" + (f"  {'; '.join(probs[:3])}{' ...' if len(probs) > 3 else ''}"
                                                   if probs else ""))

    todo = [i for i, v in status.items() if v in ("missing_output", "invalid_output")]
    stale = [i for i, v in status.items() if v == "bad_content"]
    if not todo and not stale:
        print("\nNothing to relaunch.")
        return 0
    out_export = f",OUT_DIR={args.out_dir}" if args.out_dir else ""
    if todo:
        ranges = as_ranges(todo)
        export = f" --export=ALL{out_export}" if out_export else ""
        print(f"\nArray indices to relaunch: {ranges}")
        print(f"Relaunch with:\n  cd {SCRIPTS.parent} && sbatch --array={ranges}%{args.max_running}{export} "
              f"slurm/harmonisation_array.slurm")
    if stale:
        ranges = as_ranges(stale)
        print(f"\nArray indices whose existing file fails the content checks: {ranges}")
        print("Fix the cause if it is not only an older file, then rewrite them with:\n"
              f"  cd {SCRIPTS.parent} && sbatch --array={ranges}%{args.max_running} "
              f"--export=ALL,OVERWRITE=1{out_export} slurm/harmonisation_array.slurm")
    return 1


if __name__ == "__main__":
    sys.exit(main())
