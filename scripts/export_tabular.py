"""Export the Zarr datacube to a versioned tabular (Parquet) dataset, one file per month.

Rows are the (time, pass, lat, lon) cells that pass the filters of the thesis Parquet pipeline
(TFM 1-Data_preprocessing.ipynb, section 4 "Data filing"), adapted to the harmonised variables:

    thesis filter                         here
    clase not null                        ~glwd_sea_mask
    clase != 34 (coastal)                 ~glwd_coastal_mask
    vsm > -995                            vsm > -995           (NaN fails too: the cube stores no data as NaN)
    fwns > -995 (renamed swf later)       fwns > -995
    tbboa_de_lannoy19H not null           tbboa_de_lannoy19H not null
    LPDR QA bits 1-5 clear                not applied by default (--qa none). Verified on 2017-01: every cell
                                                                with lpdr_qc_ok == 0 (bad bits 0-4, 0-indexed, or
                                                                255) already has vsm/fwns missing, so --qa lpdr_qc_ok
                                                                removes no row: it is redundant with the fill filters.
                                                                The option is kept. --qa-exclude-bits 5,7 drops rows
                                                                with any of those QA bits set (e.g. the warning bits).
    Arctic                                no explicit mask (cube_common.ARCTIC_NOTE)

Unlike the thesis, rows are not dropped when some *other* column is NaN (the thesis ran
df.dropna() over all columns; the harmonised files have more variables, e.g. 6.8/10.7 GHz, whose
NaNs would silently remove rows). Only the descending pass is exported by default, as the thesis.

Columns: latitude_grid, longitude_grid (float32), `pass` (only if several passes are exported),
every variable of the cube except the two masks (constant after filtering; the raw LPDR QA flag
stays as uint8 lpdr_quality_flag), lpdr_qa_warning (bool: any of QA bits 5-7 set), then the thesis
derived columns, all float32: day_of_year, year, doy_sin, doy_cos, lon_sin, lon_cos.

lpdr_quality_flag and lpdr_qa_warning are for filtering and diagnostics only, NEVER model features:
QA bit 6 is set from the LPDR water fraction (fw > 0.2), so they leak the target (see QA_BITS).

Output: <out-root>/<version>/year=YYYY/month=MM/part-0.parquet and <out-root>/<version>/metadata.json,
built in <version>.part and renamed at the end. Reading back needs two options (the float32 'year'
column clashes with the int 'year=' folder key, and metadata.json is not Parquet):
    from cube_common import read_tabular
    df = read_tabular(version_dir, filters=[("month", "==", 7)])

Usage (on a compute node; see slurm/export_tabular.slurm):
    python -u scripts/export_tabular.py --version v1_tfm_filters [--reference /path/to/old/datasets]
    python -u scripts/export_tabular.py --version v2_no_qa_warnings --qa-exclude-bits 5,6,7
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pds
import pyarrow.parquet as pq
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube_common import ARCTIC_NOTE, DEFAULT_CUBE, SHARED_ROOT, git_commit, start_cluster, utc_now  # noqa: E402

MASKS = ("glwd_sea_mask", "glwd_coastal_mask")
THESIS_FILTERS = [
    "~glwd_sea_mask  (thesis: clase not null)",
    "~glwd_coastal_mask  (thesis: clase != 34)",
    "vsm > -995",
    "fwns > -995  (thesis column fwns, later renamed swf)",
    "tbboa_de_lannoy19H not null",
]
# lpdr_qc_ok is kept as an option but is redundant: verified on the 2017-01 test cube (2026-12-18), every
# cell with lpdr_qc_ok == 0 has vsm missing (bits 0-4 are no-retrieval bits), so the vsm/fwns filters
# already remove them and --qa lpdr_qc_ok exported exactly the same 284,914 rows as --qa none.
QA_FILTERS = {
    "none": [],
    "lpdr_qc_ok": ["lpdr_qc_ok == 1  (LPDR QA bad bits 0-4, 0-indexed = 'bits 1-5' 1-indexed; 255 = no data excluded)"],
}
QA_NOTES = {"none": "none (lpdr_qc_ok verified redundant with fill filters)",
            "lpdr_qc_ok": "lpdr_qc_ok (redundant with the vsm/fwns fill filters: removes no row)"}
# LPDR v3 QA bits, 0-indexed (255 = outside the retrieval domain / no data)
QA_BITS = {
    0: "frozen ground (no retrieval)",
    1: "snow / ice (no retrieval)",
    2: "strong precipitation (no retrieval)",
    3: "RFI at 18.7 GHz (no retrieval)",
    4: "RFI at 10.65 GHz (no retrieval)",
    5: "dense vegetation, VOD > 2.3 (retrieved, larger uncertainty)",
    6: "large water body, fw > 0.2 (retrieved, larger uncertainty)",
    7: "saturated signal (retrieved, larger uncertainty)",
}
QA_WARNING_MASK = 0b11100000                      # bits 5, 6, 7
FEATURE_WARNING = ("lpdr_quality_flag and lpdr_qa_warning must NEVER be used as model features: QA bit 6 is set "
                   "from the LPDR water fraction (fw > 0.2), so both columns leak the target (target leakage). Use "
                   "them only to filter or stratify rows.")
DERIVED = ["day_of_year", "year", "doy_sin", "doy_cos", "lon_sin", "lon_cos"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", required=True, help="version name, e.g. v1 (folder under --out-root)")
    p.add_argument("--qa", default="none", choices=sorted(QA_FILTERS),
                   help="'none' (default) = thesis filters only; 'lpdr_qc_ok' = also lpdr_qc_ok == 1 "
                        "(verified redundant with the vsm/fwns filters)")
    p.add_argument("--qa-exclude-bits", type=parse_bits, default=[],
                   help="comma-separated LPDR QA bits (0-indexed, 0-7); rows with any of them set are dropped, "
                        "e.g. 5,7 or 5,6,7 (default: none)")
    p.add_argument("--cube", type=Path, default=DEFAULT_CUBE, help="Zarr datacube (default: %(default)s)")
    p.add_argument("--out-root", type=Path, default=SHARED_ROOT / "tabular",
                   help="parent folder of the versions (default: %(default)s)")
    p.add_argument("--passes", nargs="+", default=["descending"],
                   help="passes to export (default: %(default)s, as the thesis)")
    p.add_argument("--start-date", help="first day to export (default: start of the cube)")
    p.add_argument("--end-date", help="last day to export (default: end of the cube)")
    p.add_argument("--vars-per-compute", type=int, default=8,
                   help="cube variables loaded together for one month (default: %(default)s)")
    p.add_argument("--reference", type=Path,
                   help="old Parquet dataset (file or folder) to compare monthly row counts with")
    p.add_argument("--overwrite", action="store_true", help="replace an existing version")
    return p.parse_args(argv)


def parse_bits(text):
    """'5,7' -> [5, 7] (argparse type for --qa-exclude-bits)."""
    try:
        bits = sorted({int(b) for b in text.split(",") if b.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected comma-separated integers, e.g. 5,7")
    if any(b < 0 or b > 7 for b in bits):
        raise argparse.ArgumentTypeError(f"{text!r}: LPDR QA bits are 0-7")
    return bits


def bits_mask(bits):
    return sum(1 << b for b in bits)


def valid_mask(sub, static_ok, qa, exclude_bits=()):
    """Boolean (time, pass, lat, lon) of the rows to export: THESIS_FILTERS, plus QA_FILTERS[qa],
    plus (lpdr_quality_flag & mask(exclude_bits)) == 0."""
    cond = (sub["vsm"] > -995) & (sub["fwns"] > -995) & sub["tbboa_de_lannoy19H"].notnull() & static_ok
    if qa == "lpdr_qc_ok":
        cond = cond & (sub["lpdr_qc_ok"] == 1)      # redundant with the vsm/fwns filters (see QA_FILTERS)
    elif qa != "none":
        raise ValueError(f"unknown qa {qa!r}")
    if exclude_bits:
        cond = cond & ((sub["lpdr_quality_flag"] & bits_mask(exclude_bits)) == 0)
    return cond.transpose("time", "pass", "lat", "lon")


def month_table(sub, cond, columns, static_vals, vars_per_compute):
    """pyarrow Table with the rows of one month where cond is True."""
    it, ip, iy, ix = np.nonzero(cond)
    lat = sub["lat"].values[iy].astype(np.float32)
    lon = sub["lon"].values[ix].astype(np.float32)
    cols = {"latitude_grid": lat, "longitude_grid": lon}
    if sub.sizes["pass"] > 1:
        cols["pass"] = pa.DictionaryArray.from_arrays(ip.astype(np.int8), pa.array(sub["pass"].values.astype(str)))

    tvars = [v for v in columns if v not in static_vals]
    for i in range(0, len(tvars), vars_per_compute):
        batch = tvars[i:i + vars_per_compute]
        arrays = dask.compute(*[sub[v].transpose("time", "pass", "lat", "lon").data for v in batch], retries=3)
        for v, a in zip(batch, arrays):
            cols[v] = np.asarray(a)[it, ip, iy, ix]
    for v in columns:
        if v in static_vals:
            cols[v] = static_vals[v][iy, ix]
    cols = {k: cols[k] for k in ["latitude_grid", "longitude_grid"] + (["pass"] if "pass" in cols else []) + columns}
    qf = cols["lpdr_quality_flag"]
    if qf.dtype != np.uint8:
        raise TypeError(f"lpdr_quality_flag is {qf.dtype}, expected uint8")
    cols["lpdr_qa_warning"] = (qf & QA_WARNING_MASK) != 0     # QA bits 5-7: retrieved with larger uncertainty

    # Thesis derived columns (same formulas and float32 dtypes as 1-Data_preprocessing.ipynb, section 4)
    times = pd.DatetimeIndex(sub["time"].values[it])
    day = times.day_of_year.to_numpy()
    cols["day_of_year"] = day.astype(np.float32)
    cols["year"] = times.year.to_numpy().astype(np.float32)
    cols["doy_sin"] = np.sin(2 * np.pi * day / 365.0).astype(np.float32)
    cols["doy_cos"] = np.cos(2 * np.pi * day / 365.0).astype(np.float32)
    cols["lon_sin"] = np.sin(2 * np.pi * lon / 360.0).astype(np.float32)
    cols["lon_cos"] = np.cos(2 * np.pi * lon / 360.0).astype(np.float32)
    # datetime columns (ws_time): NaT -> null, as pandas would write them
    table = pa.table({k: v if isinstance(v, pa.Array) else pa.array(v, from_pandas=v.dtype.kind == "M")
                      for k, v in cols.items()})
    # The leakage warning travels with every file, on the two columns concerned
    fields = [f.with_metadata({"warning": FEATURE_WARNING}) if f.name in ("lpdr_quality_flag", "lpdr_qa_warning")
              else f for f in table.schema]
    return table.cast(pa.schema(fields, metadata=table.schema.metadata))


def reference_counts(path):
    """Rows per (year, month) of an old Parquet dataset, from its year and day_of_year columns."""
    dset = pds.dataset(str(path), format="parquet", partitioning=None)
    tbl = dset.to_table(columns=["year", "day_of_year"]).to_pandas()
    dates = pd.to_datetime(tbl["year"].astype(int) * 1000 + tbl["day_of_year"].astype(int), format="%Y%j")
    return dates.groupby([dates.dt.year, dates.dt.month]).size().rename_axis(["year", "month"]).to_dict()


def compare(counts, ref):
    """Per-month comparison lines and a JSON-able record."""
    keys = sorted(set(counts) | set(ref))
    rows, lines = [], [f"{'month':>8} {'new':>12} {'reference':>12} {'diff':>12} {'diff %':>8}"]
    for k in keys:
        n, r = counts.get(k, 0), ref.get(k, 0)
        pct = 100 * (n - r) / r if r else float("nan")
        rows.append({"year": k[0], "month": k[1], "new": n, "reference": r, "diff": n - r})
        flag = "" if n == r else "  <-"
        lines.append(f"{k[0]}-{k[1]:02d} {n:12,d} {r:12,d} {n - r:+12,d} {pct:+8.2f}{flag}")
    tn, tr = sum(counts.values()), sum(ref.values())
    lines.append(f"{'total':>8} {tn:12,d} {tr:12,d} {tn - tr:+12,d}")
    return lines, rows


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    vdir = args.out_root / args.version
    tmp = args.out_root / f"{args.version}.part"
    if vdir.exists() and not args.overwrite:
        raise SystemExit(f"version {vdir} exists; choose another --version or pass --overwrite")
    if tmp.exists():
        print(f"removing leftover {tmp}", flush=True)
        shutil.rmtree(tmp)

    ds = xr.open_zarr(args.cube, consolidated=True, decode_timedelta=False)
    missing_vars = [v for v in ("vsm", "fwns", "tbboa_de_lannoy19H", "lpdr_qc_ok", "lpdr_quality_flag", *MASKS)
                    if v not in ds]
    if missing_vars:
        raise SystemExit(f"cube lacks {missing_vars}")
    bad = [p for p in args.passes if p not in ds["pass"].values]
    if bad:
        raise SystemExit(f"unknown pass(es) {bad}; cube has {list(ds['pass'].values)}")
    ds = ds.sel({"pass": args.passes}).sel(time=slice(args.start_date, args.end_date))
    if ds.sizes["time"] == 0:
        raise SystemExit("no days selected")

    columns = [v for v in ds.data_vars if v not in MASKS]
    static_vals = {v: ds[v].values for v in columns if "time" not in ds[v].dims}
    static_ok = ~(ds["glwd_sea_mask"].load() | ds["glwd_coastal_mask"].load())
    months = pd.DatetimeIndex(ds["time"].values).to_period("M").unique()
    print(f"cube {args.cube}: {ds.sizes['time']} days, {len(months)} months, passes {args.passes}, "
          f"{len(columns)} variables, qa={args.qa}, qa_exclude_bits={args.qa_exclude_bits or 'none'} -> {tmp}",
          flush=True)

    counts, schema = {}, None
    client = start_cluster()
    try:
        for m in months:
            t = time.time()
            sub = ds.sel(time=slice(m.start_time, m.end_time))
            cond = valid_mask(sub, static_ok, args.qa, args.qa_exclude_bits).values
            table = month_table(sub, cond, columns, static_vals, args.vars_per_compute)
            out = tmp / f"year={m.year}" / f"month={m.month:02d}" / "part-0.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, out, compression="zstd")
            counts[(m.year, m.month)] = table.num_rows
            schema = schema or table.schema
            print(f"  {m}: {sub.sizes['time']} days, {table.num_rows:,} rows, {time.time() - t:.0f} s", flush=True)
    finally:
        client.close()

    total = sum(counts.values())
    meta = {
        "version": args.version,
        "created": utc_now(),
        "git_commit": git_commit() or "unavailable",
        "source_cube": str(args.cube.resolve()),
        "source_cube_attrs": {k: ds.attrs.get(k) for k in ("date_created", "git_commit", "harmonisation_git_commit",
                                                            "time_coverage_start", "time_coverage_end",
                                                            "missing_dates")},
        "period": [str(pd.Timestamp(ds.time.values[0]).date()), str(pd.Timestamp(ds.time.values[-1]).date())],
        "passes": args.passes,
        "qa": QA_NOTES[args.qa],
        "qa_exclude_bits": args.qa_exclude_bits,
        "filters": THESIS_FILTERS + QA_FILTERS[args.qa] + (
            [f"(lpdr_quality_flag & {bits_mask(args.qa_exclude_bits):#010b}) == 0  "
             f"(QA bits {args.qa_exclude_bits} clear)"] if args.qa_exclude_bits else []),
        "lpdr_qa_bits": {f"bit {b} (value {1 << b})": m for b, m in QA_BITS.items()} | {
            "255": "outside the retrieval domain / no data"},
        "lpdr_qa_warning": f"(lpdr_quality_flag & {QA_WARNING_MASK:#010b}) != 0, i.e. any of QA bits 5-7 set",
        "feature_warning": FEATURE_WARNING,
        "masks": {v: dict(ds[v].attrs) for v in MASKS},
        "arctic_filter": ARCTIC_NOTE,
        "not_applied": "no dropna over all columns (the thesis did df.dropna(); see scripts/export_tabular.py)",
        "derived_columns": {
            "day_of_year": "day of year, float32", "year": "float32",
            "doy_sin": "sin(2 pi day_of_year / 365)", "doy_cos": "cos(2 pi day_of_year / 365)",
            "lon_sin": "sin(2 pi longitude_grid / 360)", "lon_cos": "cos(2 pi longitude_grid / 360)",
        },
        "columns": {f.name: str(f.type) for f in schema} if schema else {},
        "layout": "year=YYYY/month=MM/part-0.parquet (zstd)",
        "reading": ("pd.read_parquet(version_dir, partitioning=pyarrow.dataset.partitioning(pyarrow.schema("
                    "[('year', pyarrow.float32()), ('month', pyarrow.int8())]), flavor='hive'), "
                    "ignore_prefixes=['.', '_', 'metadata.json']) -- or scripts/cube_common.read_tabular(); "
                    "a plain pd.read_parquet(version_dir) fails: the float32 'year' column clashes with the "
                    "'year=' folder key, and metadata.json is not Parquet"),
        "rows_per_month": {f"{y}-{mo:02d}": n for (y, mo), n in counts.items()},
        "rows_total": total,
    }

    lines = None
    if args.reference:
        ref = reference_counts(args.reference)
        lines, rows = compare(counts, ref)
        meta["reference_comparison"] = {"reference": str(args.reference), "months": rows,
                                        "reference_total": sum(ref.values())}
    (tmp / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")

    if vdir.exists():
        old = args.out_root / f"{args.version}.old"
        if old.exists():
            shutil.rmtree(old)
        vdir.rename(old)
        tmp.rename(vdir)
        shutil.rmtree(old)
    else:
        tmp.rename(vdir)

    print(f"\ndone: {vdir} in {(time.time() - t_start) / 60:.1f} min")
    print(f"total rows: {total:,}")
    if lines:
        print(f"\ncomparison with the reference {args.reference}:")
        print("\n".join(lines))
        diff = [r for r in rows if r["diff"] != 0]
        print(f"{len(diff)} month(s) differ" if diff else "all months match")


if __name__ == "__main__":
    main()
