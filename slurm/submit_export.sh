#!/bin/bash
# Export one tabular version per spec from an existing Zarr cube (export_tabular.slurm, one
# independent job per spec, running in parallel). Run from anywhere:
#
#     slurm/submit_export.sh <version>[:<qa>[:<bits>]] [...] [--test] [--reference <path>]
#
#   <qa>          none (default): thesis filters (not sea, not coastal, vsm/fwns valid, tbboa_de_lannoy19H not null)
#                 lpdr_qc_ok: also lpdr_qc_ok == 1 (verified redundant with the vsm/fwns filters)
#   <bits>        LPDR QA bits whose rows are dropped (comma-separated, 0-7)
#   --test        use the January 2017 test cube and write under
#                 /data/users/mvelasco/watermint/harmonised/_test/tabular (replaces test versions)
#   --reference   old Parquet dataset to compare the monthly row counts with (every export)
#
# Example:  slurm/submit_export.sh v2_no_qa_warnings:none:5,6,7
# Without --test it reads /media/disk/databases/SWF_harmonised/swf_harmonised_2017-2018_025deg.zarr and
# aborts if a version already exists or a folder is not writable. To build the cube: slurm/submit_pipeline.sh

set -euo pipefail

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

cd "$(dirname "$0")/.."
source slurm/pipeline_lib.sh
DEFAULT_SPECS=()
parse_args "$@"

# Checks before submitting anything
[[ -d "$CUBE" ]] || die "cube $CUBE not found; build it first with slurm/submit_pipeline.sh$( (( TEST )) && echo ' --test')"
[[ -e "$CUBE/.zmetadata" || -e "$CUBE/zarr.json" ]] || die "$CUBE has no consolidated metadata: the build did not finish"
require_writable "$(dirname "$CUBE")" "cube folder ($(dirname "$CUBE"))"
check_exports
mkdir -p logs

submit_exports
