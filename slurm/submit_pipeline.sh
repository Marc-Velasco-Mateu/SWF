#!/bin/bash
# Build the Zarr cube once (build_datacube.slurm), then export one tabular version per spec
# (export_tabular.slurm), each with --dependency=afterok on the cube job. The export jobs are
# independent and run in parallel. Run from anywhere:
#
#     slurm/submit_pipeline.sh [<version>[:<qa>[:<bits>]] ...] [--test] [--reference <path>]
#
#   no spec       v1_tfm_filters (thesis filters only, no QA filter)
#   <qa>          none (default): thesis filters (not sea, not coastal, vsm/fwns valid, tbboa_de_lannoy19H not null)
#                 lpdr_qc_ok: also lpdr_qc_ok == 1 (verified redundant with the vsm/fwns filters)
#   <bits>        LPDR QA bits whose rows are dropped, e.g. v2_no_warn:none:5,6,7
#   --test        January 2017 only, everything under /data/users/mvelasco/watermint/harmonised/_test
#                 (replaces the previous test cube and test versions)
#   --reference   old Parquet dataset to compare the monthly row counts with (every export)
#
# Example:  slurm/submit_pipeline.sh            (= slurm/submit_pipeline.sh v1_tfm_filters:none)
# Without --test the cube and versions go to /media/disk/databases/SWF_harmonised; the script
# aborts if the cube or a version already exists, or if a target folder is not writable.
# To export more versions later from the existing cube: slurm/submit_export.sh

set -euo pipefail

usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

cd "$(dirname "$0")/.."
source slurm/pipeline_lib.sh
DEFAULT_SPECS=(v1_tfm_filters:none)
parse_args "$@"

# Checks before submitting anything
require_writable "$(dirname "$CUBE")" "cube output folder ($(dirname "$CUBE"))"
if (( ! TEST )) && [[ -e "$CUBE" ]]; then
    die "cube $CUBE already exists; export from it with slurm/submit_export.sh, or rebuild it with
       sbatch slurm/build_datacube.slurm --overwrite"
fi
[[ ! -e "$CUBE.part" ]] || echo "note: $CUBE.part (an unfinished build) will be removed by the new build"
check_exports
mkdir -p logs

JID=$(sbatch --parsable slurm/build_datacube.slurm "${BUILD_ARGS[@]}")
JID=${JID%%;*}
echo "build_datacube: job $JID -> $CUBE  log logs/build_datacube_${JID}.out"
submit_exports --dependency=afterok:"$JID"
