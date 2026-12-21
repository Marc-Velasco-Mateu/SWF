#!/bin/bash
#SBATCH --job-name=export_tabular
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#
# Stage 2 of the datacube pipeline: export the Zarr cube to a versioned Parquet dataset
# (scripts/export_tabular.py), by default from
#     /media/disk/databases/SWF_harmonised/swf_harmonised_2017-2018_025deg.zarr
# to
#     /media/disk/databases/SWF_harmonised/tabular/<version>/year=YYYY/month=MM/part-0.parquet
# The first two arguments are the version name and the QA filter (none | lpdr_qc_ok), both
# required; the rest is passed on to the script, e.g.
#     sbatch slurm/export_tabular.slurm v1_tfm_filters none --reference /path/to/old/datasets
#     sbatch slurm/export_tabular.slurm v2_no_qa_warnings none --qa-exclude-bits 5,6,7
#     sbatch slurm/export_tabular.slurm test_201701 none \
#         --cube /data/users/mvelasco/watermint/harmonised/_test/swf_harmonised_201701_025deg.zarr \
#         --out-root /data/users/mvelasco/watermint/harmonised/_test/tabular --overwrite
# Usually submitted by slurm/submit_pipeline.sh (cube + exports) or slurm/submit_export.sh (exports only).
#
# Usage (from the repository root; logs/ already exists):
#     cd ~/projects/SWF && sbatch slurm/export_tabular.slurm <version> <qa> [script arguments]

set -euo pipefail
umask 002

if (( $# < 2 )); then
    echo "usage: sbatch slurm/export_tabular.slurm <version> <qa: none|lpdr_qc_ok> [script arguments]" >&2
    exit 2
fi
VERSION="$1"; QA="$2"; shift 2

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
log "Job ${SLURM_JOB_ID:-?} on host $HOST, ${SLURM_CPUS_PER_TASK:-?} CPUs, ${SLURM_MEM_PER_NODE:-?} MB"
log "VERSION=$VERSION QA=$QA; arguments: $*"

set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

T0=$(date +%s)
set +e
python -u scripts/export_tabular.py --version "$VERSION" --qa "$QA" "$@"
RC=$?
set -e

log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
