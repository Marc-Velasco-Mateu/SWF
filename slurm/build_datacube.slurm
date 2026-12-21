#!/bin/bash
#SBATCH --job-name=build_datacube
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#
# Stage 1 of the datacube pipeline: concatenate the harmonised daily NetCDF files into one Zarr
# store (scripts/build_datacube.py). Defaults: 2017-01-01..2018-12-31 from
#     /media/disk/databases/SWF_harmonised/daily/<YYYY>/
# into
#     /media/disk/databases/SWF_harmonised/swf_harmonised_2017-2018_025deg.zarr
# Any argument is passed on to the script, e.g. a one-month test outside the shared folder:
#     sbatch slurm/build_datacube.slurm --start-date 2017-01-01 --end-date 2017-01-31 \
#         --output /data/users/mvelasco/watermint/harmonised/_test/swf_harmonised_201701_025deg.zarr --overwrite
# Both stages together: slurm/submit_pipeline.sh
#
# Resources are a first guess (16 single-threaded dask workers, ~3.4 GB each); re-tune with
#     sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqMem -P
#
# Usage (from the repository root; logs/ already exists):
#     cd ~/projects/SWF && sbatch slurm/build_datacube.slurm [script arguments]

set -euo pipefail
umask 002

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
log "Job ${SLURM_JOB_ID:-?} on host $HOST, ${SLURM_CPUS_PER_TASK:-?} CPUs, ${SLURM_MEM_PER_NODE:-?} MB"
log "Arguments: $*"

# The conda activation scripts reference unset variables, so relax 'set -u' around them
set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

T0=$(date +%s)
set +e
python -u scripts/build_datacube.py "$@"
RC=$?
set -e

log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
