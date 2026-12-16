#!/bin/bash
#SBATCH --job-name=harmonisation_check
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#
# Runs after the harmonisation array (submit with --dependency=afterany:<array job id>) and
# lists the days that are missing or failed, with the array indices and the sbatch command to
# relaunch them (scripts/check_harmonisation.py). If every day is done, it also writes the
# dataset README next to the daily folder (/media/disk/databases/SWF_harmonised/README.md).
#
# Usage (from the repository root):
#     JID=$(sbatch --parsable slurm/harmonisation_array.slurm)
#     sbatch --dependency=afterany:$JID slurm/harmonisation_check.slurm
# For a test array written to OUT_DIR, pass the same OUT_DIR:
#     sbatch --dependency=afterany:$JID --export=ALL,OUT_DIR=/data/users/mvelasco/watermint/harmonised/_test slurm/harmonisation_check.slurm

set -euo pipefail
umask 002

CONFIG="scripts/harmonisation_config.yaml"
OUT_DIR="${OUT_DIR:-}"

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
log "Job ${SLURM_JOB_ID:-?} on host $HOST; OUT_DIR=${OUT_DIR:-<config output.dir>}"

set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

EXTRA=()
if [[ -n "$OUT_DIR" ]]; then EXTRA=(--out-dir "$OUT_DIR"); fi

set +e
python -u scripts/check_harmonisation.py --config "$CONFIG" ${EXTRA[@]+"${EXTRA[@]}"}
RC=$?
set -e

if (( RC == 0 )); then
    log "All days done: writing the dataset README"
    python -u scripts/run_harmonisation.py --config "$CONFIG" --write-readme ${EXTRA[@]+"${EXTRA[@]}"}
else
    log "Some days must be relaunched (see above); README not written"
fi
log "Finished with exit code $RC"
exit "$RC"
