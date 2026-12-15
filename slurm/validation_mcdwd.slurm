#!/bin/bash
#SBATCH --job-name=validation_mcdwd
#SBATCH --array=0-364%8
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# MCDWD_L3 C61 daily flood/water reference for validation, one array task per day of $YEAR
# (task 0 = 1 January). Each task runs scripts/validation/process_mcdwd.py, which downloads
# the day's tiles from LAADS DAAC into $TMP_ROOT/<date>/, aggregates the $COMPOSITE flood
# layer to the 0.25 deg WindSat grid (swf_ref_mcdwd, valid_frac) in $OUT_DIR, and deletes
# the raw tiles. Days already processed are skipped, so the job can simply be re-submitted
# (or only some tasks, e.g. --array=10,57) to fill gaps.
#
# Requirements: earthaccess in the conda env, ~/.netrc with an Earthdata login
# ("machine urs.earthdata.nasa.gov login <user> password <pass>", chmod 600), and the
# "LAADS DAAC" application authorized in the Earthdata profile.
#
# To check the SDS names of one tile before submitting the array:
#   python -u scripts/validation/process_mcdwd.py --date 2018-07-01 --inspect
#
# Usage (Slurm does not create the output directory, so create logs/ first):
#   cd ~/projects/SWF && mkdir -p logs && sbatch slurm/validation_mcdwd.slurm

set -euo pipefail
umask 002

YEAR=2018
COMPOSITE="2day"      # 1day, 1day_cs, 2day or 3day
TMP_ROOT="/data/users/mvelasco/watermint/validation/mcdwd/tmp"
OUT_DIR="/data/users/mvelasco/watermint/validation/reference_025/mcdwd"
DL_WORKERS=4          # parallel downloads per task (8 tasks -> 32 connections); lower if LAADS complains

DAY_INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set; submit with sbatch}"
DATE="$(date -u -d "${YEAR}-01-01 + ${DAY_INDEX} days" +%F)"
if [[ "${DATE:0:4}" != "$YEAR" ]]; then
    echo "Task $DAY_INDEX maps to $DATE, outside $YEAR: nothing to do"
    exit 0
fi

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] [$DATE] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

log "Job ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID} on host $HOST, date $DATE, ${SLURM_CPUS_PER_TASK:-?} CPUs"
log "COMPOSITE=$COMPOSITE"
log "TMP_ROOT=$TMP_ROOT"
log "OUT_DIR=$OUT_DIR"

# The conda activation scripts reference unset variables, so relax 'set -u' around them
set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

T0=$(date +%s)
set +e
python -u scripts/validation/process_mcdwd.py --date "$DATE" --composite "$COMPOSITE" \
    --tmp-root "$TMP_ROOT" --out-dir "$OUT_DIR" --download-workers "$DL_WORKERS"
RC=$?
set -e

log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
