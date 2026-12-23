#!/bin/bash
#SBATCH --job-name=windsat_download
#SBATCH --array=0-1%2
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# Download the unfiltered RSS WindSat daily TB maps (0.25 deg) for 2017-2018, one array
# task per year, flat into $DEST (no per-year subfolders). Each task runs
# scripts/download_windsat.py with $WORKERS parallel downloads; the script skips valid
# files, so the job can simply be re-submitted to resume or to fill gaps.
#
# Usage (Slurm does not create the output directory, so create logs/ first):
#   cd ~/projects/SWF && mkdir -p logs && sbatch slurm/download_windsat.slurm
#
# See notebooks/01_Data.ipynb (section 2) for the rationale and dataset description.

set -euo pipefail
umask 002

YEARS=(2017 2018)
YEAR="${YEARS[${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set; submit with sbatch}]}"

BASE_URL="https://data.remss.com/TB/intercalibration/windsat_TB_maps_daily_025deg_unfiltered/"
DEST="/media/disk/databases/Windsat/Daily_TBToA_unfiltered"
WORKERS=4             # parallel downloads per task (2 tasks -> 8 connections); lower if the server complains

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] [$YEAR] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

log "Job ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID} on host $HOST, year $YEAR"
log "BASE_URL=$BASE_URL"
log "DEST=$DEST"

# The conda activation scripts reference unset variables, so relax 'set -u' around them
set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

T0=$(date +%s)
set +e
python -u scripts/download_windsat.py \
    --start "${YEAR}-01-01" --end "${YEAR}-12-31" \
    --dest "$DEST" --base-url "$BASE_URL" --workers "$WORKERS"
RC=$?
set -e

N_YEAR=$(find "$DEST" -maxdepth 1 -type f -name "RSS_WINDSAT_DAILY_TBTOA_MAPS_${YEAR}_*.nc" | wc -l)
log "Files for $YEAR in $DEST: $N_YEAR"
log "Disk usage of $DEST (all years): $(du -sh "$DEST" | cut -f1)"
log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
