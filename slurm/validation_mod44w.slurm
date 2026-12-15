#!/bin/bash
#SBATCH --job-name=validation_mod44w
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#
# Build the MOD44W v061 static water reference for validation, for $YEAR:
#   1. scripts/validation/download_mod44w.py      : all MOD44W tiles of the year (earthaccess,
#      Earthdata credentials from ~/.netrc) into $MOD44W_DIR. Valid files are skipped.
#   2. scripts/validation/build_reference_mod44w.py: Water_mask aggregated to the 0.25 deg
#      WindSat grid (swf_ref_mod44w, n_valid_pixels) in $REF_DIR, using
#      $SLURM_CPUS_PER_TASK processes.
# Step 2 only runs if step 1 had no failed downloads. The job can simply be re-submitted.
#
# Requirements: earthaccess in the conda env, and ~/.netrc with an Earthdata login
# ("machine urs.earthdata.nasa.gov login <user> password <pass>", chmod 600).
#
# Usage (Slurm does not create the output directory, so create logs/ first):
#   cd ~/projects/SWF && mkdir -p logs && sbatch slurm/validation_mod44w.slurm

set -euo pipefail
umask 002

YEAR=2018
MOD44W_DIR="/data/users/mvelasco/watermint/validation/mod44w/${YEAR}"
REF_DIR="/data/users/mvelasco/watermint/validation/reference_025"
DL_WORKERS=4          # parallel downloads

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] [$YEAR] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

log "Job ${SLURM_JOB_ID:-?} on host $HOST, year $YEAR, ${SLURM_CPUS_PER_TASK:-?} CPUs"
log "MOD44W_DIR=$MOD44W_DIR"
log "REF_DIR=$REF_DIR"

# The conda activation scripts reference unset variables, so relax 'set -u' around them
set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

T0=$(date +%s)

log "===== Step 1: download ====="
set +e
python -u scripts/validation/download_mod44w.py --year "$YEAR" --out-dir "$MOD44W_DIR" --workers "$DL_WORKERS"
RC=$?
set -e
N_TILES=$(find "$MOD44W_DIR" -maxdepth 1 -type f -name "MOD44W.A${YEAR}001.*.hdf" 2>/dev/null | wc -l)
log "Download finished with exit code $RC; tiles in $MOD44W_DIR: $N_TILES ($(du -sh "$MOD44W_DIR" 2>/dev/null | cut -f1))"
if (( RC != 0 )); then
    log "Download incomplete: skipping the aggregation (re-submit to resume)"
    log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
    exit "$RC"
fi

log "===== Step 2: aggregation to 0.25 deg ====="
set +e
python -u scripts/validation/build_reference_mod44w.py --year "$YEAR" --in-dir "$MOD44W_DIR" --out-dir "$REF_DIR"
RC=$?
set -e
log "Aggregation finished with exit code $RC"

log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
