#!/bin/bash
#SBATCH --job-name=modis_download
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#
# Download raw MODIS water products with scripts/download_modis.py (no processing):
#   MOD44W  v061 yearly land/water mask  -> /media/disk/databases/MODIS/MOD44W/YYYY/001/
#   MCDWD   MCDWD_L3 C61 daily flood     -> /media/disk/databases/MODIS/MCDWD_L3/YYYY/DOY/
# Existing files are skipped, so the job can simply be re-submitted to resume or fill gaps.
# Requires earthaccess in the conda env and an Earthdata login in ~/.netrc.
#
# Usage (Slurm does not create the output directory, so create logs/ first):
#   cd ~/projects/SWF && mkdir -p logs
#   sbatch slurm/download_modis.slurm <MOD44W|MCDWD> <start YYYY-MM-DD> <end YYYY-MM-DD>

set -euo pipefail
umask 002

if (( $# != 3 )); then
    echo "Usage: sbatch slurm/download_modis.slurm <MOD44W|MCDWD> <start YYYY-MM-DD> <end YYYY-MM-DD>" >&2
    exit 2
fi
PRODUCT="$1"
START="$2"
END="$3"

case "$PRODUCT" in
    MOD44W) DEST="/media/disk/databases/MODIS/MOD44W" ;;
    MCDWD)  DEST="/media/disk/databases/MODIS/MCDWD_L3" ;;
    *) echo "Unknown product '$PRODUCT' (use MOD44W or MCDWD)" >&2; exit 2 ;;
esac
WORKERS=4             # parallel downloads; lower if the server complains

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] [$PRODUCT] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

log "Job ${SLURM_JOB_ID:-?} on host $HOST, $PRODUCT $START .. $END"
log "DEST=$DEST"

# The conda activation scripts reference unset variables, so relax 'set -u' around them
set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

T0=$(date +%s)
set +e
python -u scripts/download_modis.py --product "$PRODUCT" --start "$START" --end "$END" \
    --out-dir "$DEST" --workers "$WORKERS"
RC=$?
set -e

log "Files in $DEST: $(find "$DEST" -type f -name '*.hdf' 2>/dev/null | wc -l)"
log "Disk usage of $DEST: $(du -sh "$DEST" 2>/dev/null | cut -f1)"
log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
