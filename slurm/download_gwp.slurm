#!/bin/bash
#SBATCH --job-name=gwp_download
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#
# Download the DLR Global WaterPack (GWP) daily product for the pilot months, January and
# July 2017 (northern winter and summer): main, obs and reliability GeoTIFFs plus the STAC
# JSON of each day, into $DEST/daily/YYYY/MM/. Each period is a separate run of
# scripts/download_gwp.py, with its own report in logs/. Valid files are skipped, so the job
# can simply be re-submitted to resume, fill gaps or add a period to PERIODS.
#
# Usage (Slurm does not create the output directory, so create logs/ first):
#   cd ~/projects/SWF && mkdir -p logs && sbatch slurm/download_gwp.slurm
#
# See notebooks/01_Data_download.ipynb (section 4) for the dataset description and checks.

set -euo pipefail
umask 002

PERIODS=("2017-01-01 2017-01-31" "2017-07-01 2017-07-31")   # "start end" pairs, inclusive
DEST="/media/disk/databases/GlobalWaterPack"
WORKERS=4

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

log "Job ${SLURM_JOB_ID:-?} on host $HOST, periods: ${PERIODS[*]}"
log "DEST=$DEST"

# The conda activation scripts reference unset variables, so relax 'set -u' around them
set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

T0=$(date +%s)
RC=0                  # non-zero if any period had failed downloads
for PERIOD in "${PERIODS[@]}"; do
    read -r START END <<< "$PERIOD"
    log "===== Period $START .. $END ====="
    set +e
    python -u scripts/download_gwp.py --start "$START" --end "$END" --dest "$DEST" --workers "$WORKERS"
    PRC=$?
    set -e
    log "Period $START .. $END finished with exit code $PRC"
    if (( PRC != 0 )); then RC=$PRC; fi
done

log "Disk usage of $DEST/daily: $(du -sh "$DEST/daily" 2>/dev/null | cut -f1)"
log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
