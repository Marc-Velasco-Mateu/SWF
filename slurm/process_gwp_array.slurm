#!/bin/bash
#SBATCH --job-name=gwp_aggregate
#SBATCH --array=0-729%4
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# DLR Global WaterPack (GWP) daily -> 0.25 deg WindSat grid, one array task per day:
# task i = 2017-01-01 + i days. Each task runs scripts/process_gwp.py, which
#   - downloads the day's three GeoTIFFs + STAC JSON (to /media/disk/databases/GlobalWaterPack/
#     _staging/YYYYMMDD/, or, for the pilot months Jan and Jul 2017, to daily/YYYY/MM/, kept);
#   - aggregates them into exact 120 x 120 pixel block counts and fractions;
#   - writes /media/disk/databases/GlobalWaterPack/daily_025deg/YYYY/gwp_swf_YYYYMMDD_025deg.nc
#     (as <name>.part, renamed when complete) and checks it;
#   - deletes the staging folder of the day only after the output passes the checks.
# Days already done are skipped and days missing on the server are logged (and marked with a
# <output>.missing file), so the array can simply be re-submitted (or only some tasks, e.g.
# --array=10,57) to fill gaps. scripts/check_gwp.py lists what to relaunch.
#
# Array size: N = number of days - 1 = 729 for 2017-01-01 .. 2018-12-31:
#     python scripts/process_gwp.py --count     # -> 730
# %4 = max running tasks. Each task downloads its files one at a time, so at most 4 connections
# to DLR, as in the pilot download (no errors). The 2026-12-22 test with 3 tasks x 3 parallel
# downloads (9 connections) got HTTP 429 "too many requests"; download_utils now backs off
# 30/60/120 s on a 429 (or the server's Retry-After). Do not raise %4 without testing.
#
# Resources, measured on the test jobs 78540/78541 (2026-12-22, node01, 4 CPUs): aggregation
# ~97 s, peak RSS ~5.4 GB, ~4 MB per output file; download ~40 s with 3 parallel connections
# (expect ~75 s one at a time); ~2.5-4 min per day in total, i.e. ~11 h for 730 days at %4.
# --mem=8G leaves ~1.5x margin; --time=01:00:00 leaves room for 429 backoffs and slow NFS.
# Re-tune --mem/--time with the "peak RSS" and "Elapsed" lines the script prints, and with:
#     sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqMem -P
#
# Test runs: set OUT_DIR to write outside the shared folder (staging then goes to
# $OUT_DIR/../_staging), e.g.
#     sbatch --array=196 --export=ALL,OUT_DIR=/data/users/mvelasco/watermint/gwp_025/_test slurm/process_gwp_array.slurm
# Redo days whose output exists (e.g. after changing variables): set OVERWRITE=1, e.g.
#     sbatch --export=ALL,OVERWRITE=1 slurm/process_gwp_array.slurm
#
# Usage (from the repository root; logs/ already exists):
#     cd ~/projects/SWF && sbatch slurm/process_gwp_array.slurm
#     python scripts/process_gwp.py --write-readme     # once, writes daily_025deg/README.md

set -euo pipefail
umask 002

OUT_DIR="${OUT_DIR:-}"            # empty: /media/disk/databases/GlobalWaterPack/daily_025deg
OVERWRITE="${OVERWRITE:-0}"       # 1: rewrite days whose output already exists (--overwrite)

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] [task ${SLURM_ARRAY_TASK_ID:-?}] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"

log "Job ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set; submit with sbatch} on host $HOST, ${SLURM_CPUS_PER_TASK:-?} CPUs"
log "OUT_DIR=${OUT_DIR:-<default daily_025deg>}"
log "OVERWRITE=$OVERWRITE"

# The conda activation scripts reference unset variables, so relax 'set -u' around them
set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

export OMP_NUM_THREADS=1

EXTRA=()
if [[ -n "$OUT_DIR" ]]; then EXTRA=(--out-dir "$OUT_DIR"); fi
if [[ "$OVERWRITE" == "1" ]]; then EXTRA+=(--overwrite); fi

T0=$(date +%s)
set +e
python -u scripts/process_gwp.py --idx $SLURM_ARRAY_TASK_ID --n-workers $SLURM_CPUS_PER_TASK ${EXTRA[@]+"${EXTRA[@]}"}
RC=$?
set -e

log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
