#!/bin/bash
#SBATCH --job-name=harmonisation
#SBATCH --array=0-729%8
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A_%a.out
#
# Daily harmonisation (WindSat + LPDR + land cover on the 0.25 deg WindSat grid), one array task
# per day: task i = period.start + i days, from scripts/harmonisation_config.yaml. Each task runs
# scripts/run_harmonisation.py, which writes
#     /media/disk/databases/SWF_harmonised/daily/<YYYY>/swf_harmonised_<YYYYMMDD>_025deg.nc
# (as <name>.part, renamed when complete). Days already done are skipped and days without a
# WindSat file are logged and skipped, so the array can simply be re-submitted (or only some
# tasks, e.g. --array=10,57) to fill gaps. scripts/check_harmonisation.py lists what to relaunch.
#
# Array size: N = number of days - 1. For 2017-01-01 .. 2018-12-31 this is 730 - 1 = 729:
#     python scripts/run_harmonisation.py --count     # -> 730
# Update --array=0-<N>%8 if the period in the config changes. %8 = max running tasks (normal partition).
#
# Resources (starting values, to tune): one WindSat file is ~250 MB on disk; the selected fields
# of 2 passes x 5 bands x 2 pols (~80 float32 maps of 1440 x 720 per pass) plus xarray copies
# give an expected peak of 3-6 GB, so --mem=12G leaves margin below the 16 GB of the notebook
# test. The thesis loop needed ~6 s per day; with compression and NFS I/O a day should take a
# few minutes, so --time=00:45:00 is generous. Tune both with the "peak RSS" and "Elapsed" lines
# that the runner and the notebook print, and with:
#     sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqMem -P
#
# Test runs: set OUT_DIR to write outside the shared folder, e.g.
#     sbatch --array=0-2 --export=ALL,OUT_DIR=/data/users/mvelasco/watermint/harmonised/_test slurm/harmonisation_array.slurm
# Redo days that already have an output (e.g. after adding variables): set OVERWRITE=1, e.g.
#     sbatch --export=ALL,OVERWRITE=1 slurm/harmonisation_array.slurm
#
# Usage (from the repository root; logs/ already exists):
#     cd ~/projects/SWF && sbatch slurm/harmonisation_array.slurm

set -euo pipefail
umask 002

CONFIG="scripts/harmonisation_config.yaml"
OUT_DIR="${OUT_DIR:-}"            # empty: output.dir of the config (shared databases folder)
OVERWRITE="${OVERWRITE:-0}"       # 1: rewrite days whose output already exists (--overwrite)

HOST="$(hostname)"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$HOST] [task ${SLURM_ARRAY_TASK_ID:-?}] $*"; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"

log "Job ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set; submit with sbatch} on host $HOST, ${SLURM_CPUS_PER_TASK:-?} CPUs"
log "CONFIG=$CONFIG"
log "OUT_DIR=${OUT_DIR:-<config output.dir>}"
log "OVERWRITE=$OVERWRITE"

# The conda activation scripts reference unset variables, so relax 'set -u' around them
set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u
log "Python: $(command -v python)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

EXTRA=()
if [[ -n "$OUT_DIR" ]]; then EXTRA=(--out-dir "$OUT_DIR"); fi
if [[ "$OVERWRITE" == "1" ]]; then EXTRA+=(--overwrite); fi

T0=$(date +%s)
set +e
python -u scripts/run_harmonisation.py --config "$CONFIG" --idx $SLURM_ARRAY_TASK_ID --n-workers $SLURM_CPUS_PER_TASK ${EXTRA[@]+"${EXTRA[@]}"}
RC=$?
set -e

log "Finished with exit code $RC after $(( $(date +%s) - T0 )) s"
exit "$RC"
