#!/bin/bash
#SBATCH --job-name=notebook
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Execute a notebook headless on a compute node (notebooks must never run on the login node:
# the kernel dies there). The executed copy, with outputs, goes to outputs/executed/; the
# notebook in notebooks/ is left untouched.
#
#   sbatch slurm/run_notebook.slurm notebooks/05_Model_training.ipynb
#   SWF_TEST=1 sbatch slurm/run_notebook.slurm notebooks/04_Data_analysis.ipynb   # January 2017 test data
#   sbatch --cpus-per-task=16 --mem=128G --time=24:00:00 slurm/run_notebook.slurm notebooks/04_Data_analysis.ipynb
#
# Run from the repo root (logs/ and outputs/ are relative to it).
set -euo pipefail
umask 002
cd "${SLURM_SUBMIT_DIR:-$PWD}"

NB=${1:?usage: sbatch slurm/run_notebook.slurm notebooks/<name>.ipynb}
[[ -f "$NB" ]] || { echo "notebook $NB not found (submit from the repo root)" >&2; exit 2; }

set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u

# Never use all the node's CPUs: limit threads to what Slurm gave us
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export GDAL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg

OUT_DIR=outputs/executed
mkdir -p "$OUT_DIR"
NAME=$(basename "$NB" .ipynb)
TAG=${SWF_TEST:+_test}
echo "$(date -Is) node $(hostname): executing $NB (SWF_TEST=${SWF_TEST:-0}, $SLURM_CPUS_PER_TASK CPUs)"
# The kernel starts in the notebook's folder, so REPO = .. resolves as in Jupyter
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output-dir "$OUT_DIR" --output "${NAME}${TAG}_${SLURM_JOB_ID}.ipynb" "$NB"
echo "$(date -Is) done: $OUT_DIR/${NAME}${TAG}_${SLURM_JOB_ID}.ipynb"
