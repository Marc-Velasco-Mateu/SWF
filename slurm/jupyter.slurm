#!/bin/bash
#SBATCH --job-name=jupyter
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
umask 002
cd "${SLURM_SUBMIT_DIR:-$PWD}"

set +u
source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research
set -u

# Never use all the node's CPUs: limit threads to what Slurm gave us
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export GDAL_NUM_THREADS=$SLURM_CPUS_PER_TASK

PORT=$(shuf -i 8800-8999 -n 1)        # random port to avoid clashing with other users
TOKEN=$(python -c 'import secrets; print(secrets.token_hex(24))')
NODE=$(hostname)
echo "Node: ${NODE}   Port: ${PORT}"
# Parsed by slurm/start_jupyter.sh: keep this line format
echo "JUPYTER_URL=http://${NODE}:${PORT}/?token=${TOKEN}"
jupyter lab --no-browser --ip="${NODE}" --port="${PORT}" \
    --ServerApp.token="${TOKEN}" --ServerApp.port_retries=0