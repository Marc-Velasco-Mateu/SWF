#!/bin/bash

#SBATCH --job-name=swf_test
#SBATCH --output=/home/mvelasco/logs/SWF/swf_test_%j.out
#SBATCH --error=/home/mvelasco/logs/SWF/swf_test_%j.err
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G

set -e

source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
conda activate /home/mvelasco/environments/research

cd /home/mvelasco/projects/SWF

python scripts/check_environment.py
