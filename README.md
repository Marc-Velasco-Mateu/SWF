# SWF

Research project for the development and evaluation of methods
related to soil water and surface soil moisture.

## Project structure

- `src/swf/`: reusable Python source code.
- `notebooks/`: exploratory analysis and experiments.
- `scripts/`: executable Python scripts.
- `slurm/`: SLURM job submission scripts.
- `tests/`: automated tests.
- `docs/`: project documentation.

## Environment

The project uses a Conda environment managed outside the repository.

Activate the environment on USMILE:

    source /opt/ohpc/pub/miniforge3/etc/profile.d/conda.sh
    conda activate /home/mvelasco/environments/research

## Data and results

Large datasets and generated results should remain outside this repository.
The harmonisation reads its paths from `scripts/harmonisation_config.yaml`;
the other scripts use command-line options and defaults in the code.

## Running scripts

Run Python scripts from the repository root:

    python scripts/run_harmonisation.py --count

Computationally intensive tasks should be submitted through SLURM.
Do not run heavy computations directly on the USMILE login node.
