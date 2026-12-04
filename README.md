# SWF

Research project for the development and evaluation of methods
related to soil water and surface soil moisture.

## Project structure

- `src/swf/`: reusable Python source code.
- `notebooks/`: exploratory analysis and experiments.
- `scripts/`: executable Python scripts.
- `configs/`: project configuration files.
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
Their locations are configured in `configs/paths.yaml`.

The actual paths file is local and is not tracked by Git.
Use `configs/paths.example.yaml` as a template.

## Running scripts

Run Python scripts from the repository root:

    python scripts/check_environment.py

Computationally intensive tasks should be submitted through SLURM.
Do not run heavy computations directly on the USMILE login node.
