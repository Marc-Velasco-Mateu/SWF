#!/bin/bash
# Start (or reuse) a Jupyter server on a compute node and print the URL to connect to it.
# Notebooks must never run on the login node: the kernel dies there.
#
#   slurm/start_jupyter.sh                       # default resources (see slurm/jupyter.slurm)
#   slurm/start_jupyter.sh --mem=64G --cpus-per-task=8 --time=08:00:00   # any sbatch options
#   slurm/start_jupyter.sh --new                 # submit a new job even if one is already running
#   slurm/start_jupyter.sh --stop                # cancel your Jupyter job(s)
#
# Then in VS Code: "Select Kernel" -> "Existing Jupyter Server..." -> paste the URL.
# Works from any directory: it submits from the repo root.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
JOB_NAME=jupyter

NEW=0
SBATCH_OPTS=()
for arg in "$@"; do
    case "$arg" in
        --stop)
            ids=$(squeue -u "$USER" -n "$JOB_NAME" -h -o %i)
            if [[ -z "$ids" ]]; then echo "No Jupyter job running."; else scancel $ids && echo "Cancelled: $ids"; fi
            exit 0 ;;
        --new) NEW=1 ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) SBATCH_OPTS+=("$arg") ;;
    esac
done

# Reuse an existing (running or pending) Jupyter job unless --new or resources were given
JOBID=""
if [[ $NEW -eq 0 && ${#SBATCH_OPTS[@]} -eq 0 ]]; then
    JOBID=$(squeue -u "$USER" -n "$JOB_NAME" -h -o %i | head -n1)
    [[ -n "$JOBID" ]] && echo "Reusing existing Jupyter job $JOBID"
fi
if [[ -z "$JOBID" ]]; then
    mkdir -p logs
    JOBID=$(sbatch --parsable --job-name="$JOB_NAME" "${SBATCH_OPTS[@]}" slurm/jupyter.slurm)
    JOBID=${JOBID%%;*}
    echo "Submitted Jupyter job $JOBID"
fi

# Wait for the job to start
while true; do
    state=$(squeue -j "$JOBID" -h -o %T 2>/dev/null || true)
    case "$state" in
        RUNNING) break ;;
        "") echo "Job $JOBID is no longer in the queue; see logs/${JOB_NAME}_${JOBID}.out" >&2; exit 1 ;;
        *) printf '\r  state: %-12s (Ctrl-C stops waiting; the job keeps going)' "$state"; sleep 5 ;;
    esac
done
echo

# Wait for the server URL to appear in the log
LOG=logs/${JOB_NAME}_${JOBID}.out
for _ in $(seq 1 60); do
    URL=$(grep -m1 '^JUPYTER_URL=' "$LOG" 2>/dev/null | cut -d= -f2- || true)
    # Make sure the server is actually listening, not only that the URL was printed
    if [[ -n "$URL" ]] && grep -q 'is running at\|Use Control-C' "$LOG" 2>/dev/null; then
        NODE=$(squeue -j "$JOBID" -h -o %N)
        END=$(squeue -j "$JOBID" -h -o %e)
        echo
        echo "Jupyter is running on $NODE (job $JOBID, ends $END)"
        echo
        echo "  $URL"
        echo
        echo "VS Code: Select Kernel -> Existing Jupyter Server... -> paste the URL above"
        echo "Stop it when done: slurm/start_jupyter.sh --stop"
        exit 0
    fi
    sleep 2
done
echo "The job is running but no server URL after 2 min; check $LOG" >&2
exit 1
