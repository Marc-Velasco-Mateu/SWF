#!/usr/bin/env python3
"""PreToolUse hook: block notebook execution outside a Slurm job.

Guardrail against accidents, not a security boundary: it only looks at the
command text. Exit code 2 blocks the call and sends stderr to Claude.
Compatible with the system Python 3.6 of the login node.
"""
import json
import os
import re
import sys

# Start of a (sub)command: line start, a separator, "(" or a backtick,
# then optional VAR=value assignments, wrappers and a directory prefix.
START = (
    r"(?:^|[;&|\n(`])\s*"
    r"(?:\w+=\S*\s+)*"
    r"(?:(?:env|nohup|time|nice|exec|timeout\s+\S+|(?:conda|mamba)\s+run(?:\s+-[np]\s+\S+|\s+--?[\w-]+)*)\s+)*"
    r"(?:\w+=\S*\s+)*"
    r"(?:[^\s;&|()`]*/)?"
)
PY_M = r"(?:python[\d.]*\s+(?:-\w\s+)*-m\s+)?"
RUNS_NOTEBOOK = re.compile(
    START + PY_M + r"(?:"
    r"(?:jupyter[ -])?nbconvert\b[^;&|\n]*--execute\b"
    r"|papermill\b"
    r"|jupyter[ -](?:lab|notebook|execute|console)\b"
    r"|(?:jupyterlab|notebook|IPython)\b"
    r"|ipython3?\b"
    r")"
)


def main():
    command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    command = command.replace("\\\n", " ")  # join continued lines
    if RUNS_NOTEBOOK.search(command) and not os.environ.get("SLURM_JOB_ID"):
        print(
            "Blocked: notebooks must not run on the login node. Do not look for "
            "another way to execute it. Propose this command instead: "
            "sbatch slurm/run_notebook.slurm notebooks/<name>.ipynb",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())