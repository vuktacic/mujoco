"""Watch a saved brain do its task. Newest by default, or give a round: preview 100"""

import subprocess
import sys
from pathlib import Path

RUNS = Path(__file__).parents[2] / "logs/rsl_rl"
TASKS = {"reach": "Mjsims-Reach", "lift": "Mjsims-Lift", "carry": "Mjsims-Carry",
         "stack": "Mjsims-Stack"}  # by the folder their runs are saved in


def round_of(file):
    return int(file.stem.split("_")[1])


def pick_brain():
    """The newest run's task, round and file, using the round given on the command line if there is one."""
    runs = [folder for name in TASKS for folder in (RUNS / name).glob("*") if any(folder.glob("model_*.pt"))]
    if not runs:
        sys.exit("No saved brains yet. Start training first.")
    run = max(runs, key=lambda folder: folder.name)  # folders are named after the time they started
    saved = {round_of(file): file for file in run.glob("model_*.pt")}
    chosen = int(sys.argv[1]) if len(sys.argv) > 1 else max(saved)
    if chosen not in saved:
        sys.exit(f"No round {chosen}. Saved rounds: {sorted(saved)}")
    return run.parent.name, chosen, saved[chosen]


def main():
    kind, chosen, file = pick_brain()
    print(f"Showing round {chosen} of the {kind} run {file.parent.name}", flush=True)
    subprocess.run(["play", TASKS[kind], "--checkpoint-file", str(file), "--viewer", "native"])


if __name__ == "__main__":
    main()
