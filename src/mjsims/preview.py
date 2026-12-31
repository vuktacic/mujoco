"""Watch a saved brain do the reach task. Newest by default, or give a round: preview 100"""

import subprocess
import sys
from pathlib import Path

RUNS = Path(__file__).parents[2] / "logs/rsl_rl/reach"


def round_of(file):
    return int(file.stem.split("_")[1])


def main():
    runs = sorted(folder for folder in RUNS.glob("*") if any(folder.glob("model_*.pt")))
    if not runs:
        sys.exit("No saved brains yet. Start training first.")
    saved = {round_of(file): file for file in runs[-1].glob("model_*.pt")}
    chosen = int(sys.argv[1]) if len(sys.argv) > 1 else max(saved)
    if chosen not in saved:
        sys.exit(f"No round {chosen}. Saved rounds: {sorted(saved)}")
    print(f"Showing round {chosen} of the run {runs[-1].name}", flush=True)
    subprocess.run(["play", "Mjsims-Reach", "--checkpoint-file", str(saved[chosen]), "--viewer", "native"])


if __name__ == "__main__":
    main()
