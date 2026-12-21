"""Run numbered notebooks from their saved source in isolated processes."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"
STAGES = tuple(f"{n:02d}" for n in range(1, 10))


def notebook(stage):
    matches = list(NOTEBOOKS.glob(f"{stage}_*.ipynb"))
    if len(matches) != 1:
        raise ValueError(f"Expected one notebook for {stage}.")
    return matches[0]


def execute(stage, skip_literature):
    path = notebook(stage)
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    namespace = {"__name__": "__main__"}
    for i, cell in enumerate(cells, 1):
        if cell["cell_type"] != "code":
            continue
        if skip_literature and "literature" in cell["metadata"].get("tags", []):
            continue
        source = "".join(cell["source"])
        exec(compile(source, f"{path.name} cell {i}", "exec"), namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--plan", action="store_true", help="List stages without running them.")
    parser.add_argument("--skip-literature", action="store_true")
    parser.add_argument("--execute", choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute:
        execute(args.execute, args.skip_literature)
        return
    stages = sorted(set(args.stages))
    for stage in stages:
        print(notebook(stage).name, flush=True)
    if args.plan:
        return
    if sys.version_info < (3, 11):
        parser.error("Use Python 3.12 or compatible Python 3.11.")
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="4")
    for stage in stages:
        command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--execute", stage]
        if args.skip_literature:
            command.append("--skip-literature")
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    print("Finished", ", ".join(stages))


if __name__ == "__main__":
    main()
