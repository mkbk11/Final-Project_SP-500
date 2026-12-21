"""Synchronize standalone stage scripts with the nine SP500 notebooks.

Only cell source is copied. Saved notebook outputs and attachments are ignored.
The literature comparison cells are extracted into separate optional scripts.
Use --check to report drift without changing any files.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
SCRIPT_DIR = Path(__file__).resolve().parent
LITERATURE_STAGES = {"04", "05", "08", "09"}


def render(notebook_path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    stage = notebook_path.name[:2]
    cells = notebook["cells"]
    literature_cell = next(
        (i for i, cell in enumerate(cells)
         if cell["cell_type"] == "code"
         and "SECTION='" + stage + "_" in "".join(cell["source"])),
        None,
    )
    if stage in LITERATURE_STAGES and literature_cell is None:
        raise ValueError(f"Literature cell missing from {notebook_path.name}")

    digest = hashlib.sha256(notebook_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    prefix = (
        f'"""Standalone source from {notebook_path.name}.\n'
        f"Notebook SHA256: {digest}\n"
        'Run from any directory; outputs go to the SP500 project.\n"""\n\n'
        "import os as _sp500_os\n"
        "from pathlib import Path as _Sp500Path\n"
        "_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')\n"
        "_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])\n\n"
    )
    main = [prefix]
    literature = [prefix]
    for i, cell in enumerate(cells):
        source = "".join(cell["source"])
        if not source.strip():
            continue
        if cell["cell_type"] == "markdown":
            if literature_cell is not None and i > literature_cell:
                continue
            lines = ["# " + line if line else "#" for line in source.splitlines()]
            main.append(f"# %% [markdown] notebook cell {i}\n" + "\n".join(lines) + "\n\n")
        elif cell["cell_type"] == "code":
            target = literature if i == literature_cell else main
            target.append(f"# %% notebook cell {i}\n{source.rstrip()}\n\n")
    main_text = "".join(main)
    ast.parse(main_text, filename=notebook_path.name)
    outputs = {SCRIPT_DIR / f"{notebook_path.stem}.py": main_text}
    if literature_cell is not None:
        lit_text = "".join(literature)
        ast.parse(lit_text, filename=notebook_path.name + ": literature")
        outputs[SCRIPT_DIR / f"literature_{stage}.py"] = lit_text
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check generated scripts without writing")
    args = parser.parse_args()
    generated = {}
    notebooks = sorted(NOTEBOOK_DIR.glob("[0-9][0-9]_*.ipynb"))
    if [p.name[:2] for p in notebooks] != [f"{i:02d}" for i in range(1, 10)]:
        parser.error("Expected one notebook per stage 01-09 under notebooks/")
    for notebook_path in notebooks:
        generated.update(render(notebook_path))
    changed = [p for p, content in generated.items()
               if not p.exists() or p.read_text(encoding="utf-8") != content]
    if args.check:
        for path in changed:
            print("Out of sync:", path.relative_to(ROOT))
        if changed:
            raise SystemExit(1)
        print(f"All {len(generated)} generated scripts match the notebooks.")
        return
    for path in changed:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(generated[path])
        print("Wrote", path.relative_to(ROOT))
    print(f"Checked {len(generated)} scripts; changed {len(changed)}.")


if __name__ == "__main__":
    main()
