"""Keep embedded helpers in sync without requiring imports from a notebook."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sync(check=True):
    module = (ROOT / "python/experiment_io.py").read_text(encoding="utf-8")
    # Notebooks import dependencies in their first cell.
    sources = {"experiment-io": module.split("\n\n", 1)[1].strip()}
    changed = []
    for path in sorted((ROOT / "notebooks").glob("0?_*.ipynb")):
        book = json.loads(path.read_bytes())
        dirty = False
        for cell in book["cells"]:
            for tag in cell["metadata"].get("tags", []):
                if tag != "experiment-io" and not tag.startswith("shared-"):
                    continue
                text = "".join(cell["source"]).rstrip()
                # The first numbered notebook owns each shared block.
                if sources.setdefault(tag, text) != text:
                    cell["source"] = sources[tag].splitlines(keepends=True)
                    dirty = True
        if dirty:
            changed.append(path.name)
            if not check:
                path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n",
                                encoding="utf-8", newline="\n")
    if check and changed:
        raise ValueError(f"Shared cells differ in {changed}. Run python python/sync_notebooks.py")
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    print("Shared cells checked. Changed:", sync(parser.parse_args().check))
