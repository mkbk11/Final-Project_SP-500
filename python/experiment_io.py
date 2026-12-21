import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_files(root, files):
    if not files:
        raise ValueError("Empty experiment manifest.")
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError(f"Missing experiment file: {name}")
        if not path.stat().st_size or digest(path) != expected:
            raise ValueError(f"File changed or empty: {name}")


def current_run(root):
    path = root / "data/features/feature_build.json"
    if not path.is_file():
        raise FileNotFoundError("Run notebooks 01 and 02 first.")
    build = read_json(path)
    verify_files(root, {item["path"]: item["sha256"] for item in build["sources"]})
    verify_files(root, {"data/features/" + k: v for k, v in build["outputs"].items()})
    return root / "output/runs" / build["run_id"]


def checked_run(root, stage, seen=None):
    seen = set() if seen is None else seen
    index = current_run(root) / f"{stage}.json"
    if not index.is_file():
        raise FileNotFoundError(f"Run notebook {stage} for this feature build first.")
    record = read_json(index)
    if record["stage"] != stage or record["build"] != digest(root / "data/features/feature_build.json"):
        raise ValueError(f"Stale stage {stage}.")
    for parent, expected in record["parents"].items():
        if parent >= stage or digest(index.with_name(parent + ".json")) != expected:
            raise ValueError(f"Stage {parent} changed. Rerun {stage}.")
        if parent not in seen:
            checked_run(root, parent, seen)
    verify_files(root, record["files"])
    seen.add(stage)
    return root / record["directory"]


def finish_run(root, stage, directory, parents=(), extra=()):
    index = current_run(root)
    index.mkdir(parents=True, exist_ok=True)
    files = sorted(p for d in (directory, *extra) for p in d.rglob("*")
                   if p.is_file() and p.suffix != ".log")
    record = {
        "stage": stage,
        "directory": directory.relative_to(root).as_posix(),
        "build": digest(root / "data/features/feature_build.json"),
        "parents": {s: digest(index / f"{s}.json") for s in parents},
        "files": {p.relative_to(root).as_posix(): digest(p) for p in files},
    }
    verify_files(root, record["files"])
    tmp = index / f"{stage}.tmp"
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(index / f"{stage}.json")
