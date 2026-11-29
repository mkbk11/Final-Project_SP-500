"""Register ORIGINAL saved predictions/states. Never fit, infer, or run notebooks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB))

import pandas as pd
from utils.data_loader import MODEL_SPECS, ROOT, asset_integrity, manifest, source_digest, validate_predictions


def sync_snapshot():
    """Rebuild the manifest from committed source assets, without running research."""
    snapshot = manifest()
    paths = [entry["path"] for entry in snapshot["assets"].values()]
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", *paths],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    if dirty:
        raise ValueError("Commit or restore changes to source assets before syncing the snapshot.")
    tracked = set(subprocess.run(
        ["git", "ls-files", "-z", "--", *paths],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout.decode("utf-8").split("\0"))
    for entry in snapshot["assets"].values():
        path = entry["path"]
        source = (ROOT / path).resolve()
        if path not in tracked or not source.is_relative_to(ROOT.resolve()) or not source.is_file():
            raise ValueError(f"Missing committed source asset: {path}")
        entry["sha256"] = source_digest(source)
    snapshot["hash_policy"] = "sha256_lf_text_v1"
    snapshot["source_commit"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.strip()
    target = WEB / "data/manifest.json"
    temp = target.with_suffix(".json.tmp")
    temp.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(target)
    failures = asset_integrity()
    if failures:
        raise ValueError("Snapshot failed after sync: " + ", ".join(failures))
    print(f"Synced and verified {len(paths)} committed source assets at {snapshot['source_commit'][:7]}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=MODEL_SPECS)
    group.add_argument("--states", action="store_true", help="Register original Notebook 09 states.csv")
    group.add_argument("--verify", action="store_true", help="Verify the bundled research snapshot without writing")
    group.add_argument("--sync-snapshot", action="store_true", help="Rebuild hashes from committed source assets without training")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--source-run", help="Original run ID/path; record provenance, not a display label")
    args = parser.parse_args()
    if args.sync_snapshot:
        sync_snapshot()
        return
    if args.verify:
        failures = asset_integrity()
        if failures:
            parser.exit(1, "Source integrity failure: " + ", ".join(failures) + "\n")
        print("All frozen source assets match their SHA256 fingerprints.")
        return
    if args.file is None or not args.source_run:
        parser.error("--file and --source-run are required for registration")
    if not args.file.is_file():
        parser.error("The input file does not exist")
    raw = pd.read_csv(args.file, encoding="utf-8-sig", float_precision="round_trip")
    if args.model:
        validate_predictions(raw, args.model)
        key = args.model
    else:
        if len(raw.columns) < 2 or "state" not in raw:
            parser.error("Expected a dated state column from Notebook 09")
        dates = pd.to_datetime(raw.iloc[:, 0], errors="raise")
        if dates.isna().any() or dates.duplicated().any() or not raw.state.isin(["Bear", "Sideways", "Bull"]).all():
            parser.error("States must be dated uniquely and named Bear, Sideways or Bull")
        key = "states"
    digest = hashlib.sha256(args.file.read_bytes()).hexdigest()
    target = WEB / "data/imported" / f"{key}_{digest[:12]}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() != args.file.resolve():
        shutil.copy2(args.file, target)
    registry = WEB / "data/predictions.json"
    config = json.loads(registry.read_text())
    record = {"path": target.relative_to(WEB).as_posix(), "sha256": digest, "source_run": args.source_run}
    # Preserve the previous registry; original research files are never changed.
    backup = registry.with_name("predictions.previous.json")
    shutil.copy2(registry, backup)
    if args.model:
        config["models"][args.model] = record
    else:
        config["states"] = record
    temp = registry.with_suffix(".json.tmp")
    temp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    temp.replace(registry)
    print(f"Validated and registered {key}: {len(raw):,} original rows. No model training or inference.")


if __name__ == "__main__":
    main()
