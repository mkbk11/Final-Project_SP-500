"""Fail closed when stage inputs, outputs or parent runs change."""
import json
import tempfile
import unittest
from pathlib import Path

from experiment_io import checked_run, digest, finish_run


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.feature = self.root / "data/features/rows.csv"
        self.feature.parent.mkdir(parents=True)
        self.feature.write_text("id\n1\n", encoding="utf-8")
        self.build = self.feature.with_name("feature_build.json")
        self.build.write_text(json.dumps({
            "run_id": "trial",
            "sources": [{"path": "data/features/rows.csv", "sha256": digest(self.feature)}],
            "outputs": {"rows.csv": digest(self.feature)},
        }), encoding="utf-8")
        self.train = self.root / "output/train"
        self.train.mkdir(parents=True)
        self.model = self.train / "model.ubj"
        self.model.write_bytes(b"saved model")
        finish_run(self.root, "04", self.train)
        self.result = self.root / "output/results"
        self.result.mkdir()
        (self.result / "metrics.csv").write_text("auc\n0.5\n", encoding="utf-8")
        finish_run(self.root, "06", self.result, ("04",))

    def test_intact(self):
        self.assertEqual(checked_run(self.root, "06"), self.result)

    def test_missing_model(self):
        self.model.unlink()
        with self.assertRaises(FileNotFoundError):
            checked_run(self.root, "06")

    def test_changed_model(self):
        self.model.write_bytes(b"wrong model")
        with self.assertRaises(ValueError):
            checked_run(self.root, "06")

    def test_changed_features(self):
        self.feature.write_text("id\n2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            checked_run(self.root, "04")

    def test_new_parent_requires_new_comparison(self):
        self.model.write_bytes(b"new model")
        finish_run(self.root, "04", self.train)
        with self.assertRaisesRegex(ValueError, "Rerun 06"):
            checked_run(self.root, "06")

    def test_new_build_cannot_use_old_models(self):
        self.build.write_text(self.build.read_text().replace("trial", "second"))
        with self.assertRaises(FileNotFoundError):
            checked_run(self.root, "04")


if __name__ == "__main__":
    unittest.main()
