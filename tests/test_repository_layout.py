from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "abstract"


class RepositoryLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = json.loads((ARCHIVE / "SNAPSHOT.json").read_text(encoding="utf-8"))

    def test_archive_matches_the_declared_historical_snapshot(self):
        self.assertEqual(self.snapshot["source_commit"], "3e8d3090e519d4938c9dc79cd919cabb3de20172")
        self.assertEqual(len(self.snapshot["files"]), 66)
        for record in self.snapshot["files"]:
            path = ARCHIVE / record["path"]
            with self.subTest(path=record["path"]):
                self.assertTrue(path.resolve().is_relative_to(ARCHIVE.resolve()))
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["sha256"])
                if not record.get("outputs_cleared"):
                    content = path.read_bytes()
                    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                    self.assertEqual(blob, record["source_git_blob"])

    def test_historical_notebook_code_is_preserved_without_outputs(self):
        notebooks = [record for record in self.snapshot["files"] if record.get("outputs_cleared")]
        self.assertEqual(len(notebooks), 5)
        for record in notebooks:
            notebook = json.loads((ARCHIVE / record["path"]).read_text(encoding="utf-8"))
            sources = [cell["source"] for cell in notebook["cells"]]
            digest = hashlib.sha256(json.dumps(sources, ensure_ascii=False).encode()).hexdigest()
            self.assertEqual(digest, record["cell_sources_sha256"])
            self.assertNotIn("widgets", notebook.get("metadata", {}))
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])

    def test_current_workflow_occupies_the_repository_root(self):
        self.assertEqual(len(list((ROOT / "notebooks").glob("*.ipynb"))), 9)
        self.assertTrue((ROOT / "experiments/women_training_manifest.json").is_file())
        for relative in ("v5", "atomic_vaep_comparison", "paper_experiments", "open-data",
                         "enriched_atomic_vaep_features_competition_events.ipynb",
                         "Who_Gets_the_Credit_Abstract_LaTeX_Style.pdf"):
            self.assertFalse((ROOT / relative).exists(), relative)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("github.com/VictorYu379/womens-football-metrics-analysis.git", readme)
        self.assertNotIn("git clone https://github.com/VictorYu379/womens-atomic-vaep-lightweight-adapters.git", readme)

    def test_historical_data_exports_remain_ignored(self):
        if not shutil.which("git"):
            self.skipTest("Git is required to check publication exclusions")
        self.assertEqual(len(self.snapshot["omitted_files"]), 16)
        paths = ["abstract/" + relative for relative in self.snapshot["omitted_files"]]
        paths.extend(["data/raw/open-data/data/events/123.json", "data/test/test_features.npy",
                      "evidence/action_values.parquet", "experiments/models/A/test_predictions.npy"])
        for relative in paths:
            result = subprocess.run(["git", "check-ignore", "--no-index", "-q", "--", relative],
                                    cwd=ROOT, capture_output=True)
            self.assertEqual(result.returncode, 0, relative)


if __name__ == "__main__":
    unittest.main()
