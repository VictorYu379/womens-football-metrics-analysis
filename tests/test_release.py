from io import BytesIO
import copy
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import release_inputs
from release_inference import checkpoint_directories, predict_all, predict_pair
from study_paths import digest, write_json


class ConstantEstimator:
    def predict_proba(self, features):
        return np.tile([0.8, 0.2], (len(features), 1))


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_downloader_needs_only_experiment_configuration(self):
        write_json(self.root / "data/design/manifest.json", {"pool_games": [100], "test_games": [200]})
        downloaded = []

        def fetch(relative, destination):
            downloaded.append(relative)
            target = destination / relative
            payload = [{"match_id": 100}, {"match_id": 200}, {"match_id": 300}] if "matches/" in relative else []
            write_json(target, payload)
            return target

        with patch.object(release_inputs, "fetch_file", side_effect=fetch):
            actual = release_inputs.download_inputs(self.root, workers=1)
        self.assertEqual(actual, [100, 200])
        self.assertIn("data/events/100.json", downloaded)
        self.assertIn("data/lineups/200.json", downloaded)
        self.assertNotIn("data/events/300.json", downloaded)
        self.assertFalse((self.root / "data/prepared").exists())

    def test_missing_upstream_match_fails_before_event_download(self):
        write_json(self.root / "data/design/manifest.json", {"pool_games": [100], "test_games": [200]})

        def fetch(relative, destination):
            self.assertNotIn("events/", relative)
            target = destination / relative
            write_json(target, [])
            return target

        with patch.object(release_inputs, "fetch_file", side_effect=fetch):
            with self.assertRaisesRegex(ValueError, "lacks 2"):
                release_inputs.download_inputs(self.root)

    def test_download_validates_json_before_publishing(self):
        target = self.root / "data/events/100.json"
        with patch.object(release_inputs.time, "sleep"):
            with self.assertRaises(json.JSONDecodeError):
                release_inputs.fetch_file("data/events/100.json", self.root,
                    opener=lambda *args, **kwargs: BytesIO(b"incomplete JSON"))
        self.assertFalse(target.exists())
        self.assertFalse(target.with_name(target.name + ".download").exists())

    def inference_fixture(self):
        records = []
        directory = self.root / "experiments/models/A"
        directory.mkdir(parents=True)
        for target in ("scores", "concedes"):
            path = directory / f"{target}.joblib"
            joblib.dump(ConstantEstimator(), path)
            records.append({"path": path.relative_to(self.root).as_posix(), "sha256": digest(path)})
        write_json(self.root / "experiments/model_manifest.json", {
            "scikit_learn_version": sklearn.__version__, "files": records})
        inputs = self.root / "data/test"
        inputs.mkdir(parents=True)
        np.save(inputs / "test_features.npy", np.zeros((3, 256), dtype=np.float32))
        pd.DataFrame({"type_name": ["pass", "tackle", "pass"]}).to_parquet(inputs / "test_actions.parquet")
        return directory, inputs

    def test_models_are_discovered_without_prediction_files(self):
        directory, inputs = self.inference_fixture()
        self.assertEqual(checkpoint_directories(self.root), [(directory, "A")])
        self.assertFalse((directory / "test_predictions.npy").exists())

    def test_fresh_women_checkpoints_are_discovered_and_evaluated(self):
        self.inference_fixture()
        records = json.loads((self.root / "experiments/model_manifest.json").read_text())["files"]
        for relative in ("experiments/models/D", "experiments/runs/D/women_match/b050_s17"):
            directory = self.root / relative
            directory.mkdir(parents=True)
            for target in ("scores", "concedes"):
                path = directory / f"{target}.joblib"
                joblib.dump(ConstantEstimator(), path)
                records.append({"path": path.relative_to(self.root).as_posix(), "sha256": digest(path)})
        write_json(self.root / "experiments/model_manifest.json", {
            "scikit_learn_version": sklearn.__version__, "files": records})
        report = predict_all(self.root)
        self.assertEqual(len(report), 3)
        women = self.root / "experiments/runs/D/women_match/b050_s17"
        self.assertIn((women, "D"), checkpoint_directories(self.root))
        np.testing.assert_allclose(np.load(women / "test_predictions.npy"), 0.2)
        self.assertTrue(all(item["reused"] for item in predict_all(self.root)))

    def test_inference_cache_is_invalidated_by_features_or_action_types(self):
        directory, inputs = self.inference_fixture()
        self.assertFalse(predict_all(self.root)[0]["reused"])
        np.testing.assert_allclose(np.load(directory / "test_predictions.npy"), 0.2)
        self.assertTrue(predict_all(self.root)[0]["reused"])
        np.save(inputs / "test_features.npy", np.ones((3, 256), dtype=np.float32))
        self.assertFalse(predict_all(self.root)[0]["reused"])
        pd.DataFrame({"type_name": ["foul", "tackle", "pass"]}).to_parquet(inputs / "test_actions.parquet")
        self.assertFalse(predict_all(self.root)[0]["reused"])

    def test_checkpoint_pointer_or_changed_bytes_are_rejected(self):
        directory, inputs = self.inference_fixture()
        (directory / "scores.joblib").write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "Git LFS"):
            predict_all(self.root)

    def test_wrong_feature_width_fails_before_inference(self):
        directory, inputs = self.inference_fixture()
        np.save(inputs / "test_features.npy", np.zeros((3, 255), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "256 features"):
            predict_all(self.root)

    def test_continuation_prefix_reuse_matches_complete_estimator(self):
        features = np.random.default_rng(17).normal(size=(120, 5))
        labels = (features[:, 0] > 0).astype(int)
        directory = self.root / "experiments/runs/A/continued_match/b050_s17"
        directory.mkdir(parents=True)
        base_directory = self.root / "experiments/models/A"
        base_directory.mkdir(parents=True)
        with threadpool_limits(limits=1):
            source = HistGradientBoostingClassifier(max_iter=3, min_samples_leaf=5,
                warm_start=True, early_stopping=False, random_state=42).fit(features, labels)
            continued = copy.deepcopy(source)
            continued.set_params(max_iter=5)
            continued.fit(features, labels)
            for target in ("scores", "concedes"):
                joblib.dump(source, base_directory / f"{target}.joblib")
                joblib.dump(continued, directory / f"{target}.joblib")
            base_probability = np.tile(source.predict_proba(features)[:, 1, None], (1, 2))
            complete = predict_pair(directory, "A", features, None, root=self.root, reuse_prefix=False)
            reused = predict_pair(directory, "A", features, None, root=self.root, base_probability=base_probability)
        np.testing.assert_allclose(reused, complete, rtol=1e-12, atol=1e-12)
        changed = copy.deepcopy(continued)
        changed._predictors[0][0].nodes["value"][0] += 1
        joblib.dump(changed, directory / "scores.joblib")
        with self.assertRaisesRegex(ValueError, "preserve"):
            predict_pair(directory, "A", features, None, root=self.root, base_probability=base_probability)


if __name__ == "__main__":
    unittest.main()
