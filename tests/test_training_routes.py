from contextlib import ExitStack
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from study_paths import read_json, write_json
from vaep_study.config import PENALTIES
from vaep_study.validation import match_splitter

SPECIFICATION = importlib.util.spec_from_file_location("release_training_entrypoint", ROOT / "scripts/train.py")
training = importlib.util.module_from_spec(SPECIFICATION)
SPECIFICATION.loader.exec_module(training)


class TrainingRouteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.experiments = self.root / "experiments"
        games = np.repeat(np.arange(550), 4)
        metadata = pd.DataFrame({"game_id": games, "type_name": "pass",
            "scores": np.tile([0, 0, 0, 1], 550), "concedes": np.tile([0, 1, 0, 0], 550)})
        self.data = SimpleNamespace(women=np.zeros((len(games), 3)), women_meta=metadata,
            test=np.flatnonzero(games >= 540), manifest={"pool_games": list(range(540)),
            "input_sha256": {"women": "synthetic-women", "men": "synthetic-men"}})
        self.source = SimpleNamespace(early_stopping=True, validation_fraction=.1, _random_seed=1608637542)
        source_directory = self.experiments / "models/C"
        source_directory.mkdir(parents=True)
        for target in ("scores", "concedes"):
            joblib.dump(self.source, source_directory / f"{target}.joblib")
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch.object(training, "ROOT", self.root))
        self.patches.enter_context(patch.object(training, "EXPERIMENTS", self.experiments))
        self.fit = self.patches.enter_context(patch.object(training, "fit_hgb", side_effect=self.fit_pair))
        self.patches.enter_context(patch.object(training, "predict_rows",
            side_effect=lambda model, matrix, indices, threads: np.full(len(indices), .25)))
        self.calibrate = self.patches.enter_context(patch.object(training, "fit_calibration",
            side_effect=lambda probability, labels, method, action_types, penalty: {"kind": method}))
        self.patches.enter_context(patch.object(training, "apply_calibration",
            side_effect=lambda probability, fitted, action_types: np.full(len(probability), .25)))

    def fit_pair(self, matrix, labels, indices, **arguments):
        fitting, validation, stopping = arguments["splitter"](arguments["source"], labels, indices)
        self.assertTrue(stopping)
        return SimpleNamespace(model=arguments["source"], training_indices=fitting,
            validation_indices=validation, diagnostics={"total_iterations": 3})

    def run_training(self, stage="continued", method="beta"):
        training.train_run(self.data, stage, "C", 50, 17, method)
        directory = self.experiments / "retrained" / stage / "C" / f"{method}_b050_s17"
        return directory, read_json(directory / "complete.json")

    def test_continuation_uses_the_same_whole_match_split_as_w_training(self):
        directory, record = self.run_training()
        self.assertEqual(self.fit.call_count, 2)
        self.assertEqual(record["specification"]["validation_unit"], "match")
        self.assertEqual(record["specification"]["validation_fraction"], .1)
        self.assertFalse(record["specification"]["refit_after_validation"])
        games = self.data.women_meta.game_id.to_numpy()
        indices = np.flatnonzero(np.isin(games, record["games"]))
        for target in ("scores", "concedes"):
            expected = match_splitter(games)(self.source, self.data.women_meta[target].to_numpy(), indices)[1]
            np.testing.assert_array_equal(np.load(directory / f"{target}_validation_indices.npy"), expected)
            details = record["diagnostics"][target]
            fitting, validation = set(details["training_games"]), set(details["validation_games"])
            self.assertEqual((len(fitting), len(validation)), (45, 5))
            self.assertFalse(fitting & validation)
            self.assertEqual(fitting | validation, set(record["games"]))
            self.assertFalse((fitting | validation) & set(range(540, 550)))

    def test_verified_continuation_cache_is_reused(self):
        self.run_training()
        self.fit.reset_mock()
        self.run_training()
        self.fit.assert_not_called()

    def test_missing_or_changed_cache_protocol_is_rejected(self):
        directory, record = self.run_training()
        marker = directory / "complete.json"
        incompatible = {**record, "specification": {**record["specification"], "validation_fraction": .2}}
        missing = {key: value for key, value in record.items() if key != "specification"}
        for saved in (incompatible, missing):
            with self.subTest(specification=saved.get("specification")):
                write_json(marker, saved)
                self.fit.reset_mock()
                with self.assertRaisesRegex(RuntimeError, "protocol is missing or changed"):
                    self.run_training()
                self.fit.assert_not_called()

    def test_changed_checkpoint_or_missing_validation_indices_is_rejected(self):
        directory, record = self.run_training()
        checkpoint = directory / "scores.joblib"
        original = checkpoint.read_bytes()
        checkpoint.write_bytes(original + b"changed")
        with self.assertRaisesRegex(RuntimeError, "artifact is missing or changed"):
            self.run_training()
        checkpoint.write_bytes(original)
        (directory / "scores_validation_indices.npy").unlink()
        with self.assertRaisesRegex(RuntimeError, "artifact is missing or changed"):
            self.run_training()

    def test_action_context_uses_whole_matches_then_refits_all_selected_data(self):
        _, record = self.run_training("adapter", "context")
        self.fit.assert_not_called()
        self.assertEqual(record["specification"]["validation_unit"], "match")
        self.assertEqual(record["specification"]["validation_fraction"], .2)
        self.assertTrue(record["specification"]["refit_after_validation"])
        selected = np.random.default_rng(17).permutation(np.arange(540))[:50]
        expected = set(np.random.default_rng(1017).permutation(selected)[:10])
        for target in ("scores", "concedes"):
            self.assertEqual(set(record["diagnostics"][target]["validation_games"]), expected)
        fitting_sizes = [len(call.args[1]) for call in self.calibrate.call_args_list]
        self.assertEqual(fitting_sizes, ([40 * 4] * len(PENALTIES) + [50 * 4]) * 2)

    def test_other_adapters_do_not_create_a_validation_split(self):
        for method in ("intercept", "logistic", "beta"):
            with self.subTest(method=method):
                _, record = self.run_training("adapter", method)
                self.assertEqual(record["specification"]["validation_unit"], "none")
                self.assertIsNone(record["specification"]["validation_fraction"])
                for target in ("scores", "concedes"):
                    self.assertEqual(record["diagnostics"][target]["validation_games"], [])
        self.fit.assert_not_called()

    def test_changed_adapter_selection_grid_invalidates_cache(self):
        self.run_training("adapter", "context")
        self.calibrate.reset_mock()
        with patch.object(training, "PENALTIES", (.01, .1)):
            with self.assertRaisesRegex(RuntimeError, "protocol is missing or changed"):
                self.run_training("adapter", "context")
        self.calibrate.assert_not_called()

    def test_continuation_rejects_test_matches_and_generic_w_route(self):
        selected = np.random.default_rng(17).permutation(np.arange(540))[:50]
        self.data.test = np.append(self.data.test, np.flatnonzero(self.data.women_meta.game_id.eq(selected[0]))[0])
        with self.assertRaisesRegex(ValueError, "overlaps the test"):
            self.run_training()
        with self.assertRaisesRegex(ValueError, "whole-match women's training route"):
            training.train_run(self.data, "women", "C", 50, 17, "beta")
        self.fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
