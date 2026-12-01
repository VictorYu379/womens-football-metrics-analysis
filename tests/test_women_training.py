from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vaep_study.hgb import training_split
from vaep_study.validation import match_splitter
from women_training import selected_games, train_women_pair
from vaep_study.config import parameters as study_parameters
from study_paths import ROOT, BUDGETS, COMMON_SEEDS, read_json, digest


class WomenTrainingTests(unittest.TestCase):
    def setUp(self):
        self.game_ids = np.repeat(np.arange(60), 30)
        self.indices = np.arange(50 * 30)
        self.labels = np.tile([0, 0, 1], 600)
        self.model = SimpleNamespace(early_stopping=True, validation_fraction=0.1, _random_seed=1608637542)

    def test_whole_matches_and_budget(self):
        fitting, validation, stopping = match_splitter(self.game_ids)(self.model, self.labels, self.indices)
        fitting_games = set(self.game_ids[fitting])
        validation_games = set(self.game_ids[validation])
        self.assertTrue(stopping)
        self.assertEqual(len(fitting_games), 45)
        self.assertEqual(len(validation_games), 5)
        self.assertFalse(fitting_games & validation_games)
        np.testing.assert_array_equal(np.sort(np.concatenate([fitting, validation])), self.indices)
        self.assertFalse(set(self.game_ids[validation]) & set(range(50, 60)))

    def test_matches_existing_continuation_recipe(self):
        fitting, validation, _ = match_splitter(self.game_ids)(self.model, self.labels, self.indices)
        old_fitting, old_validation, _ = training_split(self.model, self.labels, self.indices)
        _, held_out = train_test_split(np.unique(self.game_ids[self.indices]), test_size=0.1,
            random_state=self.model._random_seed)
        ordered = np.concatenate([old_fitting, old_validation])
        mask = np.isin(self.game_ids[ordered], held_out)
        np.testing.assert_array_equal(fitting, ordered[~mask])
        np.testing.assert_array_equal(validation, ordered[mask])

    def test_validation_matches_do_not_depend_on_target_labels(self):
        first = match_splitter(self.game_ids)(self.model, self.labels, self.indices)[1]
        second = match_splitter(self.game_ids)(self.model, 1 - self.labels, self.indices)[1]
        np.testing.assert_array_equal(np.sort(first), np.sort(second))

    def test_validation_fraction_counts_matches_with_unequal_action_counts(self):
        game_ids = np.repeat(np.arange(50), np.arange(20, 70))
        indices = np.arange(len(game_ids))
        labels = np.arange(len(game_ids)) % 3 == 0
        fitting, validation, _ = match_splitter(game_ids)(self.model, labels, indices)
        self.assertEqual(len(np.unique(game_ids[validation])), 5)
        self.assertFalse(set(game_ids[fitting]) & set(game_ids[validation]))
        for game in np.unique(game_ids[validation]):
            np.testing.assert_array_equal(np.sort(validation[game_ids[validation] == game]),
                np.flatnonzero(game_ids == game))

    def test_training_code_hashes_use_stable_checkout_line_endings(self):
        self.assertIn("*.py text eol=lf", (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines())

    def test_nested_samples_and_original_seeds(self):
        pool = list(range(540))
        for seed in (17, 29, 43):
            small = selected_games(pool, 50, seed)
            large = selected_games(pool, 100, seed)
            np.testing.assert_array_equal(small, large[:50])
            np.testing.assert_array_equal(small, np.random.default_rng(seed).permutation(pool)[:50])
        self.assertEqual(set(selected_games(pool, 540, 42)), set(pool))

    def test_refuses_unsupported_budgets_and_disabled_stopping(self):
        with self.assertRaises(ValueError):
            selected_games(list(range(540)), 25, 17)
        self.model.early_stopping = False
        with self.assertRaises(ValueError):
            match_splitter(self.game_ids)(self.model, self.labels, self.indices)

    def training_fixture(self, root):
        games = np.repeat(np.arange(550), 4)
        features = np.random.default_rng(17).normal(size=(len(games), 3)).astype(np.float32)
        metadata = pd.DataFrame({"game_id": games, "scores": np.tile([0, 0, 0, 1], 550),
                                 "concedes": np.tile([0, 1, 0, 0], 550)})
        return SimpleNamespace(root=Path(root), metadata=metadata, features=features,
            test=np.flatnonzero(games >= 540), manifest={"signature": {"pool_games": list(range(540)),
            "features": ["first", "second", "third"], "input_sha256": "synthetic-input"}})

    def test_both_checkpoints_are_saved_and_resume_verifies_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = self.training_fixture(temporary)
            small_parameters = lambda target: {**study_parameters(target), "max_iter": 3,
                "early_stopping": True, "min_samples_leaf": 5, "max_leaf_nodes": 7}
            with patch("women_training.parameters", side_effect=small_parameters), patch("women_training.log"):
                record = train_women_pair(data, 50, 17, threads=1)
                directory = Path(temporary) / "experiments/retrained/women_match/b050_s17"
                for target in ("scores", "concedes"):
                    self.assertEqual(joblib.load(directory / f"{target}.joblib").n_iter_, 3)
                self.assertEqual(np.load(directory / "test_predictions.npy").shape, (40, 2))
                self.assertEqual(len(record["training_games"]), 45)
                self.assertEqual(len(record["validation_games"]), 5)
                with patch("women_training.fit_hgb", side_effect=AssertionError("Unexpected refit")):
                    self.assertEqual(train_women_pair(data, 50, 17)["fingerprint"], record["fingerprint"])
                with (directory / "scores.joblib").open("ab") as stream:
                    stream.write(b"changed")
                with self.assertRaisesRegex(RuntimeError, "missing or changed"):
                    train_women_pair(data, 50, 17)

    def test_training_rejects_test_match_leakage_before_fitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = self.training_fixture(temporary)
            selected = selected_games(range(540), 50, 17)
            data.test = np.append(data.test, np.flatnonzero(data.metadata.game_id.eq(selected[0]))[0])
            with self.assertRaisesRegex(ValueError, "overlaps the test"):
                train_women_pair(data, 50, 17)

    @unittest.skipUnless((ROOT / "experiments/women_training_manifest.json").exists(), "W release is not published yet")
    def test_published_w_curve_has_every_checkpoint_and_disjoint_matches(self):
        manifest = read_json(ROOT / "experiments/women_training_manifest.json")
        design = read_json(ROOT / "data/design/manifest.json")
        expected = {(budget, seed) for budget in BUDGETS
                    for seed in ((42,) if budget == 540 else COMMON_SEEDS)}
        self.assertEqual({(run["budget"], run["seed"]) for run in manifest["runs"]}, expected)
        self.assertEqual(len(manifest["runs"]), 31)
        self.assertEqual(manifest["validation_split"], "whole_match")
        self.assertEqual(manifest["parameters"], {target: study_parameters(target) for target in ("scores", "concedes")})
        for field, relative in (("training_sha256", "src/women_training.py"),
                                ("hgb_sha256", "src/vaep_study/hgb.py"),
                                ("splitter_sha256", "src/vaep_study/validation.py")):
            self.assertEqual(manifest[field], digest(ROOT / relative))
        for run in manifest["runs"]:
            selected = set(selected_games(design["pool_games"], run["budget"], run["seed"]))
            fitting, validation = set(run["training_games"]), set(run["validation_games"])
            self.assertEqual(fitting | validation, selected)
            self.assertFalse(fitting & validation)
            self.assertFalse(selected & set(design["test_games"]))
            self.assertEqual(len(validation), int(np.ceil(run["budget"] * 0.1)))
            for target in ("scores", "concedes"):
                self.assertTrue((ROOT / run["directory"] / f"{target}.joblib").is_file())


if __name__ == "__main__":
    unittest.main()
