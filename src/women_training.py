import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
from threadpoolctl import threadpool_limits

from study_paths import ROOT, TARGETS, BUDGETS, COMMON_SEEDS
from vaep_study.config import parameters
from vaep_study.hgb import fit_hgb, predict_rows, implementation_hash
from vaep_study.storage import digest, read_json, write_json, save_array, save_model, complete, seal, log
from vaep_study.validation import match_splitter


def prepare_women_training(root=ROOT):
    root = Path(root)
    from release_inputs import ensure_inputs
    ensure_inputs(root=root)
    design = read_json(root / "data/design/manifest.json")
    source = root / "data/prepared/women_atomic_vaep_rows_ltr_n5_h10_v2.parquet"
    directory = root / "experiments/retrained/women_match/data"
    directory.mkdir(parents=True, exist_ok=True)
    signature = {"input_sha256": digest(source), "features": design["features"],
                 "pool_games": design["pool_games"], "test_games": design["test_games"]}
    if len(signature["features"]) != 256 or set(signature["pool_games"]) & set(signature["test_games"]):
        raise ValueError("Invalid feature order or overlapping development/test matches")
    marker = directory / "manifest.json"
    if marker.exists():
        manifest = read_json(marker)
        if manifest["signature"] != signature:
            raise RuntimeError("Women training inputs changed; use a separate training directory")
        for filename, checksum in manifest["files_sha256"].items():
            if digest(directory / filename) != checksum:
                raise RuntimeError(f"Women training cache changed: {filename}")
    else:
        source_rows = parquet.ParquetFile(source)
        features = np.lib.format.open_memmap(directory / "features.npy", mode="w+", dtype="float32",
            shape=(source_rows.metadata.num_rows, len(signature["features"])))
        offset = 0
        for batch in source_rows.iter_batches(batch_size=8192, columns=signature["features"]):
            values = batch.to_pandas().to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("Training features must be finite")
            features[offset:offset + len(values)] = values
            offset += len(values)
        features.flush()
        del features
        metadata = pd.read_parquet(source, columns=["game_id", "action_id", *TARGETS])
        if metadata.duplicated(["game_id", "action_id"]).any():
            raise ValueError("Duplicate women's action identifiers")
        metadata.to_parquet(directory / "metadata.parquet", index=False)
        manifest = {"signature": signature, "files_sha256": {
            filename: digest(directory / filename) for filename in ("features.npy", "metadata.parquet")}}
        write_json(marker, manifest)
    metadata = pd.read_parquet(directory / "metadata.parquet")
    games = metadata.game_id.to_numpy()
    pool = np.flatnonzero(np.isin(games, signature["pool_games"]))
    test = np.flatnonzero(np.isin(games, signature["test_games"]))
    if len(pool) != 1586819 or len(test) != 669582 or len(pool) + len(test) != len(games):
        raise ValueError("Unexpected development/test allocation")
    test_actions = pd.read_parquet(root / "data/test/test_actions.parquet", columns=["game_id", "action_id"])
    np.testing.assert_array_equal(metadata.iloc[test][["game_id", "action_id"]].to_numpy(), test_actions.to_numpy())
    return SimpleNamespace(root=root, manifest=manifest, metadata=metadata, pool=pool, test=test,
        features=np.load(directory / "features.npy", mmap_mode="r"))


def selected_games(pool_games, budget, seed):
    if budget not in BUDGETS or budget > len(pool_games):
        raise ValueError("Unsupported women's match budget")
    return np.random.default_rng(seed).permutation(np.array(sorted(pool_games)))[:budget]


def train_women_pair(data, budget, seed, threads=6):
    seed = 42 if budget == 540 else seed
    if budget < 540 and seed not in COMMON_SEEDS:
        raise ValueError("The W curve uses seeds 17, 29 and 43")
    selected = selected_games(data.manifest["signature"]["pool_games"], budget, seed)
    game_ids = data.metadata.game_id.to_numpy()
    indices = np.flatnonzero(np.isin(game_ids, selected))
    if np.intersect1d(indices, data.test).size or len(np.unique(game_ids[indices])) != budget:
        raise ValueError("Training budget overlaps the test set or is incomplete")
    specification = {"validation_split": "whole_match", "validation_fraction": 0.1,
        "budget": budget, "seed": seed, "games": sorted(map(int, selected)),
        "input_sha256": data.manifest["signature"]["input_sha256"],
        "feature_order": data.manifest["signature"]["features"],
        "parameters": {target: parameters(target) for target in TARGETS},
        "hgb_sha256": implementation_hash(), "training_sha256": digest(Path(__file__)),
        "splitter_sha256": digest(Path(__file__).parent / "vaep_study/validation.py")}
    fingerprint = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    directory = data.root / f"experiments/retrained/women_match/b{budget:03d}_s{seed}"
    existing = complete(directory, fingerprint, verify=True)
    if existing is not None:
        log(f"Verified existing W-{budget}, seed {seed}")
        return existing
    directory.mkdir(parents=True, exist_ok=True)
    diagnostics = {}
    predictions = []
    filenames = []
    validation_games = None
    training_games = None
    for target in TARGETS:
        log(f"Training W-{budget}, seed {seed}, {target}")
        fitted = fit_hgb(data.features, data.metadata[target].to_numpy(), indices,
            parameters=parameters(target), splitter=match_splitter(game_ids), threads=threads,
            progress=lambda status: log(f"W-{budget}/{seed}/{target}: {status['added_iterations']} rounds"))
        target_validation = sorted(map(int, np.unique(game_ids[fitted.validation_indices])))
        target_training = sorted(map(int, np.unique(game_ids[fitted.training_indices])))
        if set(target_validation) & set(target_training) or set(target_validation + target_training) != set(selected):
            raise AssertionError("Whole-match validation is not a disjoint partition")
        if validation_games is not None and (validation_games != target_validation or training_games != target_training):
            raise AssertionError("Scoring and conceding must use the same held-out matches")
        validation_games, training_games = target_validation, target_training
        save_model(directory / f"{target}.joblib", fitted.model)
        save_array(directory / f"{target}_validation_indices.npy", fitted.validation_indices)
        write_json(directory / f"{target}_fit.json", fitted.diagnostics)
        predictions.append(predict_rows(fitted.model, data.features, data.test, threads=threads))
        diagnostics[target] = fitted.diagnostics
        filenames.extend([f"{target}.joblib", f"{target}_validation_indices.npy", f"{target}_fit.json"])
    save_array(directory / "test_predictions.npy", np.column_stack(predictions))
    filenames.append("test_predictions.npy")
    record = seal(directory, fingerprint, {"source": "D", "method": "women_match", "budget": budget,
        "seed": seed, "validation_split": "whole_match", "model_random_state": 42,
        "games": specification["games"], "training_games": training_games, "validation_games": validation_games,
        "training_rows": len(indices), "diagnostics": diagnostics, "specification": specification,
        "fit_seconds": sum(item["seconds"] for item in diagnostics.values())}, filenames)
    log(f"Saved W-{budget}, seed {seed}: {len(training_games)} fitting / {len(validation_games)} validation matches")
    return record


def train_women_curve(root=ROOT, budgets=BUDGETS, seeds=COMMON_SEEDS, threads=6):
    with threadpool_limits(limits=threads):
        data = prepare_women_training(root)
        for budget in budgets:
            for seed in ((42,) if budget == 540 else seeds):
                train_women_pair(data, budget, seed, threads=threads)
