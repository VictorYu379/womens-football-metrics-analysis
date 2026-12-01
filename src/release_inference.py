import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import logit
from threadpoolctl import threadpool_limits

from study_paths import ROOT, TARGETS, digest, read_json, write_json
from vaep_study.adapters import apply_calibration
from vaep_study.hgb import tree_prefix_hash


def checkpoint_directories(root=ROOT, all_runs=True, source="C"):
    root = Path(root)
    if not all_runs:
        return [(root / "experiments/models" / source, source)]
    manifest = read_json(root / "experiments/model_manifest.json")
    directories = sorted({str(Path(record["path"]).parent) for record in manifest["files"]})
    return [(root / relative, Path(relative).parts[2]) for relative in directories]


def predict_pair(directory, source, features, action_types, root=ROOT, base_probability=None, reuse_prefix=True):
    directory = Path(directory)
    output = np.empty((len(features), 2))
    for column, target in enumerate(TARGETS):
        model = joblib.load(directory / f"{target}.joblib")
        if isinstance(model, dict):
            if base_probability is None:
                base_probability = np.load(Path(root) / f"experiments/models/{source}/test_predictions.npy", mmap_mode="r")
            output[:, column] = apply_calibration(base_probability[:, column], model, action_types)
        elif reuse_prefix and directory.parent.name == "continued_match":
            source_model = joblib.load(Path(root) / f"experiments/models/{source}/{target}.joblib")
            source_iterations = len(source_model._predictors)
            if tree_prefix_hash(model, source_iterations) != tree_prefix_hash(source_model):
                raise ValueError(f"Continuation does not preserve the supplied source trees: {directory}")
            if base_probability is None:
                base_probability = np.load(Path(root) / f"experiments/models/{source}/test_predictions.npy", mmap_mode="r")
            probability = base_probability[:, column]
            if np.any((probability <= 0) | (probability >= 1)):
                raise ValueError("Finite source logits are required for continuation inference")
            model._predictors = model._predictors[source_iterations:]
            model._baseline_prediction = np.zeros_like(model._baseline_prediction)
            for start in range(0, len(features), 8192):
                stop = min(start + 8192, len(features))
                raw = logit(probability[start:stop]) + model._raw_predict(features[start:stop])[:, 0]
                output[start:stop, column] = model._loss.link.inverse(raw)
        else:
            for start in range(0, len(features), 8192):
                stop = min(start + 8192, len(features))
                output[start:stop, column] = model.predict_proba(features[start:stop])[:, 1]
    if not np.isfinite(output).all() or ((output < 0) | (output > 1)).any():
        raise ValueError(f"Invalid probabilities from {directory}")
    return output


def predict_all(root=ROOT, all_runs=True, source="C", overwrite=False, threads=6):
    root = Path(root)
    manifest = read_json(root / "experiments/model_manifest.json")
    if sklearn.__version__ != manifest["scikit_learn_version"]:
        raise RuntimeError(f"Checkpoints require scikit-learn {manifest['scikit_learn_version']}; found {sklearn.__version__}")
    expected = {record["path"]: record["sha256"] for record in manifest["files"]}
    feature_path = root / "data/test/test_features.npy"
    features = np.load(feature_path, mmap_mode="r")
    action_types = pd.read_parquet(root / "data/test/test_actions.parquet", columns=["type_name"]).type_name.to_numpy()
    if features.shape != (len(action_types), 256):
        raise ValueError("Expected aligned test actions and 256 features")
    input_signature = {"features": digest(feature_path), "inference_code": digest(Path(__file__)),
        "action_types": hashlib.sha256("\n".join(action_types).encode()).hexdigest()}
    hashes = {}

    def checked_hash(path):
        relative = path.relative_to(root).as_posix()
        if relative not in hashes:
            if not path.is_file() or digest(path) != expected.get(relative):
                raise ValueError(f"Missing or changed checkpoint: {relative}. Install Git LFS and run git lfs pull.")
            hashes[relative] = expected[relative]
        return hashes[relative]

    records = []
    directories = checkpoint_directories(root, all_runs=all_runs, source=source)
    with threadpool_limits(limits=threads):
        for index, (directory, model_source) in enumerate(directories, 1):
            paths = [directory / f"{target}.joblib" for target in TARGETS]
            base_paths = [root / f"experiments/models/{model_source}/{target}.joblib" for target in TARGETS]
            signature = {**input_signature, "models": [checked_hash(path) for path in paths],
                "source_models": [checked_hash(path) for path in base_paths]}
            output = directory / "test_predictions.npy"
            marker = directory / "test_predictions.cache.json"
            reused = False
            if not overwrite and output.is_file() and marker.is_file() and read_json(marker) == signature:
                reused = np.load(output, mmap_mode="r").shape == (len(features), 2)
            if not reused:
                probability = predict_pair(directory, model_source, features, action_types, root=root)
                temporary = output.with_name(output.name + ".partial")
                with temporary.open("wb") as stream:
                    np.save(stream, probability)
                temporary.replace(output)
                write_json(marker, signature)
            relative = directory.relative_to(root).as_posix()
            records.append({"directory": relative, "reused": reused})
            if index % 20 == 0 or index == len(directories):
                print(f"Predictions ready: {index}/{len(directories)} model pairs", flush=True)
    write_json(root / "temp/inference_generation.json", records)
    return records
