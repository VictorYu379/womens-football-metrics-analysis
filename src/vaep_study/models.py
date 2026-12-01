from dataclasses import dataclass
import gc

import joblib
import numpy as np
import psutil

from .adapters import apply_calibration
from .config import HOME, TARGETS
from .storage import digest, read_json, save_array, save_model, seal, write_json


@dataclass
class CalibratedModel:
    source_model: object
    calibration: dict

    def predict_proba(self, features, action_types=None):
        source_probability = self.source_model.predict_proba(features)[:, 1]
        probability = apply_calibration(source_probability, self.calibration, action_types)
        return np.column_stack([1 - probability, probability])


def load_model(directory, target):
    saved = joblib.load(directory / f"{target}.joblib")
    if not isinstance(saved, dict):
        return saved
    source = read_json(directory / "fit.json")["source"]
    return CalibratedModel(joblib.load(HOME / "models" / source / f"{target}.joblib"), saved)


def require_memory(rows, features):
    gc.collect()
    required = rows * features + min(rows, 200_000) * features * 8 + 2_500_000_000
    memory = psutil.virtual_memory()
    if memory.available < required:
        gibibyte = 1024 ** 3
        raise RuntimeError(
            f"Training memory precheck failed for {rows:,} rows x {features} features: "
            f"requires approximately {required / gibibyte:.2f} GiB available RAM, "
            f"but {memory.available / gibibyte:.2f} GiB is available "
            f"({memory.total / gibibyte:.2f} GiB installed). "
            f"Free at least {(required - memory.available) / gibibyte:.2f} GiB more, "
            "preferably with extra headroom, then retry this cell. "
            "Close unused apps or shut down unused Jupyter kernels. "
            "If you restart this kernel, rerun sections 1-4 before retrying. "
            "This is a conservative safety check, not an allocation failure inside model.fit."
        )


def resume_target(directory, target, fingerprint):
    marker = directory / f"{target}_fit.json"
    if not marker.exists():
        return None
    saved = read_json(marker)
    if saved["fingerprint"] != fingerprint:
        raise RuntimeError(f"Target checkpoint uses a different protocol: {marker}")
    for name, checksum in saved["files_sha256"].items():
        if digest(directory / name) != checksum:
            raise RuntimeError(f"Target checkpoint changed: {directory / name}")
    return saved


def save_hgb_target(directory, target, fingerprint, fitted, predictions, prediction_seconds, source_sha256=None):
    directory.mkdir(parents=True, exist_ok=True)
    save_model(directory / f"{target}.joblib", fitted.model)
    save_array(directory / f"{target}_validation_indices.npy", fitted.validation_indices)
    filenames = [f"{target}.joblib", f"{target}_validation_indices.npy"]
    for name, probability in predictions.items():
        filename = f"{target}_{name}_predictions.npy"
        save_array(directory / filename, probability)
        filenames.append(filename)
    write_json(directory / f"{target}_fit.json", {
        "fingerprint": fingerprint,
        "diagnostics": {**fitted.diagnostics, "prediction_seconds": prediction_seconds},
        "source_sha256": source_sha256,
        "files_sha256": {name: digest(directory / name) for name in filenames},
    })


def seal_hgb_pair(directory, fingerprint, record, training_rows, prediction_sets):
    targets = {target: resume_target(directory, target, fingerprint) for target in TARGETS}
    if any(saved is None for saved in targets.values()):
        raise RuntimeError("Both target models must be saved before finalizing results")
    filenames = []
    for target, saved in targets.items():
        filenames.extend(saved["files_sha256"])
        filenames.append(f"{target}_fit.json")
    for name in prediction_sets:
        predicted = np.column_stack([
            np.load(directory / f"{target}_{name}_predictions.npy") for target in TARGETS
        ])
        filename = f"{name}_predictions.npy"
        save_array(directory / filename, predicted)
        filenames.append(filename)
    diagnostics = {target: saved["diagnostics"] for target, saved in targets.items()}
    seal(directory, fingerprint, {
        **record, "training_rows": training_rows, "diagnostics": diagnostics,
        "fit_seconds": sum(details["seconds"] for details in diagnostics.values()),
        "origin": "trained_here",
    }, filenames)
