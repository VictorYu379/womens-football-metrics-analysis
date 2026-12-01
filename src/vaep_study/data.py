from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import HOME, ROOT, SOURCE_ROWS, TARGETS, design
from .storage import digest, log, read_json, save_array, write_json

NON_FEATURES = {
    "dataset", "player_id_key", "game_id", "original_event_id", "action_id", "period_id",
    "time_seconds", "team_id", "player_id", "x", "y", "dx", "dy", "type_id", "bodypart_id",
    "league", "type_name", "bodypart_name", *TARGETS,
}
META = ("game_id", "action_id", "player_id", "team_id", "type_name", "x", "y", *TARGETS)
INPUTS = {
    "women": ROOT / "data/prepared/women_atomic_vaep_rows_ltr_n5_h10_v2.parquet",
    "men": ROOT / "data/prepared/men2015_atomic_vaep_rows_ltr_n5_h10_v2.parquet",
}


@dataclass
class Sample:
    budget: int
    seed: int
    games: np.ndarray
    indices: np.ndarray


def source_indices(total, sizes=SOURCE_ROWS):
    permutation = np.random.RandomState(42).permutation(total)
    return {name: np.sort(permutation[:size]) for name, size in sizes.items()}


def prepare_data():
    directory = HOME / "data"
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "manifest.json"
    if marker.exists():
        manifest = read_json(marker)
        for name, checksum in manifest["files_sha256"].items():
            if digest(directory / name) != checksum:
                raise RuntimeError(f"Input cache changed: {name}")
        return manifest
    features = [name for name in pq.ParquetFile(INPUTS["women"]).schema_arrow.names if name not in NON_FEATURES]
    if len(features) != 256:
        raise ValueError("Expected the notebook's 256 Atomic VAEP features")
    for name, path in INPUTS.items():
        parquet = pq.ParquetFile(path)
        if features != [column for column in parquet.schema_arrow.names if column not in NON_FEATURES]:
            raise ValueError("Men and women must have exactly the same feature order")
        log(f"Preparing {name}: {parquet.metadata.num_rows:,} rows")
        matrix = np.lib.format.open_memmap(directory / f"{name}_features.npy", mode="w+", dtype="float32",
                                          shape=(parquet.metadata.num_rows, len(features)))
        offset = 0
        for batch in parquet.iter_batches(batch_size=8192, columns=features):
            values = batch.to_pandas().to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("Features must be finite")
            matrix[offset:offset + len(values)] = values
            offset += len(values)
        matrix.flush()
        matrix._mmap.close()
        metadata = pq.read_table(path, columns=list(META)).to_pandas()
        if metadata.duplicated(["game_id", "action_id"]).any():
            raise ValueError("Duplicate action identifiers")
        metadata.to_parquet(directory / f"{name}_metadata.parquet", index=False)
    women = pd.read_parquet(directory / "women_metadata.parquet", columns=["game_id"])
    test_games = read_json(ROOT / "data/minutes/women_test_minutes_metadata.json")["test_game_ids"]
    testing = women.game_id.isin(test_games).to_numpy()
    pool = sorted(women.loc[~testing, "game_id"].unique().tolist())
    if len(pool) != 540 or len(test_games) != 231 or int((~testing).sum()) != SOURCE_ROWS["A"]:
        raise ValueError("Unexpected development/test split")
    save_array(directory / "test_indices.npy", np.flatnonzero(testing))
    save_array(directory / "pool_indices.npy", np.flatnonzero(~testing))
    men = pq.ParquetFile(INPUTS["men"])
    if men.metadata.num_rows != SOURCE_ROWS["C"]:
        raise ValueError("Unexpected male action count")
    for name, indices in source_indices(men.metadata.num_rows).items():
        save_array(directory / f"{name}_indices.npy", indices)
    manifest = {
        "features": features, "pool_games": pool, "test_games": sorted(test_games),
        "input_sha256": {name: digest(path) for name, path in INPUTS.items()},
        "files_sha256": {path.name: digest(path) for path in directory.iterdir()
                         if path.suffix in {".npy", ".parquet"}},
    }
    write_json(marker, manifest)
    return manifest


def protocol_description(manifest):
    package = HOME / "vaep_study"
    training_files = ("config.py", "data.py", "hgb.py", "adapters.py", "models.py", "storage.py")
    notebook = read_json(HOME / "01_train.ipynb")
    training_code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    dependencies = ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib")
    protocol = {"design": design(), "data_sha256": digest(HOME / "data/manifest.json"),
                "input_sha256": manifest["input_sha256"], "python": platform.python_version(),
                "packages": {name: importlib.metadata.version(name) for name in dependencies},
                "code_sha256": {name: digest(package / name) for name in training_files},
                "notebook_code_sha256": hashlib.sha256(json.dumps(training_code).encode()).hexdigest()}
    return protocol


def freeze_protocol(manifest):
    protocol = protocol_description(manifest)
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = HOME / "protocol.json"
    if path.exists():
        saved = read_json(path)
        if saved["fingerprint"] != fingerprint:
            approved = saved.get("reporting_updates", []) + saved.get("compatible_extensions", [])
            if fingerprint in {update["fingerprint"] for update in approved}:
                return saved["fingerprint"]
            saved_models = any(item.is_file() for name in ("models", "runs") for item in (HOME / name).rglob("*"))
            saved_results = any(item.is_file() and item.name not in {"run.lock", "status.json"}
                                for item in (HOME / "results").glob("*"))
            if saved_models or saved_results:
                raise RuntimeError("Existing results use a different protocol. To start over, first remove models/, runs/, results/ and protocol.json from paper_experiments; keep data/.")
    write_json(path, {**protocol, "fingerprint": fingerprint})
    return fingerprint


class Dataset:
    def __init__(self, manifest):
        self.manifest = manifest
        directory = HOME / "data"
        self.women = np.load(directory / "women_features.npy", mmap_mode="r")
        self.men = np.load(directory / "men_features.npy", mmap_mode="r")
        self.women_meta = pd.read_parquet(directory / "women_metadata.parquet", columns=["game_id", "type_name", *TARGETS])
        self.men_meta = pd.read_parquet(directory / "men_metadata.parquet", columns=list(TARGETS))
        self.test = np.load(directory / "test_indices.npy")
        self.pool = np.load(directory / "pool_indices.npy")
