from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_array(path, array):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array)
    temporary.replace(path)


def save_model(path, model):
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(path)


def complete(directory, fingerprint, verify=False):
    marker = directory / "fit.json"
    if not marker.exists():
        return None
    record = read_json(marker)
    if record.get("fingerprint") != fingerprint:
        raise RuntimeError(f"Configuration changed: {directory}; use a separate experiment directory")
    for name, expected in record["files_sha256"].items():
        path = directory / name
        if not path.exists() or (verify and digest(path) != expected):
            raise RuntimeError(f"Saved artifact is missing or changed: {path}")
    return record


def seal(directory, fingerprint, record, filenames):
    record = {**record, "fingerprint": fingerprint, "status": "complete",
              "files_sha256": {name: digest(directory / name) for name in filenames}}
    write_json(directory / "fit.json", record)
    return record


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


@contextmanager
def experiment_lock(home):
    import msvcrt

    directory = home / "results"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("This experiment is already running; do not start a second trainer") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
