from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPERIMENTS = ROOT / "experiments"
EVIDENCE = ROOT / "evidence"
PAPER = ROOT / "paper"
SCRATCH = ROOT / "temp"
TARGETS = ("scores", "concedes")
BUDGETS = (*range(50, 501, 50), 540)
SEEDS = (17, 29, 43, 71)
COMMON_SEEDS = (17, 29, 43)
MAIN_SEED = 20261127
MAIN_DRAWS = 2000

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")

def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def save_frame(frame, name):
    EVIDENCE.mkdir(exist_ok=True)
    frame.to_csv(EVIDENCE / f"{name}.csv", index=False)
