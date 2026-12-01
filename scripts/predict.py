import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from release_inference import predict_all, predict_pair as predict


def main():
    parser = argparse.ArgumentParser(description="Generate local predictions from supplied checkpoints")
    parser.add_argument("--source", choices=["A", "B", "C", "D"], default="C")
    parser.add_argument("--all-runs", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    predict_all(all_runs=arguments.all_runs, source=arguments.source, overwrite=arguments.overwrite)


if __name__ == "__main__":
    main()
