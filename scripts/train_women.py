import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from study_paths import BUDGETS, COMMON_SEEDS
from women_training import train_women_curve


def main():
    parser = argparse.ArgumentParser(description="Train and retain the whole-match-validation W curve")
    parser.add_argument("--allow-training", action="store_true")
    parser.add_argument("--budgets", type=int, nargs="+", choices=BUDGETS, default=BUDGETS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=COMMON_SEEDS, default=COMMON_SEEDS)
    parser.add_argument("--threads", type=int, default=6)
    arguments = parser.parse_args()
    if not arguments.allow_training:
        parser.error("Pass --allow-training explicitly to fit the W models")
    if arguments.threads < 1:
        parser.error("--threads must be positive")
    train_women_curve(budgets=arguments.budgets, seeds=arguments.seeds, threads=arguments.threads)


if __name__ == "__main__":
    main()
