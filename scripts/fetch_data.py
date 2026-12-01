import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from release_inputs import download_inputs


def main():
    parser = argparse.ArgumentParser(description="Download the pinned official StatsBomb snapshot, without any prepared inputs")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--include-men", action="store_true")
    arguments = parser.parse_args()
    if not arguments.download:
        parser.error("Read the upstream data terms, then pass --download")
    download_inputs(include_men=arguments.include_men)


if __name__ == "__main__":
    main()
