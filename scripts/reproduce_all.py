from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from reproduce import main
from supplement_assets import main as supplement_assets

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--equivalent-budget",action="store_true")
    parser.add_argument("--download",action="store_true",help="Download official inputs after reviewing the upstream terms")
    arguments=parser.parse_args()
    from release_inputs import ensure_inputs
    from release_inference import predict_all
    ensure_inputs(download=arguments.download)
    predict_all()
    main("all")
    if arguments.equivalent_budget:
        from equivalent_budget import main as equivalent_budget
        equivalent_budget()
    if (Path(__file__).resolve().parents[1]/'temp/equivalent_budget/equivalent_budget_diagnostics.csv').exists():
        supplement_assets()
