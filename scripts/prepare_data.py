import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from study_paths import DATA, read_json, write_json

def main():
    parser=argparse.ArgumentParser(description="Inspect prepared inputs or explicitly rebuild features")
    parser.add_argument("--rebuild-features",action="store_true")
    parser.add_argument("--training-cache",action="store_true")
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--include-men",action="store_true")
    arguments=parser.parse_args()
    from release_inputs import ensure_inputs
    ensure_inputs(download=arguments.download,include_men=arguments.include_men or arguments.training_cache)
    manifest=read_json(DATA/"design/manifest.json")
    if arguments.rebuild_features:
        from atomic_vaep_data import ensure_atomic_vaep_rows_cache
        for dataset in (("men2015","women") if arguments.include_men else ("women",)):
            print(ensure_atomic_vaep_rows_cache(DATA/"prepared",DATA/"raw/open-data/data",dataset))
    if arguments.training_cache:
        from vaep_study.data import prepare_data
        prepare_data()
    report={"features":len(manifest["features"]),"development_matches":len(manifest["pool_games"]),"test_matches":len(manifest["test_games"])}
    assert not set(manifest["pool_games"]) & set(manifest["test_games"])
    for dataset in (("men2015","women") if arguments.include_men else ("women",)):
        path=DATA/f"prepared/{dataset}_atomic_vaep_rows_ltr_n5_h10_v2.parquet"
        import pyarrow.parquet as parquet
        report[dataset+"_actions"]=parquet.ParquetFile(path).metadata.num_rows
    write_json(DATA/"prepared/inspection.json",report)
    print(report)

if __name__=="__main__":
    main()
