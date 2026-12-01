import argparse
import ast
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from study_paths import ROOT, DATA, EVIDENCE, EXPERIMENTS, read_json, write_json, digest
from reproduce import load_test

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--full-hashes",action="store_true")
    arguments=parser.parse_args()
    actions,games,groups,counts=load_test()
    assert np.load(DATA/"test/test_features.npy",mmap_mode="r").shape==(669582,256)
    manifest=read_json(EXPERIMENTS/"model_manifest.json")["files"]
    verified=0
    for record in manifest:
        relative=record["path"]
        path=ROOT/relative
        assert path.is_file(),relative
        assert not path.is_symlink(),relative
        if arguments.full_hashes:
            assert digest(path)==record["sha256"],relative
            verified+=1
    for path in [*ROOT.joinpath("src").rglob("*.py"),*ROOT.joinpath("scripts").glob("*.py")]:
        ast.parse(path.read_text(encoding="utf-8"))
    women=read_json(EXPERIMENTS/"women_training_manifest.json")
    design=read_json(DATA/"design/manifest.json")
    expected={(budget,seed) for budget in (*range(50,501,50),540) for seed in ((42,) if budget==540 else (17,29,43))}
    assert {(run["budget"],run["seed"]) for run in women["runs"]}==expected
    assert len(women["runs"])==31 and women["validation_split"]=="whole_match"
    for field,relative in (("training_sha256","src/women_training.py"),
                           ("hgb_sha256","src/vaep_study/hgb.py"),
                           ("splitter_sha256","src/vaep_study/validation.py")):
        assert women[field]==digest(ROOT/relative),f"Published W training implementation changed: {relative}"
    supplied={record["path"]:record["sha256"] for record in manifest}
    for run in women["runs"]:
        fitting,validation=set(run["training_games"]),set(run["validation_games"])
        selected=set(np.random.default_rng(run["seed"]).permutation(sorted(design["pool_games"]))[:run["budget"]])
        assert fitting|validation==selected and not fitting&validation
        assert not selected&set(design["test_games"])
        assert len(validation)==int(np.ceil(run["budget"]*.1))
        for target in ("scores","concedes"):
            assert supplied[f'{run["directory"]}/{target}.joblib']==run["checkpoint_sha256"][target]
    checks={"test_matches":len(games),"test_actions":len(actions),"immutable_hashes_checked":verified,
            "women_checkpoint_pairs":len(women["runs"]),"women_validation":"whole_match",
            "women_training_code_verified":True,"training_run_by_verification":False}
    if (EVIDENCE/"gain_decomposition.csv").exists():
        gains=pd.read_csv(EVIDENCE/"gain_decomposition.csv")
        np.testing.assert_allclose(gains.query('budget == 50').beta_vs_source_pct,[.1234069,.2371009],atol=1e-6)
        assert gains.query('budget < 540').paired_runs.eq(3).all()
        assert gains.query('budget == 540').paired_runs.eq(1).all()
        archived=pd.read_csv(DATA/"archive/metrics.csv")
        current=pd.read_csv(EVIDENCE/"metrics_used.csv")
        matched=current.merge(archived,on=["source","method","budget","seed","target"],suffixes=("","_original"))
        np.testing.assert_allclose(matched.log_loss,matched.log_loss_original,atol=1e-12)
        checks["recomputed_metrics"]=len(current)
    if (EVIDENCE/"model_rank_agreement.csv").exists():
        ranking=pd.read_csv(EVIDENCE/"model_rank_agreement.csv")
        players=pd.read_csv(EVIDENCE/"player_values.csv")
        for record in ranking.itertuples():
            suffix="per90" if record.component=="total" else f"{record.component}_per90"
            correlation=spearmanr(players[f"{record.first}_{suffix}"],players[f"{record.second}_{suffix}"]).statistic
            np.testing.assert_allclose(record.rho,correlation,rtol=0,atol=1e-12)
            assert record.players==len(players)
        replacement=pd.read_csv(EVIDENCE/"action_replacement.csv")
        assert len(replacement)==22 and replacement.type.nunique()==22
        assert replacement.rho_change.is_monotonic_decreasing
        np.testing.assert_allclose(replacement.rho_change,replacement.replacement_rho-replacement.baseline_rho,atol=1e-12)
        checks["replaced_action_types"]=22
        checks["eligible_players"]=len(players)
    if (EVIDENCE/"borderline_stability.csv").exists():
        stability=pd.read_csv(EVIDENCE/"borderline_stability.csv")
        assert stability.seed.tolist()==[20261129,20261130,20261201,20261202,20261203]
        assert stability.draws.eq(10000).all()
        checks["preregistered_stability_seeds"]=5
    write_json(EVIDENCE/"verification.json",checks)
    if arguments.full_hashes:
        write_json(EVIDENCE/'input_hash_verification.json',checks)
    print(checks)

if __name__=="__main__":
    main()
