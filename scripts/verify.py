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

def verify_v6_comparisons(evidence=EVIDENCE):
    required=("centreback_shortlist_all.csv","centreback_shortlist_display.csv","player_pair_comparison.csv",
              "event_comparison.csv","event_locations.csv")
    for filename in required:
        if not (evidence/filename).is_file():
            raise FileNotFoundError(f"Run notebook 06 to regenerate the v6 comparisons: missing {filename}")
    players=pd.read_csv(evidence/required[0])
    displayed=pd.read_csv(evidence/required[1])
    assert len(players)==211 and players.player_id.is_unique
    assert len(displayed)==18 and displayed.player_id.is_unique
    for model in ("D","C_adapter"):
        np.testing.assert_allclose(players[f"{model}_rank"],players[f"{model}_per90"].rank(ascending=False,method="min"))
        np.testing.assert_allclose(players[f"{model}_per90"],90*players[f"{model}_total"]/players.test_minutes,atol=1e-12)
        assert players[f"{model}_top15_share"].between(0,1).all()
        assert players[f"{model}_valid_draws"].between(1,2000).all()
    main=players.sort_values(["C_adapter_rank","player_id"]).head(15)
    women=players.sort_values(["D_rank","player_id"]).head(15)
    additional=women.loc[~women.player_id.isin(main.player_id)]
    assert len(set(main.player_id)&set(women.player_id))==12
    assert main.head(5).player_id.tolist()==women.head(5).player_id.tolist()
    assert displayed.player_id.tolist()==main.player_id.tolist()+additional.player_id.tolist()
    np.testing.assert_array_equal(displayed.beta_only,displayed.player_id.isin(set(main.player_id)-set(women.player_id)))
    columns=["test_games_played","test_minutes","C_adapter_rank","D_rank","C_adapter_top15_share","D_top15_share"]
    np.testing.assert_allclose(displayed[columns],players.set_index("player_id").loc[displayed.player_id,columns])
    pair=pd.read_csv(evidence/required[2])
    assert pair.component.tolist()==["Attacking","Defensive","Total"]
    named=players.set_index("player_name")
    reference=named.loc["Justine Vanhaevermaet"]
    candidate=named.loc["Melissa Friedrich"]
    for player,rank,minutes in [(reference,3,319),(candidate,5,222)]:
        assert player.primary_position=="Right Center Back" and player.test_games_played==4
        assert round(player.test_minutes)==minutes and player.D_rank==player.C_adapter_rank==rank
    for model,label in [("D","W-1.59M"),("C_adapter","M-4.58M + Beta")]:
        expected=[candidate[model+suffix]-reference[model+suffix] for suffix in ("_offensive_per90","_defensive_per90","_per90")]
        np.testing.assert_allclose(pair[label],expected,rtol=0,atol=1e-12)
    np.testing.assert_allclose(pair[["W-1.59M","M-4.58M + Beta"]],[[-.001,.010],[-.036,-.034],[-.037,-.024]],atol=.0005)
    events=pd.read_csv(evidence/required[3])
    assert events.action.tolist()==["Di Marino: foul","Linari: penalty shot","Linari: goal outcome","Linari: both actions"]
    values=events[["W-1.59M","M-4.58M + Beta","difference"]].to_numpy()
    np.testing.assert_allclose(values[:,2],values[:,1]-values[:,0],rtol=0,atol=1e-12)
    np.testing.assert_allclose(values[3],values[1:3].sum(axis=0),rtol=0,atol=1e-12)
    np.testing.assert_allclose(values,[[-.545,-.801,-.257],[.157,.173,.016],[.253,.104,-.149],[.410,.277,-.133]],atol=.0005)
    locations=pd.read_csv(evidence/required[4])
    assert locations.action.tolist()==events.action.tolist()[:3]
    np.testing.assert_array_equal(locations[["game_id","action_id","period","time_seconds"]],
                                  [[3912481,2243,2,2402],[3912518,1659,2,470],[3912518,1660,2,470]])
    assert locations.event_id.tolist()==["126b9732-faef-4014-9a4f-34389575b42a",
                                        "513b858f-ef35-4f27-b96e-eb0725dbfae5","513b858f-ef35-4f27-b96e-eb0725dbfae5"]
    return {"v6_shortlist_players":18,"v6_shortlist_overlap":12,"v6_player_pair_components":3,"v6_event_rows":4}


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
        checks.update(verify_v6_comparisons())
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
