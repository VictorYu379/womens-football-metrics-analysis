import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from study_paths import ROOT, DATA, EXPERIMENTS, TARGETS, BUDGETS, SEEDS, read_json, write_json, digest
from vaep_study.config import parameters, SOURCE_ROWS, PENALTIES
from vaep_study.data import prepare_data, Dataset, source_indices
from vaep_study.hgb import fit_hgb, predict_rows, implementation_hash
from vaep_study.adapters import fit_calibration, apply_calibration
from vaep_study.validation import match_splitter

def train_run(data,stage,source,budget,seed,method):
    if stage=="women":
        raise ValueError("Use the whole-match women's training route")
    if stage not in ("base","continued","adapter"):
        raise ValueError("Unsupported training stage")
    destination=EXPERIMENTS/"retrained"/stage/source/f"{method}_b{budget:03d}_s{seed}"
    pool=np.array(sorted(data.manifest["pool_games"]))
    games=np.random.default_rng(seed).permutation(pool)[:budget]
    indices=np.flatnonzero(data.women_meta.game_id.isin(games).to_numpy())
    if stage=="base":
        indices=source_indices(len(data.men),{source:SOURCE_ROWS[source]})[source]
    elif np.intersect1d(indices,data.test).size or len(np.unique(data.women_meta.game_id.to_numpy()[indices]))!=budget:
        raise ValueError("Training budget overlaps the test set or is incomplete")
    predictions=[]
    women_predictions=[]
    diagnostics={}
    retrained_source=EXPERIMENTS/'retrained/base'/source/'beta_b540_s17'
    source_directory=retrained_source if (retrained_source/'complete.json').exists() else EXPERIMENTS/'models'/source
    validation_unit="match" if stage=="continued" or (stage=="adapter" and method=="context") else "action_row" if stage=="base" else "none"
    validation_fraction=.2 if stage=="adapter" and method=="context" else .1 if stage in ("base","continued") else None
    specification=dict(stage=stage,source=source,budget=budget,seed=seed,method=method,
        games=sorted(map(int,games)) if stage!="base" else [],
        validation_unit=validation_unit,validation_fraction=validation_fraction,
        refit_after_validation=stage=="adapter" and method=="context",
        input_sha256=data.manifest["input_sha256"],
        feature_order=data.manifest.get("features",[]),
        parameters={target:parameters(target) for target in TARGETS},
        training_sha256=digest(Path(__file__)),hgb_sha256=implementation_hash(),
        splitter_sha256=digest(Path(match_splitter.__code__.co_filename)),
        adapter_sha256=digest(Path(__file__).resolve().parents[1]/"src/vaep_study/adapters.py"),
        context_penalties=list(PENALTIES) if stage=="adapter" and method=="context" else [],
        source_sha256={target:digest(source_directory/f"{target}.joblib") for target in TARGETS} if stage!="base" else {})
    filenames=[f"{target}.joblib" for target in TARGETS]+["test_predictions.npy"]
    if stage in ("base","continued"):
        filenames.extend(f"{target}_validation_indices.npy" for target in TARGETS)
    if stage=="base":
        filenames.append("women_predictions.npy")
    marker=destination/"complete.json"
    if marker.exists():
        saved=read_json(marker)
        if saved.get("specification")!=specification or set(saved.get("files_sha256",{}))!=set(filenames):
            raise RuntimeError(f"Saved training protocol is missing or changed: {destination}; use a separate training directory")
        for filename,checksum in saved["files_sha256"].items():
            path=destination/filename
            if not path.is_file() or digest(path)!=checksum:
                raise RuntimeError(f"Saved training artifact is missing or changed: {path}")
        print(f"Verified completed run: {destination.relative_to(ROOT)}")
        return
    destination.mkdir(parents=True,exist_ok=True)
    for column,target in enumerate(TARGETS):
        labels=(data.men_meta if stage=="base" else data.women_meta)[target].to_numpy()
        matrix=data.men if stage=="base" else data.women
        if stage in ("base","continued"):
            source_model=joblib.load(source_directory/f"{target}.joblib") if stage=="continued" else None
            result=fit_hgb(matrix,labels,indices,source=source_model,
                parameters=parameters(target) if stage!="continued" else None,
                additional_iterations=parameters(target)["max_iter"] if stage=="continued" else None,
                threads=6,splitter=match_splitter(data.women_meta.game_id.to_numpy()) if stage=="continued" else None)
            joblib.dump(result.model,destination/f"{target}.joblib")
            np.save(destination/f"{target}_validation_indices.npy",result.validation_indices)
            predictions.append(predict_rows(result.model,data.women,data.test,threads=6))
            if stage=='base':
                women_predictions.append(predict_rows(result.model,data.women,np.arange(len(data.women)),threads=6))
            diagnostics[target]=result.diagnostics
            if stage=="continued":
                game_ids=data.women_meta.game_id.to_numpy()
                fitting_games=sorted(map(int,np.unique(game_ids[result.training_indices])))
                held_out_games=sorted(map(int,np.unique(game_ids[result.validation_indices])))
                if (set(fitting_games)&set(held_out_games) or set(fitting_games+held_out_games)!=set(games)
                        or len(held_out_games)!=int(np.ceil(budget*validation_fraction))):
                    raise AssertionError("Continued training requires disjoint whole-match validation")
                if column and diagnostics[TARGETS[0]]["validation_games"]!=held_out_games:
                    raise AssertionError("Both targets must use the same validation matches")
                diagnostics[target]={**diagnostics[target],"training_games":fitting_games,"validation_games":held_out_games}
        else:
            probability_path=EXPERIMENTS/'retrained/source_probabilities'/source/f'{target}.npy'
            probability_path.parent.mkdir(parents=True,exist_ok=True)
            source_model=joblib.load(source_directory/f"{target}.joblib")
            source_probability=predict_rows(source_model,data.women,np.arange(len(data.women)),threads=6)
            np.save(probability_path,source_probability)
            action_types=data.women_meta.type_name.to_numpy()
            penalty=0.
            candidates=[]
            validation_games=[]
            if method=="context":
                validation_count=max(1,int(np.ceil(budget*.2)))
                validation_games=np.random.default_rng(seed+1000).permutation(games)[:validation_count]
                validation_rows=indices[np.isin(data.women_meta.game_id.to_numpy()[indices],validation_games)]
                fitting_rows=np.setdiff1d(indices,validation_rows)
                for penalty_candidate in PENALTIES:
                    candidate=fit_calibration(source_probability[fitting_rows],labels[fitting_rows],method,action_types[fitting_rows],penalty_candidate)
                    predicted=apply_calibration(source_probability[validation_rows],candidate,action_types[validation_rows])
                    candidates.append(dict(penalty=penalty_candidate,validation_log_loss=float(log_loss(labels[validation_rows],predicted,labels=[0,1]))))
                penalty=min(candidates,key=lambda item:item["validation_log_loss"])["penalty"]
            fitted=fit_calibration(source_probability[indices],labels[indices],method,action_types[indices] if method=="context" else None,penalty)
            joblib.dump(fitted,destination/f"{target}.joblib")
            predictions.append(apply_calibration(source_probability[data.test],fitted,action_types[data.test] if method=="context" else None))
            diagnostics[target]=dict(parameters=fitted,penalty_candidates=candidates,
                validation_games=sorted(map(int,validation_games)))
    np.save(destination/"test_predictions.npy",np.column_stack(predictions))
    if women_predictions:
        np.save(destination/'women_predictions.npy',np.column_stack(women_predictions))
    write_json(marker,dict(stage=stage,source=source,budget=budget,seed=seed,method=method,
        games=specification["games"],diagnostics=diagnostics,specification=specification,
        files_sha256={filename:digest(destination/filename) for filename in filenames}))

def main():
    parser=argparse.ArgumentParser(description="Explicit opt-in training; never overwrite supplied checkpoints")
    parser.add_argument("stage",choices=["base","women","adapter","continued"])
    parser.add_argument("--allow-training",action="store_true")
    parser.add_argument("--source",choices=["A","B","C"],default="C")
    parser.add_argument("--budget",type=int,choices=BUDGETS,default=540)
    parser.add_argument("--seed",type=int,choices=[17,29,43,71,42],default=17)
    parser.add_argument("--method",choices=["intercept","logistic","beta","context"],default="beta")
    arguments=parser.parse_args()
    if not arguments.allow_training:
        parser.error("Training is disabled. Inspect the protocol, then pass --allow-training explicitly.")
    if arguments.stage=="women" and arguments.budget==540:
        arguments.seed=42
    if arguments.stage=="women":
        from women_training import train_women_curve
        seeds=(arguments.seed,) if arguments.budget<540 else (17,)
        train_women_curve(budgets=(arguments.budget,),seeds=seeds)
        return
    from release_inputs import ensure_inputs
    ensure_inputs(include_men=True)
    manifest=prepare_data()
    data=Dataset(manifest)
    with threadpool_limits(limits=6):
        train_run(data,arguments.stage,arguments.source,arguments.budget,arguments.seed,arguments.method)

if __name__=="__main__":
    main()
