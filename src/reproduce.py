import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from study_paths import (
    ROOT, DATA, EXPERIMENTS, EVIDENCE, PAPER, SCRATCH, TARGETS, BUDGETS,
    SEEDS, COMMON_SEEDS, MAIN_SEED, MAIN_DRAWS, read_json, write_json, save_frame,
)

METHODS = ("intercept", "logistic", "beta", "context", "continued_match")

def load_test():
    actions = pd.read_parquet(DATA / "test/test_actions.parquet")
    games, groups = np.unique(actions.game_id, return_inverse=True)
    counts = np.bincount(groups)
    manifest = read_json(DATA / "design/manifest.json")
    assert len(actions) == 669582 and len(games) == 231
    assert set(games) == set(manifest["test_games"])
    assert not set(games) & set(manifest["pool_games"])
    assert len(manifest["features"]) == 256
    return actions, games, groups, counts

def match_losses(probability, truth, groups):
    probability = np.clip(np.asarray(probability, dtype=float), np.finfo(float).eps, 1-np.finfo(float).eps)
    if probability.shape != truth.shape or not np.isfinite(probability).all():
        raise ValueError("Predictions do not align with the test labels")
    losses = -(truth*np.log(probability) + (1-truth)*np.log1p(-probability))
    return np.stack([np.bincount(groups, weights=losses[:, column]) for column in range(2)], axis=1)

def make_weights(games, draws=MAIN_DRAWS, seed=MAIN_SEED):
    return np.random.default_rng(seed).multinomial(len(games), np.full(len(games), 1/len(games)), size=draws)

def predictive_evidence():
    actions, games, groups, counts = load_test()
    truth = actions[list(TARGETS)].to_numpy(float)
    cache = {"games": games, "action_counts": counts}
    metrics = []
    for source in ("A", "B", "C", "D"):
        probability = np.load(EXPERIMENTS / f"models/{source}/test_predictions.npy")
        losses = match_losses(probability, truth, groups)
        cache[f"endpoint_{source}"] = losses
        for column, target in enumerate(TARGETS):
            metrics.append(dict(source=source, method="direct", budget=0 if source != "D" else 540,
                                seed=42, target=target, log_loss=losses[:,column].sum()/counts.sum()))
    for source in ("A", "B", "C"):
        print(f"Recomputing saved predictions: {source}", flush=True)
        for budget in BUDGETS:
            for method in METHODS:
                run_losses = []
                for seed in SEEDS:
                    path = EXPERIMENTS / f"runs/{source}/{method}/b{budget:03d}_s{seed}/test_predictions.npy"
                    losses = match_losses(np.load(path), truth, groups)
                    run_losses.append(losses)
                    cache[f"{source}_b{budget}_{method}_s{seed}"] = losses
                    for column, target in enumerate(TARGETS):
                        metrics.append(dict(source=source, method=method, budget=budget, seed=seed,
                                            target=target, log_loss=losses[:,column].sum()/counts.sum()))
                cache[f"{source}_b{budget}_{method}"] = np.mean(run_losses, axis=0)
                if method in ("beta", "continued_match"):
                    cache[f"{source}_b{budget}_{method}_common"] = np.mean(run_losses[:3] if budget < 540 else run_losses[:1], axis=0)
    cache["endpoint_Intercept"] = cache["C_b540_intercept"]
    np.savez_compressed(EVIDENCE / "predictive_match_losses.npz", **cache)
    metrics = pd.DataFrame(metrics)
    save_frame(metrics, "metrics_used")
    curves = metrics.query('method != "direct"').groupby(["source", "method", "budget", "target"], as_index=False).agg(
        mean_loss=("log_loss", "mean"), sd_loss=("log_loss", "std"), runs=("seed", "size"))
    save_frame(curves, "learning_curves")
    common = metrics.query('method != "direct" and seed in @COMMON_SEEDS').copy()
    common = common.loc[common.budget.lt(540) | common.seed.eq(17)]
    common = common.groupby(["source", "method", "budget", "target"], as_index=False).agg(
        mean_loss=("log_loss", "mean"), sd_loss=("log_loss", "std"), runs=("seed", "size"))
    save_frame(common, "learning_curves_common")
    women_cache = {"games": games, "action_counts": counts, "b540_s42": cache["endpoint_D"]}
    women_records = []
    for budget in BUDGETS:
        for seed in ((42,) if budget == 540 else COMMON_SEEDS):
            if budget < 540:
                path = EXPERIMENTS / f"runs/D/women_match/b{budget:03d}_s{seed}/test_predictions.npy"
                women_cache[f"b{budget}_s{seed}"] = match_losses(np.load(path), truth, groups)
            for column, target in enumerate(TARGETS):
                women_records.append(dict(budget=budget, seed=seed, target=target,
                                          log_loss=women_cache[f"b{budget}_s{seed}"][:,column].sum()/counts.sum()))
    np.savez_compressed(EVIDENCE / "women_match_losses.npz", **women_cache)
    women = pd.DataFrame(women_records)
    archived = pd.read_csv(DATA / "archive/women_learning_runs.csv")
    check = women.merge(archived, on=["budget", "seed", "target"], suffixes=("", "_archived"))
    np.testing.assert_allclose(check.log_loss, check.log_loss_archived, atol=1e-12)
    save_frame(women, "women_learning_runs")
    save_frame(women.groupby(["budget", "target"], as_index=False).agg(mean_loss=("log_loss", "mean"), sd_loss=("log_loss", "std"), runs=("seed", "size")), "women_learning_curve")
    weights = make_weights(games)
    np.savez_compressed(EVIDENCE / "test_match_resamples.npz", games=games, weights=weights, seed=MAIN_SEED)
    records = []
    def interval(delta, group, reference, budget, source="C", training_runs=4):
        draws = weights @ delta / (weights @ counts)[:,None]
        for column, target in enumerate(TARGETS):
            lower, upper = np.quantile(draws[:,column], [.025,.975])
            records.append(dict(group=group, reference=reference, budget=budget, source=source, target=target,
                                training_runs=training_runs, difference=delta[:,column].sum()/counts.sum(), lower=lower, upper=upper))
    for source in ("A", "B", "C"):
        for budget in BUDGETS:
            interval(cache[f"{source}_b{budget}_continued_match"]-cache[f"{source}_b{budget}_beta"], "continued_minus_beta", "continued training", budget, source)
    for reference in ("C", "D", "Intercept"):
        interval(cache[f"endpoint_{reference}"]-cache["C_b540_beta"], "full_budget_minus_beta", reference, 540)
    interval(cache["C_b540_continued_match"]-cache["C_b540_beta"], "full_budget_minus_beta", "continued training", 540)
    interval(cache["endpoint_D"]-cache["endpoint_C"], "women_minus_source", "D", 540, training_runs=1)
    decomposition = []
    for budget in BUDGETS:
        seeds = (42,) if budget == 540 else COMMON_SEEDS
        female = np.mean([women_cache[f"b{budget}_s{seed}"] for seed in seeds], axis=0)
        beta = cache[f"C_b{budget}_beta_common"]
        interval(female-beta, "women_minus_beta", "D", budget, training_runs=len(seeds))
        for column, target in enumerate(TARGETS):
            women_loss, beta_loss, source_loss = [values[:,column].sum()/counts.sum() for values in (female, beta, cache["endpoint_C"])]
            source_share = (women_loss-source_loss)/(women_loss-beta_loss)
            decomposition.append(dict(budget=budget, target=target, paired_runs=len(seeds), women_loss=women_loss,
                source_loss=source_loss, beta_loss=beta_loss, beta_vs_source_pct=100*(source_loss-beta_loss)/source_loss,
                beta_vs_women_pct=100*(women_loss-beta_loss)/women_loss, source_share_of_women_to_beta_gain=source_share,
                adapter_share_of_women_to_beta_gain=1-source_share))
    save_frame(pd.DataFrame(records), "predictive_intervals")
    save_frame(pd.DataFrame(decomposition), "gain_decomposition")
    calibration = []
    for model, path in [("C", "models/C"), ("Intercept", "runs/C/intercept/b540_s17"), ("Beta", "runs/C/beta/b540_s17")]:
        probability = np.load(EXPERIMENTS / path / "test_predictions.npy")
        for column, target in enumerate(TARGETS):
            calibration.append(dict(model=model, target=target, mean_probability=probability[:,column].mean(), observed_rate=truth[:,column].mean()))
    save_frame(pd.DataFrame(calibration), "calibration_summary")
    metadata = pd.read_parquet(DATA / "prepared/women_atomic_vaep_rows_ltr_n5_h10_v2.parquet", columns=["game_id", *TARGETS])
    pool = metadata.loc[~metadata.game_id.isin(games)]
    rate = pool[list(TARGETS)].mean().to_numpy()
    constant = match_losses(np.broadcast_to(rate, truth.shape), truth, groups).sum(0)/counts.sum()
    save_frame(pd.DataFrame([dict(target=target, training_rate=rate[column], test_log_loss=constant[column]) for column,target in enumerate(TARGETS)]), "constant_rate_baseline")
    return metrics

def borderline_check():
    cached = np.load(EVIDENCE / "predictive_match_losses.npz")
    delta = cached["endpoint_D"][:,1]-cached["C_b540_beta"][:,1]
    records=[]
    for seed in (20261129,20261130,20261201,20261202,20261203):
        weights=make_weights(cached["games"], 10000, seed)
        samples=weights@delta/(weights@cached["action_counts"])
        lower,upper=np.quantile(samples,[.025,.975])
        records.append(dict(seed=seed,draws=10000,target="concedes",comparison="W-1.59M minus M-4.58M + Beta",
                            difference=delta.sum()/cached["action_counts"].sum(),lower=lower,upper=upper,excludes_zero=bool(lower>0 or upper<0)))
    result=pd.DataFrame(records)
    save_frame(result,"borderline_stability")
    return result

def player_evidence():
    from player_analysis import atomic_values, player_values
    actions,games,groups,counts=load_test()
    context=pd.read_parquet(DATA / "test/player_context.parquet")
    paths={"A":"models/A", "C":"models/C", "D":"models/D", "C_adapter":"runs/C/beta/b540_s17", "C_continued":"runs/C/continued_match/b540_s17"}
    valuations={}
    for model,path in paths.items():
        print(f"Revaluing full atomic sequences: {model}",flush=True)
        valuations[model]=atomic_values(actions,np.load(EXPERIMENTS / path / "test_predictions.npy"))
    all_players,players=player_values(actions,valuations,context)
    save_frame(players,"player_values")
    values=actions[["game_id","action_id","player_id","type_name"]].copy()
    for model,frame in valuations.items():
        for column in frame:
            values[f"{model}_{column}"]=frame[column].to_numpy()
    values.to_parquet(EVIDENCE / "action_values.parquet",index=False)
    minutes=pd.read_csv(DATA / "minutes/women_test_player_match_minutes.csv")
    eligible=minutes.loc[minutes.player_id.isin(players.player_id)]
    exposure=eligible.pivot_table(index="game_id",columns="player_id",values="minutes_played",aggfunc="sum",fill_value=0).reindex(index=games,columns=players.player_id,fill_value=0).to_numpy()
    np.testing.assert_allclose(exposure.sum(0),players.test_minutes,atol=1e-8)
    summaries={"games":games,"players":players.player_id.to_numpy(),"minutes":exposure}
    selected=values.loc[values.player_id.isin(players.player_id)]
    for model in paths:
        for component in ("vaep","offensive","defensive"):
            matrix=selected.pivot_table(index="game_id",columns="player_id",values=f"{model}_{component}_value",aggfunc="sum",fill_value=0).reindex(index=games,columns=players.player_id,fill_value=0).to_numpy()
            summaries[f"{model}_{component}"]=matrix
    np.savez_compressed(EVIDENCE / "player_match_summaries.npz",**summaries)
    return players

def render_assets():
    import player_assets
    import predictive_assets
    weights=np.load(EVIDENCE / "test_match_resamples.npz")["weights"]
    players=pd.read_csv(EVIDENCE / "player_values.csv")
    summaries=np.load(EVIDENCE / "player_match_summaries.npz")
    player_assets.ranking_analysis(players)
    player_assets.replacement_analysis(players)
    centrebacks,shortlist=player_assets.shortlist_analysis(players,summaries,weights)
    player_assets.player_pair_comparison(centrebacks)
    player_assets.event_comparison(players,summaries)
    predictive_assets.learning_curves(False)
    predictive_assets.women_budget()
    tables()

def tables():
    from player_assets import save_rows
    metrics=pd.read_csv(EVIDENCE / "metrics_used.csv")
    direct=metrics.query('method == "direct"').set_index(["source","target"])
    full=metrics.query('source == "C" and budget == 540').groupby(["method","target"]).log_loss.mean().unstack()
    constant=pd.read_csv(EVIDENCE / "constant_rate_baseline.csv").set_index("target")
    rows=[("Constant-rate",*constant.loc[list(TARGETS),"test_log_loss"]),
          ("M-1.59M",*[direct.loc[("A",target),"log_loss"] for target in TARGETS]),
          ("W-1.59M",*[direct.loc[("D",target),"log_loss"] for target in TARGETS]),
          ("M-4.58M",*[direct.loc[("C",target),"log_loss"] for target in TARGETS])]
    for method,label in [("intercept","Intercept"),("logistic","Logistic"),("context","Action-context"),("continued_match","Continued training"),("beta","Beta")]:
        rows.append(("M-4.58M + "+label,*full.loc[method,list(TARGETS)]))
    minima=np.min([row[1:] for row in rows],axis=0)
    formatted=[]
    for label,*values in rows:
        formatted.append([label,*[rf"\textbf{{{value*1000:.3f}}}" if abs(value-minima[column])<1e-14 else f"{value*1000:.3f}" for column,value in enumerate(values)]])
    save_rows("full_budget",formatted)
    intervals=pd.read_csv(EVIDENCE / "predictive_intervals.csv")
    rows=[]
    for reference,label in [("C","M-4.58M"),("D","W-1.59M"),("continued training","M-4.58M + Continued training"),("Intercept","M-4.58M + Intercept")]:
        group=intervals.query('group == "full_budget_minus_beta" and reference == @reference').set_index("target")
        rows.append([label,*[f"{group.loc[target,'difference']*1e4:+.2f} [{group.loc[target,'lower']*1e4:+.2f}, {group.loc[target,'upper']*1e4:+.2f}]" for target in TARGETS]])
    save_rows("loss_intervals",rows)
    calibration=pd.read_csv(EVIDENCE / "calibration_summary.csv").set_index(["model","target"])
    rows=[[label,*[f"{calibration.loc[(model,target),'mean_probability']*100:.3f}" for target in TARGETS]] for model,label in [("C","M-4.58M"),("Intercept","M-4.58M + Intercept"),("Beta","M-4.58M + Beta")]]
    rows.append(["Observed test-label frequency",*[f"{calibration.loc[('C',target),'observed_rate']*100:.3f}" for target in TARGETS]])
    save_rows("probability_levels",rows)
    stability=pd.read_csv(EVIDENCE / "borderline_stability.csv")
    save_rows("borderline",[[row.seed,f"{row.difference*1e4:+.3f}",f"[{row.lower*1e4:+.3f}, {row.upper*1e4:+.3f}]", "Yes" if row.excludes_zero else "No"] for row in stability.itertuples()])

def main(stage):
    EVIDENCE.mkdir(exist_ok=True)
    SCRATCH.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        if stage in ("all","predictive"):
            predictive_evidence()
            print(borderline_check().to_string(index=False),flush=True)
        if stage in ("all","players"):
            player_evidence()
        if stage in ("all","assets"):
            render_assets()

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["all","predictive","players","assets"])
    main(parser.parse_args().stage)
