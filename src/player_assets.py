import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / "paper"
WORK = ROOT / "temp"
EVIDENCE = ROOT / "evidence"
FIGURES = VERSION / "figures"
TABLES = VERSION / "tables"
DRAW_COUNT = 2000
DRAW_SEED = 20261127
MODEL_NAMES = {"A": "M-1.59M", "C": "M-4.58M", "C_adapter": "M-4.58M + Beta", "C_continued": "M-4.58M + continued training", "D": "W-1.59M"}
POSITION_NAMES = {"Forward": "Forward", "Wide Midfielder / Winger": "Wide midfielder / winger", "Attacking Midfield": "Attacking midfield", "Central Midfield": "Central midfield", "Defensive Midfield": "Defensive midfield", "Center Back": "Center-back", "Fullback / Wing Back": "Fullback / wing-back"}
POSITION_COLORS = dict(zip(POSITION_NAMES, ["#d95f02", "#7570b3", "#e7298a", "#66a61e", "#1b9e77", "#1f78b4", "#a6761d"]))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .04})

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def save_frame(frame, name):
    frame.to_csv(EVIDENCE / f"{name}.csv", index=False)

def save_rows(name, rows):
    content = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows) + "\n"
    (TABLES / f"{name}.tex").write_text(content, encoding="utf-8")

def save_figure(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf")
    figure.savefig(WORK / f"{name}.png", dpi=170)
    plt.close(figure)

def ranking_analysis(players):
    records = []
    pairs = [("C", "C_adapter"), ("C_adapter", "D"), ("C", "D"), ("A", "D"), ("A", "C"), ("C_continued", "D")]
    for first, second in pairs:
        for component in ("offensive", "defensive", "total"):
            suffix = "per90" if component == "total" else f"{component}_per90"
            records.append({"first": first, "second": second, "component": component, "players": len(players),
                            "rho": spearmanr(players[f"{first}_{suffix}"], players[f"{second}_{suffix}"]).statistic})
    summary = pd.DataFrame(records)
    save_frame(summary, "model_rank_agreement")
    rows = []
    for first, second in pairs:
        selected = summary.query("first == @first and second == @second").set_index("component")
        rows.append([f"{MODEL_NAMES[first]} vs {MODEL_NAMES[second]}",
                     *[f"{selected.loc[component, 'rho']:.3f}" for component in ("offensive", "defensive", "total")]])
    save_rows("model_agreement", rows)
    position_records = []
    for position, group in [("All eligible players", players)] + [(name, players[players.position_bucket == code]) for code, name in POSITION_NAMES.items()]:
        position_records.append({"position": position, "players": len(group),
                                 "offensive_rho": spearmanr(group.C_adapter_offensive_per90, group.D_offensive_per90).statistic,
                                 "defensive_rho": spearmanr(group.C_adapter_defensive_per90, group.D_defensive_per90).statistic})
    positions = pd.DataFrame(position_records)
    save_frame(positions, "position_agreement")
    save_rows("position_agreement", [[record.position, record.players, f"{record.offensive_rho:.3f}", f"{record.defensive_rho:.3f}"] for record in positions.itertuples()])
    figure, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    for axis, component, title in zip(axes, ("offensive", "defensive"), ("Attacking contribution", "Defensive contribution")):
        for position, color in POSITION_COLORS.items():
            group = players[players.position_bucket == position]
            axis.scatter(group[f"D_{component}_per90"], group[f"C_adapter_{component}_per90"], s=10,
                         alpha=.60, color=color, edgecolors="none", label=POSITION_NAMES[position], rasterized=True)
        values = players[[f"D_{component}_per90", f"C_adapter_{component}_per90"]].to_numpy()
        lower, upper = values.min(), values.max()
        margin = (upper - lower) * .04
        axis.plot([lower - margin, upper + margin], [lower - margin, upper + margin], color="#555555", linewidth=.8, linestyle="--")
        axis.set(xlim=(lower - margin, upper + margin), ylim=(lower - margin, upper + margin), title=title, xlabel="W-1.59M value per 90")
        axis.grid(alpha=.15)
    axes[0].set_ylabel("M-4.58M + Beta value per 90")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.06), fontsize=7)
    figure.tight_layout(rect=(0, .14, 1, 1))
    save_figure(figure, "player_components")
    return summary


def replacement_analysis(players):
    columns = ["player_id", "game_id", "type_name", "C_adapter_defensive_value", "D_defensive_value", "C_adapter_offensive_value", "D_offensive_value"]
    actions = pd.read_parquet(EVIDENCE / "action_values.parquet", columns=columns)
    actions = actions[actions.player_id.isin(players.player_id)].copy()
    roster = players.set_index("player_id")
    per90 = 90 / roster.test_minutes
    grouped = actions.groupby("player_id")[["C_adapter_defensive_value", "D_defensive_value"]].sum().reindex(roster.index).fillna(0)
    baseline = grouped.C_adapter_defensive_value * per90
    reference = grouped.D_defensive_value * per90
    np.testing.assert_allclose(baseline, roster.C_adapter_defensive_per90, atol=1e-10)
    np.testing.assert_allclose(reference, roster.D_defensive_per90, atol=1e-10)
    baseline_rho = spearmanr(baseline, reference).statistic
    actions["defensive_delta"] = actions.C_adapter_defensive_value - actions.D_defensive_value
    total_absolute = actions.defensive_delta.abs().sum()
    records, type_deltas = [], {}
    for action_type, selected in actions.groupby("type_name"):
        delta = selected.groupby("player_id").defensive_delta.sum().reindex(roster.index).fillna(0)
        type_deltas[action_type] = delta
        correlation = spearmanr(baseline - delta * per90, reference).statistic
        records.append({"type": action_type, "actions": len(selected), "players_with_type": selected.player_id.nunique(),
                        "baseline_rho": baseline_rho, "replacement_rho": correlation, "rho_change": correlation - baseline_rho,
                        "absolute_difference_share": selected.defensive_delta.abs().sum() / total_absolute,
                        "mean_defensive_difference": selected.defensive_delta.mean()})
    summary = pd.DataFrame(records).sort_values("rho_change", ascending=False)
    save_frame(summary, "action_replacement")
    np.testing.assert_allclose(baseline - sum(type_deltas.values()) * per90, reference, atol=1e-10)
    figure, axes = plt.subplots(1, 2, figsize=(7, 5.4), gridspec_kw={"width_ratios": [3.3, 1.6]}, sharey=True)
    order = summary.sort_values("rho_change")
    indexes = np.arange(len(order))
    axes[0].barh(indexes, order.rho_change, color=np.where(order.rho_change >= 0, "#2878A0", "#C45B48"), height=.7)
    axes[0].set_yticks(indexes, ["own goal" if name == "owngoal" else name.replace("_", " ") for name in order.type])
    axes[0].axvline(0, color="#555555", linewidth=.7)
    axes[0].set_xlabel("Change in defensive rank correlation")
    axes[0].set_title("Replace one action type at a time")
    axes[0].grid(axis="x", alpha=.18)
    axes[1].barh(indexes, order.absolute_difference_share * 100, color="#9A9A9A", height=.7)
    for index, record in enumerate(order.itertuples()):
        axes[1].text(record.absolute_difference_share * 100 + .45, index, f"{record.actions:,}", va="center", fontsize=7)
    axes[1].set_xlim(0, max(order.absolute_difference_share * 100) + 12)
    axes[1].set_xlabel("Share of absolute\ndefensive score differences (%)")
    axes[1].set_title("Labels: number of actions")
    axes[1].tick_params(axis="y", left=False)
    figure.tight_layout(w_pad=2)
    save_figure(figure, "action_replacement")
    case_ids = select_case_players(players).player_id
    case_actions = actions[actions.player_id.isin(case_ids)].copy()
    case_actions["offensive_delta"] = case_actions.C_adapter_offensive_value - case_actions.D_offensive_value
    case_types = case_actions.groupby(["player_id", "type_name"])[["offensive_delta", "defensive_delta"]].sum().reset_index()
    for component in ("offensive", "defensive"):
        case_types[f"{component}_per90_difference"] = case_types[f"{component}_delta"] * case_types.player_id.map(per90)
    case_types["total_per90_difference"] = case_types.offensive_per90_difference + case_types.defensive_per90_difference
    save_frame(case_types, "case_action_decomposition")
    return summary, case_types


def select_case_players(players):
    eligible = players.loc[players.position_bucket.eq("Center Back")
        & players.test_games_played.ge(5) & players.test_minutes.ge(450)].copy()
    eligible["absolute_difference"] = (eligible.C_adapter_per90 - eligible.D_per90).abs()
    selected = eligible.sort_values(["absolute_difference", "player_id"], ascending=[False, True]).head(2)
    if len(selected) != 2:
        raise ValueError("Case studies require two eligible center-backs")
    return selected


def order_case_matches(matches, match_metadata):
    dates = match_metadata[["match_id", "match_date"]].rename(columns={"match_id": "game_id"})
    dated = matches.merge(dates, on="game_id", how="left", validate="many_to_one")
    dated["match_date"] = pd.to_datetime(dated["match_date"], errors="raise")
    if dated.match_date.isna().any():
        raise ValueError("Every case match must have a date in the local prepared metadata")
    return dated.sort_values(["player_name", "component", "match_date", "game_id"]).reset_index(drop=True)


def select_shortlist_rows(players, top_k=15):
    main = players.sort_values(["C_adapter_rank", "player_id"]).head(top_k).copy()
    women = players.sort_values(["D_rank", "player_id"]).head(top_k)
    additional = women.loc[~women.player_id.isin(main.player_id)].copy()
    main["shortlist"] = f"M-4.58M + Beta top {top_k}"
    additional["shortlist"] = f"W-1.59M top {top_k} only"
    main["beta_only"] = ~main.player_id.isin(women.player_id)
    additional["beta_only"] = False
    return pd.concat([main, additional], ignore_index=True)


def shortlist_analysis(players, summaries, weights):
    np.testing.assert_array_equal(players.player_id.to_numpy(), summaries["players"])
    sampled_minutes = weights @ summaries["minutes"]
    centrebacks = np.flatnonzero(players.position_bucket.to_numpy() == "Center Back")
    actual = players.iloc[centrebacks].copy()
    for model in ("C_adapter", "D"):
        actual[f"{model}_rank"] = actual[f"{model}_per90"].rank(ascending=False, method="min")
        totals = weights @ summaries[f"{model}_vaep"][:, centrebacks]
        minutes = sampled_minutes[:, centrebacks]
        values = np.divide(90 * totals, minutes, out=np.full_like(totals, np.nan), where=minutes > 0)
        ranks = rankdata(-values, axis=1, method="min", nan_policy="omit")
        actual[f"{model}_rank_lower"] = np.nanquantile(ranks, .05, axis=0)
        actual[f"{model}_rank_upper"] = np.nanquantile(ranks, .95, axis=0)
        actual[f"{model}_top15_share"] = np.sum(ranks <= 15, axis=0) / np.sum(np.isfinite(ranks), axis=0)
        actual[f"{model}_valid_draws"] = np.sum(np.isfinite(ranks), axis=0)
    save_frame(actual, "centreback_shortlist_all")
    selected = select_shortlist_rows(actual)
    save_frame(selected, "centreback_shortlist_display")
    rows = [r"\multicolumn{7}{@{}l}{\textbf{Main shortlist: M-4.58M + Beta top 15}} \\",
            r"\addlinespace[2pt]"]
    escapes = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}
    for index, record in enumerate(selected.to_dict("records")):
        if index == 15:
            rows.extend([r"\midrule",
                         r"\multicolumn{7}{@{}l}{\textbf{Additional comparison players: W-1.59M top 15 only}} \\",
                         r"\addlinespace[2pt]"])
        name = "".join(escapes.get(character, character) for character in record["player_name"])
        if record["beta_only"]:
            name += r"\textsuperscript{*}"
        row = [name, str(int(record["test_games_played"])), f"{record['test_minutes']:.0f}"]
        for model in ("C_adapter", "D"):
            row.extend([f"{record[model + '_rank']:.0f}", f"{100 * record[model + '_top15_share']:.0f}\\%"])
        rows.append(" & ".join(row) + r" \\")
    (TABLES / "shortlist_comparison.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return actual, selected


def player_pair_comparison(players, reference_name="Justine Vanhaevermaet", candidate_name="Melissa Friedrich"):
    reference = players.loc[players.player_name.eq(reference_name)]
    candidate = players.loc[players.player_name.eq(candidate_name)]
    if len(reference) != 1 or len(candidate) != 1:
        raise ValueError("The player comparison requires one unique record for each named player")
    reference, candidate = reference.iloc[0], candidate.iloc[0]
    if reference.primary_position != candidate.primary_position:
        raise ValueError("The player comparison requires the same primary position")
    records = []
    for label, suffix in [("Attacking", "_offensive_per90"), ("Defensive", "_defensive_per90"), ("Total", "_per90")]:
        records.append({"component": label, **{MODEL_NAMES[model]: float(candidate[model + suffix] - reference[model + suffix])
                                             for model in ("D", "C_adapter")}})
    result = pd.DataFrame(records)
    save_frame(result, "player_pair_comparison")
    save_rows("player_pair_comparison", [[record["component"], *[f"${record[MODEL_NAMES[model]]:+.3f}$" for model in ("D", "C_adapter")]]
                                         for record in records])
    return result


def select_event_matches(players, summaries):
    np.testing.assert_array_equal(players.player_id.to_numpy(), summaries["players"])
    records = []
    for player in select_case_players(players).itertuples():
        index = int(np.flatnonzero(summaries["players"] == player.player_id)[0])
        minutes = summaries["minutes"][:, index]
        delta = summaries["C_adapter_vaep"][:, index] - summaries["D_vaep"][:, index]
        differences = np.divide(90 * delta, minutes, out=np.full_like(delta, np.nan), where=minutes > 0)
        selected = int(np.nanargmax(np.abs(differences)))
        records.append({"player_id": player.player_id, "player_name": player.player_name,
                        "game_id": int(summaries["games"][selected])})
    return pd.DataFrame(records)


def event_comparison(players, summaries):
    settings = [("Di Marino: foul", 3912481, 2243, 47116, "foul", "defensive", 2402, "126b9732-faef-4014-9a4f-34389575b42a"),
                ("Linari: penalty shot", 3912518, 1659, 10208, "shot_penalty", "offensive", 470, "513b858f-ef35-4f27-b96e-eb0725dbfae5"),
                ("Linari: goal outcome", 3912518, 1660, 10208, "goal", "offensive", 470, "513b858f-ef35-4f27-b96e-eb0725dbfae5")]
    selected = select_event_matches(players, summaries)
    expected = {(record[3], record[1]) for record in settings}
    if set(selected[["player_id", "game_id"]].itertuples(index=False, name=None)) != expected:
        raise ValueError("The selected players or matches no longer match the reported event examples")
    games = selected.game_id.tolist()
    columns = ["game_id", "action_id", "player_id", "type_name", "original_event_id", "period_id", "time_seconds"]
    actions = pd.read_parquet(ROOT / "data/test/test_actions.parquet", columns=columns, filters=[("game_id", "in", games)])
    values = pd.read_parquet(EVIDENCE / "action_values.parquet", filters=[("game_id", "in", games)])
    actions = actions.set_index(["game_id", "action_id"])
    values = values.set_index(["game_id", "action_id"])
    if not actions.index.is_unique or not values.index.is_unique:
        raise ValueError("Event comparisons require unique match/action keys")
    records, locations = [], []
    for label, game_id, action_id, player_id, kind, component, seconds, event_id in settings:
        action = actions.loc[(game_id, action_id)]
        valuation = values.loc[(game_id, action_id)]
        if (action.player_id != player_id or valuation.player_id != player_id or action.type_name != kind
                or valuation.type_name != kind or action.period_id != 2 or action.time_seconds != seconds
                or action.original_event_id != event_id):
            raise ValueError(f"Recorded event identity does not match {label}")
        baseline = float(valuation[f"D_{component}_value"])
        adapted = float(valuation[f"C_adapter_{component}_value"])
        records.append({"action": label, "W-1.59M": baseline, "M-4.58M + Beta": adapted, "difference": adapted - baseline})
        locations.append({"action": label, "game_id": game_id, "action_id": action_id, "event_id": event_id,
                          "period": int(action.period_id), "time_seconds": float(action.time_seconds),
                          "period_clock": f"{seconds // 60:02d}:{seconds % 60:02d}"})
    records.append({"action": "Linari: both actions", **{key: sum(record[key] for record in records[1:])
                                                       for key in ("W-1.59M", "M-4.58M + Beta", "difference")}})
    result, locations = pd.DataFrame(records), pd.DataFrame(locations)
    save_frame(result, "event_comparison")
    save_frame(locations, "event_locations")
    rows = []
    for index, record in enumerate(records):
        if index == 3:
            rows.append(r"\midrule")
        rows.append(" & ".join([record["action"], f"${record['W-1.59M']:.3f}$",
                                f"${record['M-4.58M + Beta']:.3f}$", f"${record['difference']:+.3f}$"]) + r" \\")
    (TABLES / "event_comparison.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return result, locations
