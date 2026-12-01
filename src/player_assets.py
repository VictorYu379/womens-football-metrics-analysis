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


def shortlist_and_cases(players, summaries, weights):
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
    selected = actual.sort_values(["D_rank", "player_id"]).head(7)
    save_frame(selected, "centreback_shortlist_display")
    rows = []
    for record in selected.to_dict("records"):
        row = [record["player_name"], int(record["test_games_played"]), f"{record['test_minutes']:.0f}"]
        for model in ("D", "C_adapter"):
            row.extend([f"{record[model + '_rank']:.0f} [{record[model + '_rank_lower']:.0f}, {record[model + '_rank_upper']:.0f}]",
                        f"{100 * record[model + '_top15_share']:.0f}\\%"])
        rows.append(row)
    save_rows("shortlist", rows)
    case_records, match_records = [], []
    case_names = select_case_players(players).player_name.tolist()
    for player_name in case_names:
        index = int(np.flatnonzero(players.player_name.to_numpy() == player_name)[0])
        player = players.iloc[index]
        for component in ("offensive", "defensive", "vaep"):
            delta = summaries[f"C_adapter_{component}"][:, index] - summaries[f"D_{component}"][:, index]
            totals = weights @ delta
            minutes = sampled_minutes[:, index]
            values = np.divide(90 * totals, minutes, out=np.full_like(totals, np.nan), where=minutes > 0)
            lower, upper = np.nanquantile(values, [.025, .975])
            case_records.append({"player_name": player_name, "player_id": player.player_id, "component": component,
                                 "matches": player.test_games_played, "minutes": player.test_minutes,
                                 "difference": 90 * delta.sum() / summaries['minutes'][:, index].sum(),
                                 "lower": lower, "upper": upper, "valid_draws": np.isfinite(values).sum()})
            for match in np.flatnonzero(summaries["minutes"][:, index] > 0):
                match_records.append({"player_name": player_name, "game_id": summaries["games"][match], "component": component,
                                      "minutes": summaries["minutes"][match, index], "difference": delta[match],
                                      "per90_difference": 90 * delta[match] / summaries["minutes"][match, index]})
    cases, matches = pd.DataFrame(case_records), pd.DataFrame(match_records)
    match_metadata = pd.read_pickle(ROOT / "data/prepared/women_matches_competition_events_method.pkl")
    matches = order_case_matches(matches, match_metadata)
    save_frame(cases, "case_summary")
    save_frame(matches, "case_match_differences")
    figure, axes = plt.subplots(1, 2, figsize=(7, 3.1))
    total_differences = matches.loc[matches.component.eq("vaep"), "per90_difference"]
    lower = min(0.0, total_differences.min())
    upper = max(0.0, total_differences.max())
    padding = max(0.02, (upper - lower) * .12)
    for axis, player_name in zip(axes, case_names):
        values = matches.query('player_name == @player_name and component == "vaep"').sort_values(["match_date", "game_id"])
        indexes = np.arange(1, len(values) + 1)
        axis.bar(indexes, values.per90_difference, color=np.where(values.per90_difference >= 0, "#2878A0", "#C45B48"), width=.65)
        total = cases.query('player_name == @player_name and component == "vaep"').iloc[0]
        axis.axhline(total.difference, linestyle="--", color="#333333", linewidth=1, label="All-match per-90 difference")
        axis.axhline(0, color="#777777", linewidth=.6)
        axis.set(title=f"{player_name}\n{total.matches} matches, {total.minutes:.0f} minutes", xlabel="Match date",
                 xticks=indexes, xticklabels=values.match_date.dt.strftime("%d %b\n%Y"), ylim=(lower-padding, upper+padding))
        axis.tick_params(axis="x", labelsize=7)
        for label in axis.get_xticklabels():
            label.set_rotation(30)
            label.set_ha("right")
        axis.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Total value per 90: Beta minus W-1.59M")
    axes[1].legend(frameon=False, loc="lower right", fontsize=7)
    figure.tight_layout()
    save_figure(figure, "case_matches")
    return selected, cases
