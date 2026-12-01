from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet

from study_paths import ROOT, read_json, write_json

SNAPSHOT = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
WOMEN_COMPETITIONS = ((37, 281, "WSL"), (135, 281, "Frauen Bundesliga"),
    (182, 281, "Liga F"), (131, 281, "Serie A Women"), (49, 107, "NWSL"))
MEN_COMPETITIONS = ((11, 27, "La Liga"), (2, 27, "Premier League"),
    (12, 27, "Serie A"), (7, 27, "Ligue 1"))


def fetch_file(relative, destination, opener=urlopen):
    target = destination / relative
    if target.is_file():
        if target.suffix == ".json":
            read_json(target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".download")
    url = f"https://raw.githubusercontent.com/statsbomb/open-data/{SNAPSHOT}/{relative}"
    for attempt in range(3):
        try:
            with opener(url, timeout=90) as response:
                payload = response.read()
            if target.suffix == ".json":
                json.loads(payload)
            temporary.write_bytes(payload)
            temporary.replace(target)
            return target
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def download_inputs(root=ROOT, include_men=False, workers=6):
    root = Path(root)
    destination = root / "data/raw/open-data"
    manifest = read_json(root / "data/design/manifest.json")
    women_games = set(manifest["pool_games"]) | set(manifest["test_games"])
    for relative in ("README.md", "LICENSE.pdf", "data/competitions.json"):
        fetch_file(relative, destination)
    selected = set()
    found_women = set()
    competitions = WOMEN_COMPETITIONS + (MEN_COMPETITIONS if include_men else ())
    for competition, season, league in competitions:
        path = fetch_file(f"data/matches/{competition}/{season}.json", destination)
        available = {int(match["match_id"]) for match in read_json(path)}
        if (competition, season, league) in WOMEN_COMPETITIONS:
            found_women.update(available)
            selected.update(available & women_games)
        else:
            selected.update(available)
    missing = women_games - found_women
    if missing:
        raise ValueError(f"Pinned upstream snapshot lacks {len(missing)} fixed women's matches")
    paths = [f"data/{kind}/{game}.json" for game in sorted(selected) for kind in ("events", "lineups")]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, path in enumerate(executor.map(lambda relative: fetch_file(relative, destination), paths), 1):
            if index % 100 == 0 or index == len(paths):
                print(f"Downloaded or reused {index}/{len(paths)} event and lineup files", flush=True)
    write_json(destination / "download_manifest.json", {
        "snapshot": SNAPSHOT, "matches": sorted(selected), "include_men": include_men})
    return sorted(selected)


def prepare_rows(root=ROOT, dataset="women"):
    from atomic_vaep_data import (
        _write_game_frames, convert_to_atomic_ltr, make_atomic_vaep_rows,
        make_events_compatible_with_socceraction, spadl, StatsBombLoader)

    root = Path(root)
    prepared = root / "data/prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    raw = root / "data/raw/open-data/data"
    path = prepared / f"{dataset}_atomic_vaep_rows_ltr_n5_h10_v2.parquet"
    if all(candidate.is_file() for candidate in (path, prepared / f"{dataset}_pos.parquet",
            prepared / f"{dataset}_matches_competition_events_method.pkl")):
        return path
    design = read_json(root / "data/design/manifest.json")
    selected = set(design["pool_games"]) | set(design["test_games"]) if dataset == "women" else None
    competitions = WOMEN_COMPETITIONS if dataset == "women" else MEN_COMPETITIONS
    loader = StatsBombLoader(getter="local", root=str(raw))
    positions = []
    matches = []
    processed = set()

    def frames():
        for competition, season, league in competitions:
            metadata = read_json(raw / f"matches/{competition}/{season}.json")
            matches.extend({"match_id": match["match_id"], "match_date": match["match_date"]}
                           for match in metadata if selected is None or match["match_id"] in selected)
            games = loader.games(competition_id=competition, season_id=season)
            for game in games.itertuples():
                if selected is not None and game.game_id not in selected:
                    continue
                if game.game_id in processed:
                    raise ValueError(f"Duplicate match: {game.game_id}")
                events = make_events_compatible_with_socceraction(loader.events(game.game_id))
                actions = spadl.statsbomb.convert_to_actions(events, home_team_id=game.home_team_id)
                actions = spadl.play_left_to_right(actions, home_team_id=game.home_team_id)
                actions["league"] = league
                if "position_name" in events:
                    positions.append(events[["player_id", "position_name"]].dropna())
                processed.add(game.game_id)
                yield make_atomic_vaep_rows(convert_to_atomic_ltr(actions), dataset)
        if selected is not None and processed != selected:
            raise ValueError("Prepared matches do not match the fixed experimental design")

    _write_game_frames(frames(), path, expected_rows=2256401 if dataset == "women" else 4583701)
    pd.concat(positions, ignore_index=True).to_parquet(prepared / f"{dataset}_pos.parquet", index=False)
    pd.DataFrame(matches).to_pickle(prepared / f"{dataset}_matches_competition_events_method.pkl")
    return path


def prepare_test_inputs(root=ROOT):
    from atomic_vaep_data import build_primary_position_map, bucket_position
    from player_minutes import build_minutes_tables, TOTALS_FILENAME, MATCHES_FILENAME, METADATA_FILENAME

    root = Path(root)
    data = root / "data"
    design = read_json(data / "design/manifest.json")
    specification = read_json(data / "design/test_input_spec.json")
    source = prepare_rows(root)
    destination = data / "test"
    destination.mkdir(parents=True, exist_ok=True)
    if len(design["features"]) != 256 or set(design["pool_games"]) & set(design["test_games"]):
        raise ValueError("Invalid feature order or overlapping train/test matches")
    actions = pd.read_parquet(source, columns=specification["action_columns"])
    actions = actions.loc[actions.game_id.isin(design["test_games"])].reset_index(drop=True)
    actions["player_id"] = actions.player_id.astype("int64")
    if len(actions) != specification["test_actions"] or set(actions.game_id) != set(design["test_games"]):
        raise ValueError("Unexpected test actions or matches")
    actions.to_parquet(destination / "test_actions.parquet", index=False)
    features = np.lib.format.open_memmap(destination / "test_features.npy", mode="w+", dtype="float32",
        shape=(len(actions), len(design["features"])))
    offset = 0
    for batch in parquet.ParquetFile(source).iter_batches(batch_size=8192, columns=["game_id", *design["features"]]):
        rows = batch.to_pandas()
        selected = rows.loc[rows.game_id.isin(design["test_games"]), design["features"]].to_numpy(dtype=np.float32)
        features[offset:offset + len(selected)] = selected
        offset += len(selected)
    if offset != len(actions):
        raise ValueError("Features and actions are not aligned")
    features.flush()
    del features
    positions = pd.read_parquet(data / "prepared/women_pos.parquet")
    positions["position_name"] = positions.position_name.str.strip()
    positions = positions.loc[~positions.position_name.str.casefold().isin(["", "unknown"])]
    mapped = pd.Series(build_primary_position_map(positions), name="primary_position").rename_axis("player_id").reset_index()
    mapped["position_bucket"] = mapped.primary_position.map(bucket_position)
    totals, appearances, summaries = build_minutes_tables(design["test_games"], data / "raw/open-data/data")
    minutes = data / "minutes"
    minutes.mkdir(parents=True, exist_ok=True)
    totals.to_csv(minutes / TOTALS_FILENAME, index=False, float_format="%.9f")
    appearances.to_csv(minutes / MATCHES_FILENAME, index=False, float_format="%.9f")
    write_json(minutes / METADATA_FILENAME, {"test_game_ids": design["test_games"], "matches": summaries})
    totals.merge(mapped, on="player_id", how="left", validate="one_to_one").to_parquet(
        destination / "player_context.parquet", index=False)
    return {"test_actions": len(actions), "test_matches": actions.game_id.nunique(), "features": len(design["features"])}


def ensure_inputs(root=ROOT, download=False, include_men=False):
    root = Path(root)
    for relative in ("evidence", "temp", "paper/figures", "paper/tables"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    required = ("test/test_actions.parquet", "test/test_features.npy", "test/player_context.parquet",
        "minutes/women_test_player_match_minutes.csv", "prepared/women_atomic_vaep_rows_ltr_n5_h10_v2.parquet",
        "prepared/women_matches_competition_events_method.pkl")
    if not all((root / "data" / name).is_file() for name in required):
        if download:
            download_inputs(root, include_men=include_men)
        elif not (root / "data/raw/open-data/data/competitions.json").is_file():
            raise FileNotFoundError("Read the upstream data terms, then run notebook 01 or scripts/fetch_data.py --download")
        prepare_test_inputs(root)
    if include_men:
        if download:
            download_inputs(root, include_men=True)
        prepare_rows(root, dataset="men2015")
    print("Local women's inputs are ready; no data are downloaded from this research repository.")
