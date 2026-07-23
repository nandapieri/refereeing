#!/usr/bin/env python3
"""Build the World Cup 2026 foul-level refereeing dataset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DATA_ROOT = Path("/Users/fernanda/Projetos/world-cup/data")
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = DEFAULT_PROJECT_ROOT / "outputs" / "refereeing"
STATSBOMB_PITCH_LENGTH = 120.0
STATSBOMB_PITCH_WIDTH = 80.0


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def name(value: Any) -> Any:
    if isinstance(value, dict):
        return value.get("name")
    return value


def ident(value: Any) -> Any:
    if isinstance(value, dict):
        return value.get("id")
    return None


def nested(event: dict[str, Any], *keys: str) -> Any:
    current: Any = event
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def as_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def latest_match_event_files(statsbomb_root: Path) -> list[Path]:
    match_root = statsbomb_root / "world_cup_2026" / "matches"
    files: list[Path] = []
    for match_dir in sorted(p for p in match_root.iterdir() if p.is_dir()):
        versions = sorted(
            (p for p in match_dir.iterdir() if p.is_dir() and p.name.startswith("v")),
            key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else -1,
        )
        if versions and (versions[-1] / "events.json").exists():
            files.append(versions[-1] / "events.json")
    return files


def load_matches(statsbomb_root: Path) -> pd.DataFrame:
    candidates = [
        statsbomb_root / "world_cup_2026" / "matches.json",
        statsbomb_root / "world_cup_2026" / "group_stage" / "matches.json",
    ]
    frames = []
    for path in candidates:
        if path.exists():
            frames.append(pd.json_normalize(load_json(path), sep="_"))
    if not frames:
        raise FileNotFoundError("No World Cup 2026 matches.json file found")

    matches = pd.concat(frames, ignore_index=True)
    aliases = {
        "competition_stage": ["competition_stage", "competition_stage_name"],
        "competition_stage_id": ["competition_stage_id"],
        "stadium": ["stadium", "stadium_name"],
        "stadium_id": ["stadium_id"],
        "stadium_country": ["stadium_country_name"],
        "referee": ["referee", "referee_name"],
        "referee_id": ["referee_id"],
        "referee_country": ["referee_country_name"],
        "home_team": ["home_team", "home_team_home_team_name"],
        "home_team_id": ["home_team_id", "home_team_home_team_id"],
        "home_team_country": ["home_team_country_name"],
        "away_team": ["away_team", "away_team_away_team_name"],
        "away_team_id": ["away_team_id", "away_team_away_team_id"],
        "away_team_country": ["away_team_country_name"],
        "competition": ["competition", "competition_competition_name", "competition_name"],
        "season": ["season", "season_season_name"],
    }
    for target, sources in aliases.items():
        available = [column for column in sources if column in matches.columns]
        if available:
            matches[target] = matches[available].bfill(axis=1).iloc[:, 0]
    matches = matches.drop_duplicates(subset=["match_id"], keep="first")
    keep = [
        "match_id",
        "match_date",
        "kick_off",
        "match_week",
        "competition",
        "season",
        "competition_stage",
        "competition_stage_id",
        "stadium",
        "stadium_id",
        "stadium_country",
        "referee",
        "referee_id",
        "referee_country",
        "home_team",
        "home_team_id",
        "home_team_country",
        "away_team",
        "away_team_id",
        "away_team_country",
        "home_score",
        "away_score",
        "attendance",
        "neutral_ground",
        "behind_closed_doors",
        "collection_status",
        "play_status",
        "match_status",
        "match_status_360",
        "last_updated",
        "last_updated_360",
    ]
    for column in keep:
        if column not in matches.columns:
            matches[column] = None
    return matches[keep]


def event_type(event: dict[str, Any]) -> Any:
    return name(event.get("type"))


def event_team(event: dict[str, Any]) -> Any:
    return name(event.get("team")) or event.get("team")


def event_team_id(event: dict[str, Any]) -> Any:
    return ident(event.get("team")) or event.get("team_id")


def event_time_key(event: dict[str, Any]) -> tuple[int, int]:
    return int(event.get("period") or 0), int(event.get("index") or 0)


def is_goal_event(event: dict[str, Any]) -> bool:
    if event_type(event) == "Shot" and name(nested(event, "shot", "outcome")) == "Goal":
        return True
    return event_type(event) == "Own Goal For"


def goal_team(event: dict[str, Any]) -> Any:
    return event_team(event)


def score_before(events: list[dict[str, Any]], match: pd.Series) -> dict[str, tuple[int, int]]:
    home_team = match.get("home_team")
    away_team = match.get("away_team")
    home_goals = 0
    away_goals = 0
    scores: dict[str, tuple[int, int]] = {}

    for event in sorted(events, key=event_time_key):
        if event_type(event) == "Foul Committed":
            scores[str(event["id"])] = (home_goals, away_goals)
        if is_goal_event(event):
            team = goal_team(event)
            if team == home_team:
                home_goals += 1
            elif team == away_team:
                away_goals += 1
    return scores


def flatten_foul(event: dict[str, Any], match: pd.Series, score: tuple[int, int]) -> dict[str, Any]:
    foul = event.get("foul_committed") or {}
    card_name = name(foul.get("card"))
    team = event_team(event)
    home_score_before, away_score_before = score

    if team == match.get("home_team"):
        committing_score = home_score_before
        opponent_score = away_score_before
    elif team == match.get("away_team"):
        committing_score = away_score_before
        opponent_score = home_score_before
    else:
        committing_score = None
        opponent_score = None

    score_diff = (
        committing_score - opponent_score
        if committing_score is not None and opponent_score is not None
        else None
    )

    location = event.get("location") or []
    row = {
        "foul_id": f"{match['match_id']}-{event.get('id')}",
        "event_id": event.get("id"),
        "match_id": match["match_id"],
        "event_index": event.get("index"),
        "type": event_type(event),
        "team": team,
        "team_id": event_team_id(event),
        "player": name(event.get("player")) or event.get("player"),
        "player_id": event.get("player_id") or ident(event.get("player")),
        "position": name(event.get("position")) or event.get("position"),
        "minute": event.get("minute"),
        "second": event.get("second"),
        "period": event.get("period"),
        "timestamp": event.get("timestamp"),
        "possession": event.get("possession"),
        "possession_team": name(event.get("possession_team")) or event.get("possession_team"),
        "possession_team_id": event.get("possession_team_id") or ident(event.get("possession_team")),
        "play_pattern": name(event.get("play_pattern")) or event.get("play_pattern"),
        "counterpress": bool(event.get("counterpress")) if event.get("counterpress") is not None else False,
        "advantage": bool(foul.get("advantage")) if foul.get("advantage") is not None else False,
        "under_pressure": bool(event.get("under_pressure")) if event.get("under_pressure") is not None else False,
        "duration": event.get("duration"),
        "location_x": location[0] if len(location) > 0 else None,
        "location_y": location[1] if len(location) > 1 else None,
        "location": as_json(event.get("location")),
        "card_type": card_name or "No Card",
        "yellow": int(card_name == "Yellow Card"),
        "red": int(card_name == "Red Card"),
        "second_yellow": int(card_name == "Second Yellow"),
        "no_card": int(card_name is None),
        "card": int(card_name is not None),
        "foul_committed_type": name(foul.get("type")),
        "offensive": foul.get("offensive"),
        "penalty": foul.get("penalty"),
        "match_date": match.get("match_date"),
        "kick_off": match.get("kick_off"),
        "competition": match.get("competition"),
        "season": match.get("season"),
        "referee": match.get("referee"),
        "referee_id": match.get("referee_id"),
        "referee_country": match.get("referee_country"),
        "stage": match.get("competition_stage"),
        "stage_id": match.get("competition_stage_id"),
        "stadium": match.get("stadium"),
        "stadium_id": match.get("stadium_id"),
        "stadium_country": match.get("stadium_country"),
        "round": match.get("match_week"),
        "home_team": match.get("home_team"),
        "home_team_id_match": match.get("home_team_id"),
        "home_team_country": match.get("home_team_country"),
        "away_team": match.get("away_team"),
        "away_team_id_match": match.get("away_team_id"),
        "away_team_country": match.get("away_team_country"),
        "home_score_final": match.get("home_score"),
        "away_score_final": match.get("away_score"),
        "attendance": match.get("attendance"),
        "neutral_ground": match.get("neutral_ground"),
        "behind_closed_doors": match.get("behind_closed_doors"),
        "collection_status": match.get("collection_status"),
        "play_status": match.get("play_status"),
        "match_status": match.get("match_status"),
        "match_status_360": match.get("match_status_360"),
        "match_last_updated": match.get("last_updated"),
        "match_last_updated_360": match.get("last_updated_360"),
        "home_score_before": home_score_before,
        "away_score_before": away_score_before,
        "score_diff": score_diff,
        "team_winning": int(score_diff > 0) if score_diff is not None else None,
        "team_drawing": int(score_diff == 0) if score_diff is not None else None,
        "team_losing": int(score_diff < 0) if score_diff is not None else None,
        "related_events": as_json(event.get("related_events")),
        "foul_committed": as_json(foul) if foul else None,
    }
    return row


def build_dataset(data_root: Path) -> pd.DataFrame:
    statsbomb_root = data_root / "raw" / "statsbomb"
    matches = load_matches(statsbomb_root).set_index("match_id", drop=False)

    rows: list[dict[str, Any]] = []
    for path in latest_match_event_files(statsbomb_root):
        match_id = int(path.parents[1].name)
        if match_id not in matches.index:
            continue
        events = load_json(path)
        match = matches.loc[match_id]
        scores = score_before(events, match)
        for event in events:
            if event_type(event) == "Foul Committed":
                rows.append(flatten_foul(event, match, scores[str(event["id"])]))

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["match_date", "match_id", "event_index"]).reset_index(drop=True)
        df.insert(0, "foul_number", range(1, len(df) + 1))
    return df


def attacking_x(row: pd.Series) -> Any:
    if row.get("team") == row.get("home_team"):
        return row.get("location_x")
    if row.get("team") == row.get("away_team") and pd.notna(row.get("location_x")):
        return STATSBOMB_PITCH_LENGTH - row.get("location_x")
    return None


def pitch_third(x: Any) -> str | None:
    if pd.isna(x):
        return None
    if x < STATSBOMB_PITCH_LENGTH / 3:
        return "defensive third"
    if x < 2 * STATSBOMB_PITCH_LENGTH / 3:
        return "middle third"
    return "attacking third"


def pitch_lane(y: Any) -> str | None:
    if pd.isna(y):
        return None
    if y < STATSBOMB_PITCH_WIDTH / 5 or y > 4 * STATSBOMB_PITCH_WIDTH / 5:
        return "wing"
    if y < 2 * STATSBOMB_PITCH_WIDTH / 5 or y > 3 * STATSBOMB_PITCH_WIDTH / 5:
        return "half-space"
    return "central"


def distance_to_goal(row: pd.Series) -> float | None:
    x = row.get("attacking_x")
    y = row.get("location_y")
    if pd.isna(x) or pd.isna(y):
        return None
    return math.hypot(STATSBOMB_PITCH_LENGTH - x, STATSBOMB_PITCH_WIDTH / 2 - y)


def time_bucket(row: pd.Series) -> str | None:
    period = row.get("period")
    minute = row.get("minute")
    if pd.isna(period) or pd.isna(minute):
        return None
    if int(period) >= 3:
        return "ET"
    minute = int(minute)
    if minute <= 15:
        return "0-15"
    if minute <= 30:
        return "16-30"
    if minute <= 45:
        return "31-45+"
    if minute <= 60:
        return "46-60"
    if minute <= 75:
        return "61-75"
    return "76-90+"


def game_state(score_diff: Any) -> str | None:
    if pd.isna(score_diff):
        return None
    if score_diff > 0:
        return "leading"
    if score_diff < 0:
        return "trailing"
    return "drawing"


def stage_category(stage: Any) -> str | None:
    mapping = {
        "Group Stage": "Group",
        "Round of 32": "R32",
        "Round of 16": "R16",
        "Quarter-finals": "Quarter",
        "Semi-finals": "Semi",
        "3rd Place Final": "3rd",
        "Final": "Final",
    }
    if pd.isna(stage):
        return None
    return mapping.get(str(stage), str(stage))


def card_category(card_type: Any) -> str | None:
    mapping = {
        "No Card": "no card",
        "Yellow Card": "yellow",
        "Second Yellow": "second yellow",
        "Red Card": "red",
    }
    if pd.isna(card_type):
        return None
    return mapping.get(str(card_type), str(card_type).lower())


def add_phase2_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()
    features["attacking_x"] = features.apply(attacking_x, axis=1)
    features["pitch_third"] = features["attacking_x"].apply(pitch_third)
    features["pitch_lane"] = features["location_y"].apply(pitch_lane)
    features["distance_to_goal"] = features.apply(distance_to_goal, axis=1).round(3)
    features["time_bucket"] = features.apply(time_bucket, axis=1)
    features["game_state"] = features["score_diff"].apply(game_state)
    features["leading"] = (features["game_state"] == "leading").astype(int)
    features["drawing"] = (features["game_state"] == "drawing").astype(int)
    features["trailing"] = (features["game_state"] == "trailing").astype(int)
    features["goal_difference"] = features["score_diff"]
    features["stage_category"] = features["stage"].apply(stage_category)
    features["card_category"] = features["card_type"].apply(card_category)
    features["referee_name"] = features["referee"]
    return features


def write_csv_with_optional_parquet(df: pd.DataFrame, output_dir: Path, stem: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}.csv"
    parquet_path = output_dir / f"{stem}.parquet"
    df.to_csv(csv_path, index=False)
    parquet_error = None
    try:
        df.to_parquet(parquet_path, index=False)
    except ImportError as exc:
        parquet_error = str(exc).splitlines()[0]
        parquet_path = None
    return {
        "output_csv": str(csv_path),
        "output_parquet": str(parquet_path) if parquet_path else None,
        "parquet_error": parquet_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    df = build_dataset(args.data_root)
    summary_path = args.output_dir / "fouls_dataset_summary.json"
    phase2 = add_phase2_features(df)
    phase2_dir = args.output_dir / "phase2"

    phase1_outputs = write_csv_with_optional_parquet(df, args.output_dir, "fouls_dataset")
    phase2_outputs = write_csv_with_optional_parquet(phase2, phase2_dir, "fouls_features_phase2")

    summary = {
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()) if not df.empty else 0,
        "cards": df["card_type"].value_counts(dropna=False).to_dict() if not df.empty else {},
        "phase1_current": phase1_outputs,
        "phase2_features": {
            **phase2_outputs,
            "rows": int(len(phase2)),
            "columns": int(len(phase2.columns)),
            "feature_columns": [
                "attacking_x",
                "pitch_third",
                "pitch_lane",
                "distance_to_goal",
                "time_bucket",
                "game_state",
                "leading",
                "drawing",
                "trailing",
                "goal_difference",
                "stage_category",
                "card_category",
                "referee_name",
                "referee_country",
            ],
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
