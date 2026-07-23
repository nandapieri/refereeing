#!/usr/bin/env python3
"""Explore StatsBomb 360 context for foul events."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("/Users/fernanda/Projetos/world-cup/data")
DEFAULT_FOULS = PROJECT_ROOT / "outputs" / "refereeing" / "phase2" / "fouls_features_phase2.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase4_360"
PITCH_LENGTH = 120.0


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def latest_360_files(data_root: Path) -> list[Path]:
    match_root = data_root / "raw" / "statsbomb" / "world_cup_2026" / "matches"
    files: list[Path] = []
    for match_dir in sorted(p for p in match_root.iterdir() if p.is_dir()):
        versions = sorted(
            (p for p in match_dir.iterdir() if p.is_dir() and p.name.startswith("v")),
            key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else -1,
        )
        if versions and (versions[-1] / "360_frames.json").exists():
            files.append(versions[-1] / "360_frames.json")
    return files


def polygon_area(points: list[float] | None) -> float | None:
    if not points or len(points) < 6:
        return None
    coords = list(zip(points[::2], points[1::2]))
    if coords[0] == coords[-1]:
        coords = coords[:-1]
    area = 0.0
    for i, (x1, y1) in enumerate(coords):
        x2, y2 = coords[(i + 1) % len(coords)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def flipped_x(x: float, is_away_team: bool) -> float:
    return PITCH_LENGTH - x if is_away_team else x


def count_near(players: list[dict[str, Any]], origin: tuple[float, float], radius: float, teammate: bool | None = None) -> int:
    total = 0
    for player in players:
        if teammate is not None and bool(player.get("teammate")) != teammate:
            continue
        location = player.get("location") or []
        if len(location) >= 2 and dist(origin, (location[0], location[1])) <= radius:
            total += 1
    return total


def nearest_distance(
    players: list[dict[str, Any]], origin: tuple[float, float], teammate: bool | None = None
) -> float | None:
    distances = []
    for player in players:
        if player.get("actor"):
            continue
        if teammate is not None and bool(player.get("teammate")) != teammate:
            continue
        location = player.get("location") or []
        if len(location) >= 2:
            distances.append(dist(origin, (location[0], location[1])))
    return round(min(distances), 3) if distances else None


def players_ahead(
    players: list[dict[str, Any]], foul_x: float, is_away_team: bool, teammate: bool | None = None
) -> int:
    total = 0
    foul_attacking_x = flipped_x(foul_x, is_away_team)
    for player in players:
        if teammate is not None and bool(player.get("teammate")) != teammate:
            continue
        location = player.get("location") or []
        if len(location) < 2:
            continue
        player_attacking_x = flipped_x(location[0], is_away_team)
        if player_attacking_x > foul_attacking_x:
            total += 1
    return total


def flatten_360(record: dict[str, Any], foul: pd.Series) -> dict[str, Any]:
    players = record.get("freeze_frame") or []
    origin = (float(foul["location_x"]), float(foul["location_y"]))
    is_away_team = foul.get("team") == foul.get("away_team")
    visible_area = polygon_area(record.get("visible_area"))
    visible_players = len(players)
    opponents = sum(1 for player in players if not player.get("teammate"))
    teammates = sum(1 for player in players if player.get("teammate"))
    keepers = sum(1 for player in players if player.get("keeper"))

    return {
        "event_id": record.get("event_uuid"),
        "has_360": 1,
        "visible_area_area": round(visible_area, 3) if visible_area is not None else None,
        "visible_players": visible_players,
        "visible_teammates": teammates,
        "visible_opponents": opponents,
        "visible_keepers": keepers,
        "visible_density": round(visible_players / visible_area, 5) if visible_area else None,
        "players_within_5": count_near(players, origin, 5),
        "players_within_10": count_near(players, origin, 10),
        "players_within_15": count_near(players, origin, 15),
        "teammates_within_10": count_near(players, origin, 10, teammate=True),
        "opponents_within_10": count_near(players, origin, 10, teammate=False),
        "nearest_visible_player_distance": nearest_distance(players, origin),
        "nearest_visible_teammate_distance": nearest_distance(players, origin, teammate=True),
        "nearest_visible_opponent_distance": nearest_distance(players, origin, teammate=False),
        "statsbomb_distance_to_nearest_defender": record.get("distance_to_nearest_defender"),
        "statsbomb_defenders_goal_side": record.get("num_defenders_on_goal_side_of_actor"),
        "players_ahead": players_ahead(players, float(foul["location_x"]), is_away_team),
        "teammates_ahead": players_ahead(players, float(foul["location_x"]), is_away_team, teammate=True),
        "opponents_ahead": players_ahead(players, float(foul["location_x"]), is_away_team, teammate=False),
        "line_breaking_pass": record.get("line_breaking_pass"),
        "line_broken": int(bool(record.get("line_breaking_pass"))),
        "last_defender_context": int((record.get("num_defenders_on_goal_side_of_actor") or 0) <= 1),
        "free_space_10": int(count_near(players, origin, 10, teammate=False) == 0),
        "visible_player_counts": json.dumps(record.get("visible_player_counts"), ensure_ascii=False, sort_keys=True),
        "distances_from_edge_of_visible_area": json.dumps(
            record.get("distances_from_edge_of_visible_area"), ensure_ascii=False, sort_keys=True
        ),
    }


def load_matching_360(data_root: Path, fouls: pd.DataFrame) -> pd.DataFrame:
    foul_ids = set(fouls["event_id"])
    foul_by_id = fouls.set_index("event_id", drop=False)
    rows = []
    for path in latest_360_files(data_root):
        match_id = int(path.parents[1].name)
        match_fouls = fouls[fouls["match_id"] == match_id]
        if match_fouls.empty:
            continue
        for record in load_json(path):
            event_id = record.get("event_uuid")
            if event_id in foul_ids:
                rows.append(flatten_360(record, foul_by_id.loc[event_id]))
    return pd.DataFrame(rows)


def summarize_group(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return (
        df.groupby(cols, dropna=False)
        .agg(
            fouls=("foul_id", "count"),
            fouls_with_360=("has_360", "sum"),
            cards=("card", "sum"),
            reds=("red", "sum"),
            avg_visible_players=("visible_players", "mean"),
            avg_players_within_10=("players_within_10", "mean"),
            avg_opponents_within_10=("opponents_within_10", "mean"),
            avg_nearest_opponent_distance=("nearest_visible_opponent_distance", "mean"),
            avg_statsbomb_nearest_defender=("statsbomb_distance_to_nearest_defender", "mean"),
            avg_visible_density=("visible_density", "mean"),
            free_space_10_rate=("free_space_10", "mean"),
            last_defender_context_rate=("last_defender_context", "mean"),
        )
        .round(4)
        .reset_index()
    )


def build_exploration(fouls_path: Path, data_root: Path, output_dir: Path) -> dict[str, Any]:
    fouls = pd.read_csv(fouls_path)
    frames = load_matching_360(data_root, fouls)
    enriched = fouls.merge(frames, on="event_id", how="left")
    enriched["has_360"] = enriched["has_360"].fillna(0).astype(int)

    output_dir.mkdir(parents=True, exist_ok=True)
    enriched_path = output_dir / "fouls_360_features.csv"
    enriched.to_csv(enriched_path, index=False)

    tables = {
        "360_by_card_category": summarize_group(enriched, ["card_category"]),
        "360_by_zone": summarize_group(enriched, ["pitch_third", "pitch_lane"]),
        "360_by_stage": summarize_group(enriched, ["stage_category"]),
        "360_by_referee": summarize_group(enriched, ["referee_name", "referee_country"]),
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)

    red_rows = enriched[enriched["red"] == 1].sort_values(
        ["statsbomb_defenders_goal_side", "nearest_visible_opponent_distance"], na_position="last"
    )
    red_rows[
        [
            "foul_id",
            "match_id",
            "team",
            "minute",
            "card_category",
            "pitch_third",
            "pitch_lane",
            "players_within_10",
            "opponents_within_10",
            "nearest_visible_opponent_distance",
            "statsbomb_distance_to_nearest_defender",
            "statsbomb_defenders_goal_side",
            "last_defender_context",
            "free_space_10",
        ]
    ].to_csv(output_dir / "red_card_360_context.csv", index=False)

    summary = {
        "input_fouls": str(fouls_path),
        "output_dir": str(output_dir),
        "fouls": int(len(enriched)),
        "fouls_with_360": int(enriched["has_360"].sum()),
        "fouls_without_360": int((enriched["has_360"] == 0).sum()),
        "coverage": round(float(enriched["has_360"].mean()), 4),
        "available_360_fields": [
            "visible_area",
            "freeze_frame",
            "line_breaking_pass",
            "num_defenders_on_goal_side_of_actor",
            "distance_to_nearest_defender",
            "ball_receipt_in_space",
            "ball_receipt_exceeds_distance",
            "visible_player_counts",
            "distances_from_edge_of_visible_area",
        ],
        "derived_features": [
            "visible_players",
            "visible_teammates",
            "visible_opponents",
            "visible_density",
            "players_within_5",
            "players_within_10",
            "players_within_15",
            "opponents_within_10",
            "nearest_visible_opponent_distance",
            "players_ahead",
            "opponents_ahead",
            "line_broken",
            "last_defender_context",
            "free_space_10",
        ],
        "limitations": [
            "360 freeze frames approximate the broadcast-visible area, not the referee's exact field of view.",
            "Teammate/opponent labels are relative to the event actor. For foul events, this is treated as the committing player context.",
            "Line-broken and last-defender features are proxies; they need video review before article-level claims.",
        ],
        "tables": {name: str(output_dir / f"{name}.csv") for name in tables},
    }
    (output_dir / "360_exploration_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(summary, output_dir / "360_exploration_report.md")
    return summary


def write_report(summary: dict[str, Any], path: Path) -> None:
    report = f"""# Phase 4 360 Exploration

## Coverage

- Fouls: {summary["fouls"]}
- Fouls with 360: {summary["fouls_with_360"]}
- Fouls without 360: {summary["fouls_without_360"]}
- Coverage: {summary["coverage"] * 100:.1f}%

## What We Can Extract

- Number of visible players and visible density.
- Number of players near the foul location.
- Distance to the nearest visible opponent.
- StatsBomb's nearest defender distance.
- StatsBomb's defenders on the goal side of the actor.
- Proxy flags for line broken, last-defender context, and free space.

## Limits

- 360 data is not the referee's literal field of view.
- Teammate/opponent labels are relative to the event actor.
- Last defender, line broken, and free space are analytical proxies that should be checked against video before strong claims.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fouls", type=Path, default=DEFAULT_FOULS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = build_exploration(args.fouls, args.data_root, args.output_dir)
    print(json.dumps({k: summary[k] for k in ["fouls", "fouls_with_360", "fouls_without_360", "coverage"]}, indent=2))
    print(f"Wrote 360 exploration outputs to {summary['output_dir']}")


if __name__ == "__main__":
    main()
