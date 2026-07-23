#!/usr/bin/env python3
"""Explore the World Cup 2026 foul feature dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "refereeing" / "phase2" / "fouls_features_phase2.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase3"
KNOCKOUT_STAGES = {"R32", "R16", "Quarter", "Semi", "3rd", "Final"}


def pct(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator).fillna(0).round(4)


def summarize_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    grouped = (
        df.groupby(group_cols, dropna=False)
        .agg(
            fouls=("foul_id", "count"),
            cards=("card", "sum"),
            yellows=("yellow", "sum"),
            second_yellows=("second_yellow", "sum"),
            reds=("red", "sum"),
            advantages=("advantage", "sum"),
        )
        .reset_index()
    )
    grouped["card_rate"] = pct(grouped["cards"], grouped["fouls"])
    grouped["red_rate"] = pct(grouped["reds"], grouped["fouls"])
    grouped["advantage_rate"] = pct(grouped["advantages"], grouped["fouls"])
    return grouped.sort_values(["cards", "fouls"], ascending=[False, False])


def minute_summary(df: pd.DataFrame) -> pd.DataFrame:
    minute_df = summarize_group(df, ["minute"])
    return minute_df.sort_values("minute").reset_index(drop=True)


def stage_comparison(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["competition_phase"] = data["stage_category"].where(
        data["stage_category"] == "Group", "Knockout"
    )
    comparison = summarize_group(data, ["competition_phase"])
    order = pd.CategoricalDtype(["Group", "Knockout"], ordered=True)
    comparison["competition_phase"] = comparison["competition_phase"].astype(order)
    return comparison.sort_values("competition_phase").reset_index(drop=True)


def top_card_locations(df: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_group(df, ["pitch_third", "pitch_lane"])
    return summary.sort_values(["cards", "card_rate", "fouls"], ascending=[False, False, False])


def red_zones(df: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_group(df, ["pitch_third", "pitch_lane"])
    return summary.sort_values(["reds", "red_rate", "cards"], ascending=[False, False, False])


def core_metrics(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "fouls": int(len(df)),
        "matches": int(df["match_id"].nunique()),
        "cards": int(df["card"].sum()),
        "yellow_cards": int(df["yellow"].sum()),
        "second_yellow_cards": int(df["second_yellow"].sum()),
        "red_cards": int(df["red"].sum()),
        "no_card_fouls": int(df["no_card"].sum()),
        "advantages": int(df["advantage"].sum()),
        "card_rate": round(float(df["card"].mean()), 4),
        "advantage_rate": round(float(df["advantage"].mean()), 4),
    }


def write_table(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def build_exploration(input_path: Path, output_dir: Path) -> dict[str, Any]:
    df = pd.read_csv(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "cards_by_stage": summarize_group(df, ["stage_category"]),
        "cards_by_referee": summarize_group(df, ["referee_name", "referee_country"]),
        "cards_by_zone": summarize_group(df, ["pitch_third", "pitch_lane"]),
        "cards_by_minute": minute_summary(df),
        "top_card_locations": top_card_locations(df),
        "referee_advantage_rates": summarize_group(df, ["referee_name", "referee_country"]).sort_values(
            ["advantage_rate", "advantages", "fouls"], ascending=[False, False, False]
        ),
        "red_zones": red_zones(df),
        "bad_behaviour_group_vs_knockout": stage_comparison(df),
    }

    for name, table in tables.items():
        write_table(table, output_dir / f"{name}.csv")

    metrics = core_metrics(df)
    summary = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "metrics": metrics,
        "questions": {
            "where_do_more_cards_happen": tables["top_card_locations"].head(10).to_dict(orient="records"),
            "which_referees_give_more_advantage": tables["referee_advantage_rates"]
            .head(10)
            .to_dict(orient="records"),
            "which_zones_concentrate_reds": tables["red_zones"].head(10).to_dict(orient="records"),
            "does_bad_behaviour_increase_in_knockout": tables["bad_behaviour_group_vs_knockout"].to_dict(
                orient="records"
            ),
        },
        "tables": {name: str(output_dir / f"{name}.csv") for name in tables},
    }
    (output_dir / "exploration_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown_report(summary, output_dir / "exploration_report.md")
    return summary


def fmt_rate(value: Any) -> str:
    return f"{float(value) * 100:.1f}%"


def write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    metrics = summary["metrics"]
    questions = summary["questions"]
    top_location = questions["where_do_more_cards_happen"][0]
    top_advantage_referee = questions["which_referees_give_more_advantage"][0]
    top_red_zone = questions["which_zones_concentrate_reds"][0]
    phase_comparison = {
        row["competition_phase"]: row for row in questions["does_bad_behaviour_increase_in_knockout"]
    }

    report = f"""# Phase 3 Exploration

## Basic Counts

- Fouls: {metrics["fouls"]}
- Cards: {metrics["cards"]} ({fmt_rate(metrics["card_rate"])} of fouls)
- Advantages: {metrics["advantages"]} ({fmt_rate(metrics["advantage_rate"])} of fouls)
- Yellow cards: {metrics["yellow_cards"]}
- Second yellow cards: {metrics["second_yellow_cards"]}
- Red cards: {metrics["red_cards"]}
- No-card fouls: {metrics["no_card_fouls"]}

## Initial Findings

- Most cards by zone: {top_location["pitch_third"]}, {top_location["pitch_lane"]} ({top_location["cards"]} cards from {top_location["fouls"]} fouls).
- Highest advantage rate by referee: {top_advantage_referee["referee_name"]} ({top_advantage_referee["referee_country"]}), {fmt_rate(top_advantage_referee["advantage_rate"])}.
- Highest red-card concentration: {top_red_zone["pitch_third"]}, {top_red_zone["pitch_lane"]} ({top_red_zone["reds"]} reds, {fmt_rate(top_red_zone["red_rate"])} red rate).
- Bad Behaviour, measured as card rate, is {fmt_rate(phase_comparison["Group"]["card_rate"])} in the group stage and {fmt_rate(phase_comparison["Knockout"]["card_rate"])} in knockout matches.

## Output Tables

- `cards_by_stage.csv`
- `cards_by_referee.csv`
- `cards_by_zone.csv`
- `cards_by_minute.csv`
- `top_card_locations.csv`
- `referee_advantage_rates.csv`
- `red_zones.csv`
- `bad_behaviour_group_vs_knockout.csv`
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = build_exploration(args.input, args.output_dir)
    print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))
    print(f"Wrote exploration tables to {summary['output_dir']}")


if __name__ == "__main__":
    main()
