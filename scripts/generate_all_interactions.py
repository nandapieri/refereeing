#!/usr/bin/env python3
"""Generate all pairwise binary interactions for card-rate exploration."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Callable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "refereeing" / "phase4_360" / "fouls_360_features.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase5_2_all_interactions"
MIN_SAMPLE = 30

FlagRule = tuple[str, Callable[[pd.DataFrame], pd.Series], str]


def flag_rules(df: pd.DataFrame) -> list[FlagRule]:
    players_median = df["players_within_10"].median()
    opponents_median = df["opponents_within_10"].median()
    density_median = df["visible_density"].median()
    distance_median = df["distance_to_goal"].median()
    return [
        ("late", lambda d: d["time_bucket"].isin(["76-90+", "ET"]), "time_bucket in 76-90+ or ET"),
        ("very_late", lambda d: d["minute"].ge(85), "minute >= 85"),
        ("central", lambda d: d["pitch_lane"].eq("central"), "pitch_lane == central"),
        ("half_space", lambda d: d["pitch_lane"].eq("half-space"), "pitch_lane == half-space"),
        ("middle_third", lambda d: d["pitch_third"].eq("middle third"), "pitch_third == middle third"),
        ("attacking_third", lambda d: d["pitch_third"].eq("attacking third"), "pitch_third == attacking third"),
        ("counterpress", lambda d: d["counterpress"].eq(True), "counterpress == true"),
        ("pressure", lambda d: d["under_pressure"].eq(True), "under_pressure == true"),
        ("advantage", lambda d: d["advantage"].eq(True), "advantage == true"),
        ("trailing", lambda d: d["game_state"].eq("trailing"), "game_state == trailing"),
        ("drawing", lambda d: d["game_state"].eq("drawing"), "game_state == drawing"),
        ("leading", lambda d: d["game_state"].eq("leading"), "game_state == leading"),
        (
            "few_defenders_goal_side",
            lambda d: d["statsbomb_defenders_goal_side"].le(1),
            "statsbomb_defenders_goal_side <= 1",
        ),
        ("low_space", lambda d: d["players_within_10"].ge(players_median), "players_within_10 >= median"),
        (
            "low_opponent_space",
            lambda d: d["opponents_within_10"].ge(opponents_median),
            "opponents_within_10 >= median",
        ),
        ("high_density", lambda d: d["visible_density"].ge(density_median), "visible_density >= median"),
        ("free_space", lambda d: d["free_space_10"].eq(1), "free_space_10 == 1"),
        ("last_defender", lambda d: d["last_defender_context"].eq(1), "last_defender_context == 1"),
        ("far_from_goal", lambda d: d["distance_to_goal"].ge(distance_median), "distance_to_goal >= median"),
    ]


def card_rate(df: pd.DataFrame, mask: pd.Series) -> tuple[int, int, float]:
    sample = df[mask.fillna(False)]
    fouls = len(sample)
    cards = int(sample["card"].sum()) if fouls else 0
    return fouls, cards, cards / fouls if fouls else 0.0


def status(lift: float, incremental_lift: float, fouls: int) -> str:
    if fouls < MIN_SAMPLE:
        return "needs more data"
    if lift >= 0.03 and incremental_lift >= 0.015:
        return "interaction adds signal"
    if lift >= 0.03:
        return "high-risk combination"
    if lift <= -0.015:
        return "lower-risk combination"
    return "inconclusive"


def build_flags(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    flag_defs = flag_rules(df)
    flags = pd.DataFrame(index=df.index)
    rows = []
    baseline = float(df["card"].mean())
    for name, rule, definition in flag_defs:
        mask = rule(df).fillna(False).astype(bool)
        flags[name] = mask
        fouls, cards, rate = card_rate(df, mask)
        rows.append(
            {
                "flag": name,
                "definition": definition,
                "fouls": fouls,
                "cards": cards,
                "card_rate": round(rate, 4),
                "baseline_card_rate": round(baseline, 4),
                "lift": round(rate - baseline, 4),
                "sample_flag": "small sample" if fouls < MIN_SAMPLE else "ok",
            }
        )
    return flags, pd.DataFrame(rows).sort_values(["lift", "fouls"], ascending=[False, False])


def all_pairwise_interactions(df: pd.DataFrame, flags: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:
    baseline = float(df["card"].mean())
    single_rates = single.set_index("flag")["card_rate"].to_dict()
    single_fouls = single.set_index("flag")["fouls"].to_dict()
    rows = []
    for a, b in itertools.combinations(flags.columns, 2):
        mask_a = flags[a]
        mask_b = flags[b]
        mask_ab = mask_a & mask_b
        fouls, cards, rate_ab = card_rate(df, mask_ab)
        rate_a = float(single_rates[a])
        rate_b = float(single_rates[b])
        best_single = max(rate_a, rate_b)
        rows.append(
            {
                "A": a,
                "B": b,
                "rule": f"{a} + {b}",
                "fouls_A": int(single_fouls[a]),
                "card_rate_A": round(rate_a, 4),
                "fouls_B": int(single_fouls[b]),
                "card_rate_B": round(rate_b, 4),
                "fouls_AB": fouls,
                "cards_AB": cards,
                "card_rate_AB": round(rate_ab, 4),
                "baseline_card_rate": round(baseline, 4),
                "lift_vs_baseline": round(rate_ab - baseline, 4),
                "best_single_card_rate": round(best_single, 4),
                "incremental_lift_vs_best_single": round(rate_ab - best_single, 4),
                "incremental_lift_vs_A": round(rate_ab - rate_a, 4),
                "incremental_lift_vs_B": round(rate_ab - rate_b, 4),
                "sample_flag": "small sample" if fouls < MIN_SAMPLE else "ok",
                "status": status(rate_ab - baseline, rate_ab - best_single, fouls),
            }
        )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    display = df.copy()
    for col in display.columns:
        display[col] = display[col].map(lambda value: "" if pd.isna(value) else str(value))
    header = "| " + " | ".join(display.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.to_numpy(dtype=str)]
    return "\n".join([header, sep] + rows)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_report(path: Path, df: pd.DataFrame, single: pd.DataFrame, interactions: pd.DataFrame) -> None:
    valid = interactions[interactions["fouls_AB"] >= MIN_SAMPLE].copy()
    top_lift = valid.sort_values(["lift_vs_baseline", "fouls_AB"], ascending=[False, False]).head(25)
    top_increment = valid.sort_values(
        ["incremental_lift_vs_best_single", "lift_vs_baseline", "fouls_AB"], ascending=[False, False, False]
    ).head(25)
    high_sample = valid.sort_values(["fouls_AB", "lift_vs_baseline"], ascending=[False, False]).head(25)
    negative = valid.sort_values(["lift_vs_baseline", "fouls_AB"], ascending=[True, False]).head(25)

    lines = [
        "# Phase 5.2 All Pairwise Interactions",
        "",
        "This phase generates every pairwise interaction from the selected binary flags.",
        "",
        "## Baseline",
        "",
        f"- Fouls: {len(df)}",
        f"- Cards: {int(df['card'].sum())}",
        f"- Card rate: {pct(float(df['card'].mean()))}",
        f"- Binary flags: {len(single)}",
        f"- Pairwise interactions: {len(interactions)}",
        "",
        "## Single Flags",
        "",
        markdown_table(single),
        "",
        "## Top Interactions By Lift",
        "",
        markdown_table(top_lift),
        "",
        "## Top Interactions By Incremental Lift",
        "",
        "This table asks whether `A+B` adds signal beyond the stronger single flag.",
        "",
        markdown_table(top_increment),
        "",
        "## Largest Samples",
        "",
        markdown_table(high_sample),
        "",
        "## Lowest Lift Interactions",
        "",
        markdown_table(negative),
        "",
        "## Notes",
        "",
        f"- Interactions with fewer than {MIN_SAMPLE} fouls are kept in the CSV but excluded from the report rankings.",
        "- `incremental_lift_vs_best_single = P(card | A+B) - max(P(card | A), P(card | B))`.",
        "- Several 360 flags depend on freeze-frame availability, so missing 360 values evaluate to false for interaction generation.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_interactions(input_path: Path, output_dir: Path) -> dict:
    df = pd.read_csv(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    flags, single = build_flags(df)
    interactions = all_pairwise_interactions(df, flags, single)
    ranked = interactions.sort_values(["lift_vs_baseline", "fouls_AB"], ascending=[False, False])
    incremental = interactions.sort_values(
        ["incremental_lift_vs_best_single", "lift_vs_baseline", "fouls_AB"], ascending=[False, False, False]
    )

    single.to_csv(output_dir / "single_flags.csv", index=False)
    flags.to_csv(output_dir / "binary_flags_matrix.csv", index=False)
    interactions.to_csv(output_dir / "all_pairwise_interactions.csv", index=False)
    ranked.to_csv(output_dir / "interactions_ranked_by_lift.csv", index=False)
    incremental.to_csv(output_dir / "interactions_ranked_by_incremental_lift.csv", index=False)
    report_path = output_dir / "all_interactions_report.md"
    write_report(report_path, df, single, interactions)

    valid = interactions[interactions["fouls_AB"] >= MIN_SAMPLE]
    summary = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "fouls": int(len(df)),
        "cards": int(df["card"].sum()),
        "baseline_card_rate": round(float(df["card"].mean()), 4),
        "binary_flags": int(len(single)),
        "pairwise_interactions": int(len(interactions)),
        "valid_pairwise_interactions_min_sample": int(len(valid)),
        "top_by_lift": valid.sort_values(["lift_vs_baseline", "fouls_AB"], ascending=[False, False])
        .head(15)
        .to_dict(orient="records"),
        "top_by_incremental_lift": valid.sort_values(
            ["incremental_lift_vs_best_single", "lift_vs_baseline", "fouls_AB"], ascending=[False, False, False]
        )
        .head(15)
        .to_dict(orient="records"),
    }
    (output_dir / "all_interactions_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    summary = build_interactions(args.input, args.output_dir)
    print(
        json.dumps(
            {
                "binary_flags": summary["binary_flags"],
                "pairwise_interactions": summary["pairwise_interactions"],
                "valid_pairwise_interactions_min_sample": summary["valid_pairwise_interactions_min_sample"],
                "report": summary["report"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
