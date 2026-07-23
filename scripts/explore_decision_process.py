#!/usr/bin/env python3
"""Explore interaction rules behind foul card decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "refereeing" / "phase4_360" / "fouls_360_features.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase5_1_decision_process"
MIN_SAMPLE = 30


Rule = tuple[str, Callable[[pd.DataFrame], pd.Series]]


def rate_summary(df: pd.DataFrame, mask: pd.Series, label: str, baseline_mask: pd.Series | None = None) -> dict:
    sample = df[mask].copy()
    baseline = df[baseline_mask].copy() if baseline_mask is not None else df
    fouls = len(sample)
    cards = int(sample["card"].sum()) if fouls else 0
    baseline_rate = float(baseline["card"].mean()) if len(baseline) else 0.0
    card_rate = cards / fouls if fouls else 0.0
    return {
        "rule": label,
        "fouls": fouls,
        "cards": cards,
        "card_rate": round(card_rate, 4),
        "baseline_fouls": int(len(baseline)),
        "baseline_card_rate": round(baseline_rate, 4),
        "lift": round(card_rate - baseline_rate, 4),
        "relative_lift": round((card_rate / baseline_rate) - 1, 4) if baseline_rate else None,
        "sample_flag": "small sample" if fouls < MIN_SAMPLE else "ok",
        "status": status(card_rate - baseline_rate, fouls),
    }


def status(lift: float, fouls: int) -> str:
    if fouls < MIN_SAMPLE:
        return "needs more data"
    if lift >= 0.03:
        return "supported by exploration"
    if lift >= 0.015:
        return "needs investigation"
    if lift <= -0.015:
        return "not supported by this exploration"
    return "inconclusive"


def build_rules(df: pd.DataFrame) -> list[Rule]:
    low_space = df["players_within_10"].ge(df["players_within_10"].median())
    few_defenders = df["statsbomb_defenders_goal_side"].le(1)
    return [
        ("late + counterpress", lambda d: d["time_bucket"].isin(["76-90+", "ET"]) & d["counterpress"].eq(True)),
        ("trailing + counterpress", lambda d: d["game_state"].eq("trailing") & d["counterpress"].eq(True)),
        ("low space + few defenders goal side", lambda d: low_space & few_defenders),
        ("central + line broken", lambda d: d["pitch_lane"].eq("central") & d["line_broken"].eq(1)),
    ]


def counterpress_contexts(df: pd.DataFrame) -> pd.DataFrame:
    contexts = [
        ("all counterpress", df["counterpress"].eq(True), None),
        ("counterpress while trailing", df["counterpress"].eq(True) & df["game_state"].eq("trailing"), df["game_state"].eq("trailing")),
        ("counterpress after 75", df["counterpress"].eq(True) & df["time_bucket"].isin(["76-90+", "ET"]), df["time_bucket"].isin(["76-90+", "ET"])),
        ("counterpress in middle third", df["counterpress"].eq(True) & df["pitch_third"].eq("middle third"), df["pitch_third"].eq("middle third")),
        ("counterpress in attacking third", df["counterpress"].eq(True) & df["pitch_third"].eq("attacking third"), df["pitch_third"].eq("attacking third")),
        ("counterpress + central", df["counterpress"].eq(True) & df["pitch_lane"].eq("central"), df["pitch_lane"].eq("central")),
    ]
    return pd.DataFrame([rate_summary(df, mask, label, baseline) for label, mask, baseline in contexts])


def question_rules(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([rate_summary(df, rule(df), label) for label, rule in build_rules(df)])


def interaction_grid(df: pd.DataFrame) -> pd.DataFrame:
    features = {
        "late": df["time_bucket"].isin(["76-90+", "ET"]),
        "trailing": df["game_state"].eq("trailing"),
        "middle_third": df["pitch_third"].eq("middle third"),
        "central": df["pitch_lane"].eq("central"),
        "counterpress": df["counterpress"].eq(True),
        "low_space": df["players_within_10"].ge(df["players_within_10"].median()),
        "few_defenders_goal_side": df["statsbomb_defenders_goal_side"].le(1),
        "free_space": df["free_space_10"].eq(1),
        "line_broken": df["line_broken"].eq(1),
    }
    rows = []
    names = list(features)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            label = f"{first} + {second}"
            rows.append(rate_summary(df, features[first] & features[second], label))
    table = pd.DataFrame(rows)
    return table.sort_values(["status", "lift", "fouls"], ascending=[True, False, False])


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    display = df.copy()
    for column in display.columns:
        display[column] = display[column].map(lambda value: "" if pd.isna(value) else str(value))
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.to_numpy(dtype=str)]
    return "\n".join([header, separator] + rows)


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_report(output_path: Path, df: pd.DataFrame, questions: pd.DataFrame, contexts: pd.DataFrame, grid: pd.DataFrame) -> None:
    q = {row["rule"]: row for row in questions.to_dict(orient="records")}
    lines = [
        "# Phase 5.1 Decision Process Exploration",
        "",
        "This phase looks for simple interaction rules. It does not predict cards and does not use machine learning.",
        "",
        "## Baseline",
        "",
        f"- Fouls: {len(df)}",
        f"- Cards: {int(df['card'].sum())}",
        f"- Card rate: {fmt_pct(float(df['card'].mean()))}",
        "",
        "## Question 0: Does Counterpress Still Matter In Context?",
        "",
        markdown_table(contexts),
        "",
        "## Question 1: Late Fouls + Counterpress",
        "",
        f"Status: {q['late + counterpress']['status']}. Card rate is {fmt_pct(q['late + counterpress']['card_rate'])}, lift {fmt_pct(q['late + counterpress']['lift'])}.",
        "",
        "## Question 2: Team Trailing + Counterpress",
        "",
        f"Status: {q['trailing + counterpress']['status']}. Card rate is {fmt_pct(q['trailing + counterpress']['card_rate'])}, lift {fmt_pct(q['trailing + counterpress']['lift'])}.",
        "",
        "## Question 3: Low Space + Few Defenders",
        "",
        f"Status: {q['low space + few defenders goal side']['status']}. Card rate is {fmt_pct(q['low space + few defenders goal side']['card_rate'])}, lift {fmt_pct(q['low space + few defenders goal side']['lift'])}.",
        "",
        "## Question 4: Central + Line Broken",
        "",
        f"Status: {q['central + line broken']['status']}. Card rate is {fmt_pct(q['central + line broken']['card_rate'])}, lift {fmt_pct(q['central + line broken']['lift'])}.",
        "",
        "## Main Rule Checks",
        "",
        markdown_table(questions),
        "",
        "## Top Interaction Candidates",
        "",
        markdown_table(grid[grid["fouls"] >= MIN_SAMPLE].sort_values(["lift", "fouls"], ascending=[False, False]).head(15)),
        "",
        "## Low Or Negative Interaction Candidates",
        "",
        markdown_table(grid[grid["fouls"] >= MIN_SAMPLE].sort_values(["lift", "fouls"], ascending=[True, False]).head(15)),
        "",
        "## Notes",
        "",
        f"- Rules with fewer than {MIN_SAMPLE} fouls are marked as needing more data.",
        "- `low space` is defined as `players_within_10` at or above the median.",
        "- `few defenders goal side` is defined as `statsbomb_defenders_goal_side <= 1`.",
        "- 360-derived interaction rules only apply where 360 is available.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_decision_process(input_path: Path, output_dir: Path) -> dict:
    df = pd.read_csv(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    questions = question_rules(df)
    contexts = counterpress_contexts(df)
    grid = interaction_grid(df)

    questions.to_csv(output_dir / "question_rules.csv", index=False)
    contexts.to_csv(output_dir / "counterpress_contexts.csv", index=False)
    grid.to_csv(output_dir / "interaction_grid.csv", index=False)
    report_path = output_dir / "decision_process_report.md"
    write_report(report_path, df, questions, contexts, grid)

    summary = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "baseline_card_rate": round(float(df["card"].mean()), 4),
        "questions": questions.to_dict(orient="records"),
        "top_interactions": grid[grid["fouls"] >= MIN_SAMPLE]
        .sort_values(["lift", "fouls"], ascending=[False, False])
        .head(10)
        .to_dict(orient="records"),
    }
    (output_dir / "decision_process_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = build_decision_process(args.input, args.output_dir)
    print(json.dumps({"report": summary["report"], "baseline_card_rate": summary["baseline_card_rate"]}, indent=2))


if __name__ == "__main__":
    main()
