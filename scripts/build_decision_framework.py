#!/usr/bin/env python3
"""Build the conceptual decision framework for foul-card modeling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "refereeing" / "phase4_360" / "fouls_360_features.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase5_4_decision_framework"


DECISION_MATRIX = [
    ("Time", "minute", True, "Known to the referee at the moment of the foul."),
    ("Time", "period", True, "Known match clock context."),
    ("Time", "time_bucket", True, "Derived from minute and period; available immediately."),
    ("Time", "late", True, "Derived from clock context."),
    ("Time", "extra_time", True, "Derived from period."),
    ("Match", "stage_category", True, "Known before and during the match."),
    ("Match", "knockout", True, "Derived from stage; known context."),
    ("Match", "referee_name", False, "Identifier, useful for descriptive analysis but not a decision cue for the referee."),
    ("Match", "referee_country", False, "Identifier/context, not a moment-of-foul decision cue."),
    ("Game State", "goal_difference", True, "Score state is known in real time."),
    ("Game State", "game_state", True, "Leading/drawing/trailing is known in real time."),
    ("Game State", "leading", True, "Derived from current score."),
    ("Game State", "drawing", True, "Derived from current score."),
    ("Game State", "trailing", True, "Derived from current score."),
    ("Spatial", "pitch_third", True, "Visible location of the foul."),
    ("Spatial", "pitch_lane", True, "Visible location of the foul."),
    ("Spatial", "central", True, "Derived from visible location."),
    ("Spatial", "attacking_third", True, "Derived from visible location and attacking direction."),
    ("Spatial", "middle_third", True, "Derived from visible location and attacking direction."),
    ("Spatial", "distance_to_goal", True, "Derived from visible location."),
    ("Tactical", "counterpress", True, "Immediate tactical context, likely visible to the referee."),
    ("Tactical", "under_pressure", True, "Immediate pressure context, likely visible."),
    ("Tactical", "play_pattern", True, "Immediate phase/context of play."),
    ("Tactical", "possession", False, "Event-data possession id, not directly used by referee."),
    ("Tactical", "possession_duration", False, "Not currently available as a reliable moment-of-foul feature."),
    ("Freeze Frame 360", "statsbomb_defenders_goal_side", True, "Proxy for visible defensive line context."),
    ("Freeze Frame 360", "statsbomb_distance_to_nearest_defender", True, "Proxy for nearest defender at the moment."),
    ("Freeze Frame 360", "players_within_10", True, "Visible local crowding proxy."),
    ("Freeze Frame 360", "opponents_within_10", True, "Visible local opposition pressure proxy."),
    ("Freeze Frame 360", "visible_density", True, "Visible density proxy."),
    ("Freeze Frame 360", "free_space_10", True, "Proxy for immediate space around the foul."),
    ("Freeze Frame 360", "line_broken", True, "Proxy; use cautiously and validate with video."),
    ("Freeze Frame 360", "last_defender_context", True, "Proxy; use cautiously and validate with video."),
    ("Foul Context", "advantage", True, "Referee's immediate decision context."),
    ("Foul Context", "foul_committed_type", True, "Nature of foul if encoded at the event moment."),
    ("Foul Context", "offensive", True, "Nature/context of foul."),
    ("Foul Context", "penalty", True, "Known at the decision moment if foul is in penalty context."),
    ("Outcome", "shot_after_foul", False, "Happens after the decision; leakage."),
    ("Outcome", "xg_after_foul", False, "Happens after the decision; leakage."),
    ("Outcome", "final_score", False, "Post-match outcome; leakage for decision modeling."),
    ("Outcome", "home_score_final", False, "Post-match outcome; leakage."),
    ("Outcome", "away_score_final", False, "Post-match outcome; leakage."),
]


def markdown_table(df: pd.DataFrame) -> str:
    display = df.copy()
    for col in display.columns:
        display[col] = display[col].map(lambda value: "" if pd.isna(value) else str(value))
    return "\n".join(
        [
            "| " + " | ".join(display.columns) + " |",
            "| " + " | ".join(["---"] * len(display.columns)) + " |",
            *["| " + " | ".join(row) + " |" for row in display.to_numpy(dtype=str)],
        ]
    )


def build_matrix() -> pd.DataFrame:
    rows = []
    for category, variable, include, reason in DECISION_MATRIX:
        rows.append(
            {
                "category": category,
                "variable": variable,
                "referee_knows_at_foul": "yes" if include else "no",
                "enter_model": "yes" if include else "no",
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def write_report(path: Path, df: pd.DataFrame, matrix: pd.DataFrame) -> None:
    card_counts = df["card_category"].value_counts().to_dict()
    model_vars = matrix[matrix["enter_model"] == "yes"]
    excluded = matrix[matrix["enter_model"] == "no"]
    lines = [
        "# Phase 5.4 Decision Framework",
        "",
        "Question: if I were a referee and only had information available at the moment of the foul, what factors would I consider?",
        "",
        "## Decision Context",
        "",
        "```text",
        "Decision Context",
        "|-- Match",
        "|-- Time",
        "|-- Game State",
        "|-- Tactical",
        "|-- Spatial",
        "|-- Freeze Frame",
        "`-- Foul Context",
        "```",
        "",
        "## Conceptual Model",
        "",
        "```text",
        "Decision Context",
        "        |",
        "        v",
        "Expected Probability of Card",
        "        |",
        "        v",
        "Observed Decision",
        "```",
        "",
        "## What The Referee Knows",
        "",
        markdown_table(matrix),
        "",
        "## Decision Matrix: Variables Eligible For Modeling",
        "",
        markdown_table(model_vars[["category", "variable", "enter_model", "reason"]]),
        "",
        "## Explicitly Excluded Variables",
        "",
        markdown_table(excluded[["category", "variable", "enter_model", "reason"]]),
        "",
        "## Target Definition",
        "",
        "The operational modeling target should be binary for now:",
        "",
        "- `card = 0`: no card",
        "- `card = 1`: yellow, second yellow, or red",
        "",
        "Keep the multiclass decision as a descriptive/future-study column:",
        "",
        "- `disciplinary_decision`: `no_card`, `yellow`, `second_yellow`, `red`",
        "",
        "In the current dataset this information is available as `card_category`; `disciplinary_decision` is the recommended modeling name for the same concept going forward.",
        "",
        "Current class counts:",
        "",
        f"- `no_card`: {card_counts.get('no card', 0)}",
        f"- `yellow`: {card_counts.get('yellow', 0)}",
        f"- `second_yellow`: {card_counts.get('second yellow', 0)}",
        f"- `red`: {card_counts.get('red', 0)}",
        "",
        "Reasoning: red and second-yellow decisions are too rare for a stable multiclass model at this stage. A binary card/no-card target preserves enough signal while keeping the pipeline ready for future disciplinary-decision studies.",
        "",
        "## Modeling Rule",
        "",
        "Only use variables that are known or reasonably visible at the moment of the foul. Do not use post-foul outcomes, final match outcome, or anything that would leak information from after the decision.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_framework(input_path: Path, output_dir: Path) -> dict:
    df = pd.read_csv(input_path)
    matrix = build_matrix()
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = output_dir / "decision_matrix.csv"
    report_path = output_dir / "decision_framework_report.md"
    summary_path = output_dir / "decision_framework_summary.json"

    matrix.to_csv(matrix_path, index=False)
    write_report(report_path, df, matrix)

    summary = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "decision_matrix": str(matrix_path),
        "rows": int(len(df)),
        "target": "card",
        "future_multiclass_column": "disciplinary_decision",
        "card_counts": df["card_category"].value_counts().to_dict(),
        "eligible_variables": matrix[matrix["enter_model"] == "yes"]["variable"].tolist(),
        "excluded_variables": matrix[matrix["enter_model"] == "no"]["variable"].tolist(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    summary = build_framework(args.input, args.output_dir)
    print(json.dumps({"report": summary["report"], "decision_matrix": summary["decision_matrix"]}, indent=2))


if __name__ == "__main__":
    main()
