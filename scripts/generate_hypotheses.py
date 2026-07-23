#!/usr/bin/env python3
"""Generate descriptive hypotheses from foul and 360 features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "refereeing" / "phase4_360" / "fouls_360_features.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase5_hypotheses"
RANDOM_SEED = 42


NUMERIC_FEATURES = [
    "minute",
    "goal_difference",
    "distance_to_goal",
    "statsbomb_distance_to_nearest_defender",
    "players_within_10",
    "opponents_within_10",
    "visible_density",
    "statsbomb_defenders_goal_side",
]

CATEGORICAL_FEATURES = [
    "time_bucket",
    "pitch_third",
    "pitch_lane",
    "game_state",
    "stage_category",
    "advantage",
    "under_pressure",
    "counterpress",
    "free_space_10",
    "line_broken",
    "last_defender_context",
]

CLUSTER_FEATURES = [
    "minute",
    "distance_to_goal",
    "goal_difference",
    "players_within_10",
    "opponents_within_10",
    "visible_density",
    "statsbomb_distance_to_nearest_defender",
    "statsbomb_defenders_goal_side",
    "advantage",
    "under_pressure",
    "counterpress",
    "line_broken",
    "last_defender_context",
    "free_space_10",
]


def ensure_output(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def card_split_numeric(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        clean = df[[feature, "card"]].dropna()
        no_card = clean[clean["card"] == 0][feature]
        card = clean[clean["card"] == 1][feature]
        if clean.empty or no_card.empty or card.empty:
            continue
        no_mean = no_card.mean()
        card_mean = card.mean()
        pooled = clean[feature].std(ddof=0)
        rows.append(
            {
                "variable": feature,
                "n": int(len(clean)),
                "no_card_mean": round(float(no_mean), 4),
                "card_mean": round(float(card_mean), 4),
                "difference": round(float(card_mean - no_mean), 4),
                "standardized_difference": round(float((card_mean - no_mean) / pooled), 4)
                if pooled and not pd.isna(pooled)
                else 0.0,
                "no_card_median": round(float(no_card.median()), 4),
                "card_median": round(float(card.median()), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("standardized_difference", key=lambda s: s.abs(), ascending=False)


def card_split_categorical(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        clean = df[[feature, "card"]].dropna()
        for value, group in clean.groupby(feature, dropna=False):
            fouls = len(group)
            cards = int(group["card"].sum())
            rows.append(
                {
                    "variable": feature,
                    "value": value,
                    "fouls": fouls,
                    "cards": cards,
                    "card_rate": round(cards / fouls, 4) if fouls else 0.0,
                    "overall_card_rate": round(float(clean["card"].mean()), 4),
                    "lift_vs_overall": round((cards / fouls) - float(clean["card"].mean()), 4) if fouls else 0.0,
                }
            )
    return pd.DataFrame(rows).sort_values(["lift_vs_overall", "cards"], ascending=[False, False])


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    if table.empty:
        return 0.0
    observed = table.to_numpy(dtype=float)
    total = observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    valid = expected > 0
    chi2 = ((observed[valid] - expected[valid]) ** 2 / expected[valid]).sum()
    r, k = observed.shape
    denom = total * max(min(k - 1, r - 1), 1)
    return round(float(np.sqrt(chi2 / denom)), 4)


def mutual_information_discrete(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    if table.empty:
        return 0.0
    joint = table.to_numpy(dtype=float)
    joint = joint / joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    expected = px @ py
    mask = joint > 0
    return round(float((joint[mask] * np.log2(joint[mask] / expected[mask])).sum()), 4)


def binned(series: pd.Series, bins: int = 5) -> pd.Series:
    clean = series.dropna()
    if clean.nunique() <= 1:
        return pd.Series(index=series.index, data="single")
    try:
        return pd.qcut(series, q=bins, duplicates="drop").astype(str)
    except ValueError:
        return pd.cut(series, bins=bins, duplicates="drop").astype(str)


def association_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in NUMERIC_FEATURES:
        clean = df[[feature, "card"]].dropna()
        if clean.empty:
            continue
        rows.append(
            {
                "variable": feature,
                "type": "numeric",
                "spearman_with_card": round(float(clean[feature].rank().corr(clean["card"].rank())), 4),
                "cramers_v_with_card": cramers_v(binned(clean[feature]), clean["card"]),
                "mutual_information_bits": mutual_information_discrete(binned(clean[feature]), clean["card"]),
                "n": int(len(clean)),
            }
        )
    for feature in CATEGORICAL_FEATURES:
        clean = df[[feature, "card"]].dropna()
        if clean.empty:
            continue
        rows.append(
            {
                "variable": feature,
                "type": "categorical",
                "spearman_with_card": None,
                "cramers_v_with_card": cramers_v(clean[feature], clean["card"]),
                "mutual_information_bits": mutual_information_discrete(clean[feature], clean["card"]),
                "n": int(len(clean)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["mutual_information_bits", "cramers_v_with_card"], ascending=[False, False]
    )


def prepare_cluster_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = df[["foul_id", "card", "card_category", "pitch_third", "pitch_lane", "stage_category"] + CLUSTER_FEATURES].copy()
    for feature in CLUSTER_FEATURES:
        if data[feature].dtype == bool:
            data[feature] = data[feature].astype(int)
    numeric = data[CLUSTER_FEATURES].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.fillna(numeric.median(numeric_only=True))
    std = numeric.std(ddof=0).replace(0, 1)
    scaled = (numeric - numeric.mean()) / std
    return pd.concat([data[["foul_id", "card", "card_category", "pitch_third", "pitch_lane", "stage_category"]], scaled], axis=1), CLUSTER_FEATURES


def kmeans(matrix: np.ndarray, k: int, iterations: int = 100) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_SEED)
    centroids = matrix[rng.choice(len(matrix), size=k, replace=False)]
    labels = np.zeros(len(matrix), dtype=int)
    for _ in range(iterations):
        distances = ((matrix[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cluster in range(k):
            members = matrix[labels == cluster]
            if len(members):
                centroids[cluster] = members.mean(axis=0)
    return labels


def cluster_profiles(df: pd.DataFrame, k: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    matrix_df, features = prepare_cluster_matrix(df)
    labels = kmeans(matrix_df[features].to_numpy(dtype=float), k=k)
    clustered = df.copy()
    clustered["cluster"] = labels
    profiles = (
        clustered.groupby("cluster")
        .agg(
            fouls=("foul_id", "count"),
            cards=("card", "sum"),
            card_rate=("card", "mean"),
            avg_minute=("minute", "mean"),
            avg_distance_to_goal=("distance_to_goal", "mean"),
            avg_players_within_10=("players_within_10", "mean"),
            avg_opponents_within_10=("opponents_within_10", "mean"),
            avg_density=("visible_density", "mean"),
            avg_defenders_goal_side=("statsbomb_defenders_goal_side", "mean"),
            advantage_rate=("advantage", "mean"),
            pressure_rate=("under_pressure", "mean"),
            counterpress_rate=("counterpress", "mean"),
            line_broken_rate=("line_broken", "mean"),
            last_defender_rate=("last_defender_context", "mean"),
            free_space_rate=("free_space_10", "mean"),
            top_zone=("pitch_third", lambda s: s.mode().iloc[0] if not s.mode().empty else None),
            top_lane=("pitch_lane", lambda s: s.mode().iloc[0] if not s.mode().empty else None),
        )
        .round(4)
        .reset_index()
    )
    profiles["profile_label"] = profiles.apply(label_cluster, axis=1)
    return clustered, profiles


def label_cluster(row: pd.Series) -> str:
    if row["last_defender_rate"] >= 0.15:
        return "last defender context"
    if row["counterpress_rate"] >= 0.35:
        return "transition foul"
    if row["avg_players_within_10"] >= 6:
        return "crowded area"
    if row["avg_distance_to_goal"] <= 35:
        return "danger zone foul"
    if row["free_space_rate"] >= 0.05:
        return "isolated duel"
    return "mixed foul profile"


def status_from_effect(effect: float, strong: float = 0.03, weak: float = 0.015) -> str:
    abs_effect = abs(effect)
    if abs_effect >= strong:
        return "supported by exploration"
    if abs_effect >= weak:
        return "needs investigation"
    return "inconclusive"


def directional_status(effect: float, expected: str, strong: float = 0.03, weak: float = 0.015) -> str:
    if abs(effect) < weak:
        return "inconclusive"
    if expected == "positive" and effect > 0:
        return "supported by exploration" if effect >= strong else "needs investigation"
    if expected == "negative" and effect < 0:
        return "supported by exploration" if abs(effect) >= strong else "needs investigation"
    return "not supported by this exploration"


def hypothesis_rows(df: pd.DataFrame, numeric: pd.DataFrame, categorical: pd.DataFrame, assoc: pd.DataFrame) -> list[dict[str, Any]]:
    def cat_lift(variable: str, value: Any) -> float:
        row = categorical[(categorical["variable"] == variable) & (categorical["value"].astype(str) == str(value))]
        return float(row["lift_vs_overall"].iloc[0]) if not row.empty else 0.0

    def num_diff(variable: str) -> float:
        row = numeric[numeric["variable"] == variable]
        return float(row["standardized_difference"].iloc[0]) if not row.empty else 0.0

    rows = [
        {
            "hypothesis": "Fouls in transition-like contexts receive more cards.",
            "evidence": f"Counterpress lift vs overall: {cat_lift('counterpress', True):+.1%}.",
            "status": status_from_effect(cat_lift("counterpress", True)),
        },
        {
            "hypothesis": "Greater local density increases the chance of a card.",
            "evidence": f"Visible density standardized difference: {num_diff('visible_density'):+.3f}.",
            "status": directional_status(num_diff("visible_density"), "positive", strong=0.12, weak=0.06),
        },
        {
            "hypothesis": "Line-broken situations are relevant for cards.",
            "evidence": f"Line-broken lift vs overall: {cat_lift('line_broken', 1.0):+.1%}.",
            "status": status_from_effect(cat_lift("line_broken", 1.0)),
        },
        {
            "hypothesis": "Cards happen with less free space around the foul.",
            "evidence": f"Free-space lift vs overall: {cat_lift('free_space_10', 1.0):+.1%}; opponents within 10 standardized difference: {num_diff('opponents_within_10'):+.3f}.",
            "status": "needs investigation"
            if cat_lift("free_space_10", 1.0) < 0 and num_diff("opponents_within_10") < 0
            else "inconclusive",
        },
        {
            "hypothesis": "Last-defender context is a meaningful card signal.",
            "evidence": f"Last-defender lift vs overall: {cat_lift('last_defender_context', 1.0):+.1%}.",
            "status": status_from_effect(cat_lift("last_defender_context", 1.0)),
        },
        {
            "hypothesis": "Match phase changes card behaviour.",
            "evidence": f"Highest stage/category association MI: {float(assoc[assoc['variable']=='stage_category']['mutual_information_bits'].iloc[0]):.4f} bits.",
            "status": "needs investigation",
        },
    ]
    return rows


def format_pct(value: Any) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    display = df.copy()
    for col in display.columns:
        display[col] = display[col].map(lambda value: "" if pd.isna(value) else str(value))
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.to_numpy(dtype=str)]
    return "\n".join([header, separator] + rows)


def write_markdown(
    path: Path,
    df: pd.DataFrame,
    numeric: pd.DataFrame,
    categorical: pd.DataFrame,
    assoc: pd.DataFrame,
    profiles: pd.DataFrame,
    hypotheses: list[dict[str, Any]],
) -> None:
    top_assoc = assoc.head(8)
    useful = assoc[(assoc["mutual_information_bits"] >= 0.001) | (assoc["cramers_v_with_card"] >= 0.04)].head(10)
    useless = assoc[(assoc["mutual_information_bits"] < 0.0005) & (assoc["cramers_v_with_card"] < 0.025)].head(10)

    lines = [
        "# Phase 5 Hypothesis Generation",
        "",
        "This is exploratory. Descriptive comparisons are used for hypotheses; clustering is used only to inspect possible foul profiles.",
        "",
        "## Inputs",
        "",
        f"- Fouls: {len(df)}",
        f"- Cards: {int(df['card'].sum())} ({format_pct(df['card'].mean())})",
        f"- Fouls with 360: {int(df['has_360'].sum())} ({format_pct(df['has_360'].mean())})",
        "",
        "## Hypotheses",
        "",
    ]
    for idx, row in enumerate(hypotheses, start=1):
        lines += [
            f"### Hypothesis {idx}",
            "",
            row["hypothesis"],
            "",
            f"Evidence: {row['evidence']}",
            "",
            f"Status: {row['status']}.",
            "",
        ]

    lines += [
        "## Card vs No Card: Largest Numeric Differences",
        "",
        markdown_table(numeric.head(10)),
        "",
        "## Card vs No Card: Largest Category Lifts",
        "",
        markdown_table(categorical.head(15)),
        "",
        "## Natural Foul Profiles",
        "",
        markdown_table(profiles),
        "",
        "## Variables That Look More Useful",
        "",
        markdown_table(useful) if not useful.empty else "No variable crossed the exploratory threshold.",
        "",
        "## Variables That Look Less Useful",
        "",
        markdown_table(useless) if not useless.empty else "No clearly low-signal variables found under the current threshold.",
        "",
        "## Associations With Card",
        "",
        markdown_table(top_assoc),
        "",
        "## Notes",
        "",
        "- Cramer's V and mutual information use discretized numeric variables where needed.",
        "- Spearman is reported for numeric variables against the binary `card` flag.",
        "- 360 features are proxies for visible context, not the referee's exact field of view.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_hypotheses(input_path: Path, output_dir: Path) -> dict[str, Any]:
    ensure_output(output_dir)
    df = pd.read_csv(input_path)

    numeric = card_split_numeric(df, NUMERIC_FEATURES)
    categorical = card_split_categorical(df, CATEGORICAL_FEATURES)
    assoc = association_table(df)
    clustered, profiles = cluster_profiles(df)
    hypotheses = hypothesis_rows(df, numeric, categorical, assoc)

    numeric.to_csv(output_dir / "card_vs_no_card_numeric.csv", index=False)
    categorical.to_csv(output_dir / "card_vs_no_card_categorical.csv", index=False)
    assoc.to_csv(output_dir / "card_associations.csv", index=False)
    clustered[["foul_id", "cluster"]].to_csv(output_dir / "foul_clusters.csv", index=False)
    profiles.to_csv(output_dir / "cluster_profiles.csv", index=False)

    report_path = output_dir / "hypotheses_report.md"
    write_markdown(report_path, df, numeric, categorical, assoc, profiles, hypotheses)

    summary = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "fouls": int(len(df)),
        "cards": int(df["card"].sum()),
        "hypotheses": hypotheses,
        "top_associations": assoc.head(10).to_dict(orient="records"),
        "cluster_profiles": profiles.to_dict(orient="records"),
    }
    (output_dir / "hypotheses_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = build_hypotheses(args.input, args.output_dir)
    print(json.dumps({"fouls": summary["fouls"], "cards": summary["cards"], "report": summary["report"]}, indent=2))


if __name__ == "__main__":
    main()
