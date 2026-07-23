#!/usr/bin/env python3
"""Stress-test promising foul-card interactions with simple models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOULS = PROJECT_ROOT / "outputs" / "refereeing" / "phase4_360" / "fouls_360_features.csv"
DEFAULT_INTERACTIONS = (
    PROJECT_ROOT
    / "outputs"
    / "refereeing"
    / "phase5_2_all_interactions"
    / "interactions_ranked_by_incremental_lift.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase5_3_stress_tests"
TOP_N = 10
MIN_SAMPLE = 30


FLAG_NAMES = [
    "late",
    "very_late",
    "central",
    "half_space",
    "middle_third",
    "attacking_third",
    "counterpress",
    "pressure",
    "advantage",
    "trailing",
    "drawing",
    "leading",
    "few_defenders_goal_side",
    "last_defender",
    "low_space",
    "low_opponent_space",
    "high_density",
    "free_space",
    "far_from_goal",
]

MAIN_EFFECTS = [
    "late",
    "very_late",
    "central",
    "half_space",
    "middle_third",
    "attacking_third",
    "counterpress",
    "advantage",
    "trailing",
    "drawing",
    "leading",
    "few_defenders_goal_side",
    "last_defender",
    "low_space",
    "low_opponent_space",
    "high_density",
    "far_from_goal",
]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-9
    return float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean())


def fit_logistic(X: np.ndarray, y: np.ndarray, lr: float = 0.05, epochs: int = 5000, l2: float = 0.01) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = sigmoid(X @ beta)
        grad = X.T @ (p - y) / len(y)
        grad[1:] += l2 * beta[1:] / len(y)
        beta -= lr * grad
    return beta


def build_flags(df: pd.DataFrame) -> pd.DataFrame:
    flags = pd.DataFrame(index=df.index)
    players_median = df["players_within_10"].median()
    opponents_median = df["opponents_within_10"].median()
    density_median = df["visible_density"].median()
    distance_median = df["distance_to_goal"].median()
    flags["late"] = df["time_bucket"].isin(["76-90+", "ET"])
    flags["very_late"] = df["minute"].ge(85)
    flags["central"] = df["pitch_lane"].eq("central")
    flags["half_space"] = df["pitch_lane"].eq("half-space")
    flags["middle_third"] = df["pitch_third"].eq("middle third")
    flags["attacking_third"] = df["pitch_third"].eq("attacking third")
    flags["counterpress"] = df["counterpress"].eq(True)
    flags["pressure"] = df["under_pressure"].eq(True)
    flags["advantage"] = df["advantage"].eq(True)
    flags["trailing"] = df["game_state"].eq("trailing")
    flags["drawing"] = df["game_state"].eq("drawing")
    flags["leading"] = df["game_state"].eq("leading")
    flags["few_defenders_goal_side"] = df["statsbomb_defenders_goal_side"].le(1)
    flags["last_defender"] = df["last_defender_context"].eq(1)
    flags["low_space"] = df["players_within_10"].ge(players_median)
    flags["low_opponent_space"] = df["opponents_within_10"].ge(opponents_median)
    flags["high_density"] = df["visible_density"].ge(density_median)
    flags["free_space"] = df["free_space_10"].eq(1)
    flags["far_from_goal"] = df["distance_to_goal"].ge(distance_median)
    return flags.fillna(False).astype(int)


def load_top_interactions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    valid = df[(df["fouls_AB"] >= MIN_SAMPLE) & (df["status"].isin(["interaction adds signal", "high-risk combination"]))]
    return valid.head(TOP_N).reset_index(drop=True)


def model_matrix(flags: pd.DataFrame, interactions: pd.DataFrame, include_interactions: bool) -> tuple[np.ndarray, list[str]]:
    columns = ["intercept"] + MAIN_EFFECTS
    data = [np.ones(len(flags))]
    data += [flags[col].to_numpy(dtype=float) for col in MAIN_EFFECTS]
    if include_interactions:
        for _, row in interactions.iterrows():
            name = row["rule"]
            data.append((flags[row["A"]] & flags[row["B"]]).to_numpy(dtype=float))
            columns.append(name)
    return np.column_stack(data), columns


def logistic_stress(df: pd.DataFrame, flags: pd.DataFrame, interactions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    y = df["card"].to_numpy(dtype=float)
    X_base, cols_base = model_matrix(flags, interactions, include_interactions=False)
    X_full, cols_full = model_matrix(flags, interactions, include_interactions=True)
    beta_base = fit_logistic(X_base, y)
    beta_full = fit_logistic(X_full, y)
    p_base = sigmoid(X_base @ beta_base)
    p_full = sigmoid(X_full @ beta_full)
    coef = pd.DataFrame({"feature": cols_full, "coef": beta_full, "odds_ratio": np.exp(beta_full)})
    coef = coef[coef["feature"].isin(interactions["rule"])].copy()
    coef["abs_coef"] = coef["coef"].abs()
    metrics = {
        "base_log_loss": round(log_loss(y, p_base), 5),
        "full_log_loss": round(log_loss(y, p_full), 5),
        "log_loss_gain": round(log_loss(y, p_base) - log_loss(y, p_full), 5),
    }
    return coef.sort_values("abs_coef", ascending=False), metrics


def gini_impurity(y: pd.Series) -> float:
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return float(1 - p**2 - (1 - p) ** 2)


def high_card_tree_leaves(df: pd.DataFrame, flags: pd.DataFrame, candidates: list[str], depth: int = 2) -> pd.DataFrame:
    rows = []
    y = df["card"]
    baseline = float(y.mean())
    parent = gini_impurity(y)
    for first in candidates:
        mask_first = flags[first].astype(bool)
        weighted = (
            len(y[mask_first]) * gini_impurity(y[mask_first])
            + len(y[~mask_first]) * gini_impurity(y[~mask_first])
        ) / len(y)
        rows.append(
            {
                "depth": 1,
                "path": first,
                "fouls": int(mask_first.sum()),
                "cards": int(y[mask_first].sum()),
                "card_rate": round(float(y[mask_first].mean()) if mask_first.sum() else 0.0, 4),
                "lift_vs_baseline": round(float(y[mask_first].mean() - baseline) if mask_first.sum() else 0.0, 4),
                "weighted_split_impurity": round(weighted, 6),
                "leaf_impurity": round(gini_impurity(y[mask_first]), 6),
            }
        )
        if depth >= 2:
            for second in candidates:
                if second == first:
                    continue
                mask = mask_first & flags[second].astype(bool)
                if mask.sum() < MIN_SAMPLE:
                    continue
                rows.append(
                    {
                        "depth": 2,
                        "path": f"{first} -> {second}",
                        "fouls": int(mask.sum()),
                        "cards": int(y[mask].sum()),
                        "card_rate": round(float(y[mask].mean()), 4),
                        "lift_vs_baseline": round(float(y[mask].mean() - baseline), 4),
                        "weighted_split_impurity": None,
                        "leaf_impurity": round(gini_impurity(y[mask]), 6),
                    }
                )
    return pd.DataFrame(rows).sort_values(["lift_vs_baseline", "fouls"], ascending=[False, False])


def gam_like_table(df: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    y = df["card"]
    rows = []
    smooth_terms = {
        "minute_bin": pd.qcut(df["minute"], q=6, duplicates="drop").astype(str),
        "distance_to_goal_bin": pd.qcut(df["distance_to_goal"], q=6, duplicates="drop").astype(str),
        "goal_difference_bin": pd.cut(df["goal_difference"], bins=[-10, -2, -1, 0, 1, 2, 10]).astype(str),
        "players_within_10_bin": pd.qcut(df["players_within_10"], q=5, duplicates="drop").astype(str),
    }
    baseline = float(y.mean())
    for term, bins in smooth_terms.items():
        table = pd.DataFrame({"bin": bins, "card": y}).dropna()
        rates = table.groupby("bin")["card"].mean()
        rows.append(
            {
                "term": term,
                "max_abs_lift": round(float((rates - baseline).abs().max()), 4),
                "highest_rate_bin": str(rates.idxmax()),
                "highest_rate": round(float(rates.max()), 4),
                "lowest_rate_bin": str(rates.idxmin()),
                "lowest_rate": round(float(rates.min()), 4),
            }
        )
    for _, row in interactions.iterrows():
        mask = df[row["rule"]].astype(bool) if row["rule"] in df.columns else None
        if mask is None:
            continue
    return pd.DataFrame(rows).sort_values("max_abs_lift", ascending=False)


def interaction_support_table(
    top: pd.DataFrame, logistic: pd.DataFrame, tree: pd.DataFrame, interactions: pd.DataFrame
) -> pd.DataFrame:
    logi = logistic.set_index("feature")
    tree_paths = " | ".join(tree.head(30)["path"].astype(str))
    rows = []
    for _, row in top.iterrows():
        rule = row["rule"]
        coef = float(logi.loc[rule, "coef"]) if rule in logi.index else 0.0
        odds = float(logi.loc[rule, "odds_ratio"]) if rule in logi.index else 1.0
        appears_tree = row["rule"].replace(" + ", " -> ") in tree_paths or row["rule"].split(" + ")[1] + " -> " + row["rule"].split(" + ")[0] in tree_paths
        supported = []
        if coef > 0.1:
            supported.append("logistic")
        if appears_tree:
            supported.append("tree")
        if row["incremental_lift_vs_best_single"] >= 0.03:
            supported.append("incremental lift")
        if "logistic" in supported and "incremental lift" in supported:
            verdict = "survives stress test"
        elif supported:
            verdict = "partially survives"
        else:
            verdict = "weakened by stress test"
        rows.append(
            {
                "rule": rule,
                "fouls": int(row["fouls_AB"]),
                "raw_card_rate": row["card_rate_AB"],
                "raw_lift": row["lift_vs_baseline"],
                "incremental_lift_vs_best_single": row["incremental_lift_vs_best_single"],
                "logistic_coef_with_main_effects": round(coef, 4),
                "logistic_odds_ratio": round(odds, 4),
                "appears_in_shallow_tree": bool(appears_tree),
                "verdict": verdict,
            }
        )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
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


def write_report(path: Path, support: pd.DataFrame, metrics: dict, tree: pd.DataFrame, gam: pd.DataFrame) -> None:
    lines = [
        "# Phase 5.3 Interaction Stress Tests",
        "",
        "This phase tries to weaken the best pairwise interactions rather than find new ones.",
        "",
        "## Logistic Regression Check",
        "",
        f"- Base model log loss: {metrics['base_log_loss']}",
        f"- Main effects + interactions log loss: {metrics['full_log_loss']}",
        f"- Gain: {metrics['log_loss_gain']}",
        "",
        "## Interaction Verdicts",
        "",
        markdown_table(support),
        "",
        "## Shallow Tree High-Card Leaves",
        "",
        markdown_table(tree.head(20)),
        "",
        "## GAM-Like Additive Shape Check",
        "",
        "This is not a full GAM package. It is an additive bin scan used as a lightweight proxy because GAM libraries are not installed.",
        "",
        markdown_table(gam),
        "",
        "## Notes",
        "",
        "- Logistic regression includes the main effects for every tested interaction.",
        "- The tree check is a shallow high-card leaf scan, not a tuned decision tree model.",
        "- A rule survives when it keeps a positive logistic contribution after main effects and has raw incremental lift beyond the stronger single flag.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_stress_tests(fouls_path: Path, interactions_path: Path, output_dir: Path) -> dict:
    df = pd.read_csv(fouls_path)
    flags = build_flags(df)
    top = load_top_interactions(interactions_path)
    for _, row in top.iterrows():
        df[row["rule"]] = (flags[row["A"]] & flags[row["B"]]).astype(int)
    logistic, metrics = logistic_stress(df, flags, top)
    tree_candidates = list(dict.fromkeys(MAIN_EFFECTS + top["A"].tolist() + top["B"].tolist()))
    tree = high_card_tree_leaves(df, flags, tree_candidates)
    gam = gam_like_table(df, top)
    support = interaction_support_table(top, logistic, tree, top)

    output_dir.mkdir(parents=True, exist_ok=True)
    top.to_csv(output_dir / "tested_interactions.csv", index=False)
    logistic.to_csv(output_dir / "logistic_interaction_coefficients.csv", index=False)
    tree.to_csv(output_dir / "shallow_tree_split_scan.csv", index=False)
    gam.to_csv(output_dir / "gam_like_shape_scan.csv", index=False)
    support.to_csv(output_dir / "interaction_stress_test_verdicts.csv", index=False)
    report_path = output_dir / "stress_test_report.md"
    write_report(report_path, support, metrics, tree, gam)
    summary = {
        "input_fouls": str(fouls_path),
        "input_interactions": str(interactions_path),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "logistic_metrics": metrics,
        "verdict_counts": support["verdict"].value_counts().to_dict(),
    }
    (output_dir / "stress_test_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fouls", type=Path, default=DEFAULT_FOULS)
    parser.add_argument("--interactions", type=Path, default=DEFAULT_INTERACTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    summary = build_stress_tests(args.fouls, args.interactions, args.output_dir)
    print(json.dumps({"report": summary["report"], "verdict_counts": summary["verdict_counts"]}, indent=2))


if __name__ == "__main__":
    main()
