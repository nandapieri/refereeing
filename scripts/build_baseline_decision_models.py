#!/usr/bin/env python3
"""Build baseline foul-card decision models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "refereeing" / "phase4_360" / "fouls_360_features.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase6_baseline_models"
RANDOM_SEED = 42


MODEL_SPECS = [
    ("model_1_time", ["minute", "period", "time_bucket"]),
    ("model_2_time_score", ["minute", "period", "time_bucket", "goal_difference", "game_state"]),
    (
        "model_3_location",
        [
            "minute",
            "period",
            "time_bucket",
            "goal_difference",
            "game_state",
            "pitch_third",
            "pitch_lane",
            "distance_to_goal",
        ],
    ),
    (
        "model_4_tactical",
        [
            "minute",
            "period",
            "time_bucket",
            "goal_difference",
            "game_state",
            "pitch_third",
            "pitch_lane",
            "distance_to_goal",
            "counterpress",
            "under_pressure",
            "play_pattern",
        ],
    ),
    (
        "model_5_360",
        [
            "minute",
            "period",
            "time_bucket",
            "goal_difference",
            "game_state",
            "pitch_third",
            "pitch_lane",
            "distance_to_goal",
            "counterpress",
            "under_pressure",
            "play_pattern",
            "has_360",
            "statsbomb_defenders_goal_side",
            "statsbomb_distance_to_nearest_defender",
            "players_within_10",
            "opponents_within_10",
            "visible_density",
            "free_space_10",
            "last_defender_context",
        ],
    ),
    (
        "model_6_advantage",
        [
            "minute",
            "period",
            "time_bucket",
            "goal_difference",
            "game_state",
            "pitch_third",
            "pitch_lane",
            "distance_to_goal",
            "counterpress",
            "under_pressure",
            "play_pattern",
            "has_360",
            "statsbomb_defenders_goal_side",
            "statsbomb_distance_to_nearest_defender",
            "players_within_10",
            "opponents_within_10",
            "visible_density",
            "free_space_10",
            "last_defender_context",
            "advantage",
        ],
    ),
]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(X: np.ndarray, y: np.ndarray, lr: float = 0.05, epochs: int = 5000, l2: float = 0.1) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = sigmoid(X @ beta)
        grad = X.T @ (p - y) / len(y)
        grad[1:] += l2 * beta[1:] / len(y)
        beta -= lr * grad
    return beta


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-9
    return float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean())


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(((p - y) ** 2).mean())


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def split_matches(df: pd.DataFrame, test_share: float = 0.25) -> tuple[set[int], set[int]]:
    matches = np.array(sorted(df["match_id"].unique()))
    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(matches)
    n_test = max(1, int(round(len(matches) * test_share)))
    test = set(matches[:n_test])
    train = set(matches[n_test:])
    return train, test


def encode_features(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_parts = [pd.Series(1.0, index=train.index, name="intercept")]
    test_parts = [pd.Series(1.0, index=test.index, name="intercept")]

    for feature in features:
        if train[feature].dtype == bool:
            train_parts.append(train[feature].astype(float).rename(feature))
            test_parts.append(test[feature].astype(float).rename(feature))
        elif pd.api.types.is_numeric_dtype(train[feature]):
            median = train[feature].median()
            tr = train[feature].fillna(median).astype(float)
            te = test[feature].fillna(median).astype(float)
            mean = tr.mean()
            std = tr.std(ddof=0) or 1.0
            train_parts.append(((tr - mean) / std).rename(feature))
            test_parts.append(((te - mean) / std).rename(feature))
        else:
            train_cat = train[feature].fillna("missing").astype(str)
            test_cat = test[feature].fillna("missing").astype(str)
            levels = sorted(train_cat.unique())
            for level in levels[1:]:
                name = f"{feature}={level}"
                train_parts.append(train_cat.eq(level).astype(float).rename(name))
                test_parts.append(test_cat.eq(level).astype(float).rename(name))

    train_x = pd.concat(train_parts, axis=1)
    test_x = pd.concat(test_parts, axis=1)
    return train_x.to_numpy(float), test_x.to_numpy(float), train_x.columns.tolist()


def evaluate_model(df: pd.DataFrame, model_name: str, features: list[str], train_matches: set[int], test_matches: set[int]) -> tuple[dict, pd.DataFrame]:
    train = df[df["match_id"].isin(train_matches)].copy()
    test = df[df["match_id"].isin(test_matches)].copy()
    X_train, X_test, columns = encode_features(train, test, features)
    y_train = train["card"].to_numpy(float)
    y_test = test["card"].to_numpy(float)
    beta = fit_logistic(X_train, y_train)
    pred_train = sigmoid(X_train @ beta)
    pred_test = sigmoid(X_test @ beta)
    metrics = {
        "model": model_name,
        "variables": ", ".join(features),
        "n_features_encoded": len(columns) - 1,
        "train_fouls": int(len(train)),
        "test_fouls": int(len(test)),
        "train_cards": int(y_train.sum()),
        "test_cards": int(y_test.sum()),
        "train_log_loss": round(log_loss(y_train, pred_train), 5),
        "test_log_loss": round(log_loss(y_test, pred_test), 5),
        "test_auc": round(auc_score(y_test, pred_test), 5),
        "test_brier": round(brier_score(y_test, pred_test), 5),
    }
    preds = test[["foul_id", "match_id", "card", "card_category"]].copy()
    preds["model"] = model_name
    preds["expected_card_probability"] = pred_test
    return metrics, preds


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


def write_report(path: Path, metrics: pd.DataFrame, train_matches: set[int], test_matches: set[int]) -> None:
    compact = metrics[["model", "variables", "test_log_loss", "test_auc", "test_brier", "n_features_encoded"]]
    best_log_loss = metrics.loc[metrics["test_log_loss"].idxmin()]
    best_auc = metrics.loc[metrics["test_auc"].idxmax()]
    best_brier = metrics.loc[metrics["test_brier"].idxmin()]
    lines = [
        "# Phase 6 Baseline Decision Models",
        "",
        "Question: what is the expected probability of a card given only the context available at the moment of the foul?",
        "",
        "## Target",
        "",
        "- Target: `card`",
        "- Type: binary",
        "- Positive class: yellow, second yellow, or red",
        "- Negative class: no card",
        "",
        "## Metrics",
        "",
        "- Log loss: probability calibration and sharpness.",
        "- AUC: ranking quality.",
        "- Brier score: mean squared probability error.",
        "",
        "## Train/Test Split",
        "",
        f"- Split unit: match_id",
        f"- Train matches: {len(train_matches)}",
        f"- Test matches: {len(test_matches)}",
        "- Rationale: avoid leakage between fouls from the same match.",
        "",
        "## Feature Rules",
        "",
        "- Allowed: variables known or visible at the moment of the foul, following the phase 5.4 Decision Matrix.",
        "- Prohibited: post-foul outcomes, final match outcomes, and referee identity in the baseline model.",
        "- 360 missing values are imputed from the training split median, with `has_360` included in the 360 models.",
        "",
        "## Model Comparison",
        "",
        markdown_table(compact),
        "",
        "## Interpretation",
        "",
        "These are baseline decision models, not competition models. The goal is to measure how much each information group adds as we move from time-only context to score, location, tactical cues, freeze-frame context, and advantage.",
        "",
        "Best test metrics in this run:",
        "",
        f"- Best log loss: `{best_log_loss['model']}` ({best_log_loss['test_log_loss']})",
        f"- Best AUC: `{best_auc['model']}` ({best_auc['test_auc']})",
        f"- Best Brier score: `{best_brier['model']}` ({best_brier['test_brier']})",
        "",
        "The 360 block improves AUC and Brier score but slightly worsens log loss before advantage is added, which suggests useful ranking signal with imperfect calibration. Treat this as a baseline diagnostic, not a final model selection result.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_models(input_path: Path, output_dir: Path) -> dict:
    df = pd.read_csv(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_matches, test_matches = split_matches(df)
    metric_rows = []
    pred_rows = []
    for name, features in MODEL_SPECS:
        metrics, preds = evaluate_model(df, name, features, train_matches, test_matches)
        metric_rows.append(metrics)
        pred_rows.append(preds)
    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.concat(pred_rows, ignore_index=True)
    metrics_df["delta_log_loss_vs_previous"] = metrics_df["test_log_loss"].shift(1) - metrics_df["test_log_loss"]
    metrics_df["delta_auc_vs_previous"] = metrics_df["test_auc"] - metrics_df["test_auc"].shift(1)

    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False)
    preds_df.to_csv(output_dir / "test_predictions.csv", index=False)
    split = {
        "train_matches": sorted(int(x) for x in train_matches),
        "test_matches": sorted(int(x) for x in test_matches),
    }
    (output_dir / "match_split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    report_path = output_dir / "baseline_decision_models_report.md"
    write_report(report_path, metrics_df, train_matches, test_matches)
    summary = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "target": "card",
        "models": metrics_df.to_dict(orient="records"),
    }
    (output_dir / "baseline_decision_models_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    summary = build_models(args.input, args.output_dir)
    print(json.dumps({"report": summary["report"], "models": len(summary["models"])}, indent=2))


if __name__ == "__main__":
    main()
