#!/usr/bin/env python3
"""Build baseline foul-card decision models."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "refereeing" / "phase4_360" / "fouls_360_features.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "refereeing" / "phase6_baseline_models"
RANDOM_SEED = 42
VISUAL_MODEL = "model_6_advantage"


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
    context_cols = [
        "foul_id",
        "match_id",
        "match_date",
        "minute",
        "second",
        "team",
        "home_team",
        "away_team",
        "card",
        "card_category",
        "stage_category",
        "game_state",
        "pitch_third",
        "pitch_lane",
        "location_x",
        "location_y",
    ]
    preds = test[context_cols].copy()
    preds["model"] = model_name
    preds["expected_card_probability"] = pred_test
    preds["residual"] = preds["card"] - preds["expected_card_probability"]
    preds["absolute_error"] = preds["residual"].abs()
    return metrics, preds


def svg_doc(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        '<style>text{font-family:Arial,sans-serif;fill:#202124} .axis{stroke:#444;stroke-width:1} '
        '.grid{stroke:#ddd;stroke-width:1} .small{font-size:12px} .label{font-size:13px} '
        '.title{font-size:18px;font-weight:700} .subtitle{font-size:12px;fill:#5f6368}</style>\n'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>\n'
        f"{body}\n</svg>\n"
    )


def write_svg(path: Path, width: int, height: int, body: str) -> None:
    path.write_text(svg_doc(width, height, body), encoding="utf-8")


def add_y_axis_ticks(body: list[str], left: int, top: int, plot_w: int, plot_h: int, max_value: float, ticks: int = 5) -> None:
    for value in np.linspace(0, max_value, ticks):
        y = top + plot_h - (value / max_value * plot_h if max_value else 0)
        body.append(f'<line x1="{left-4}" y1="{y}" x2="{left}" y2="{y}" class="axis"/>')
        body.append(f'<line x1="{left}" y1="{y}" x2="{left+plot_w}" y2="{y}" class="grid" opacity="0.45"/>')
        body.append(f'<text x="{left-42}" y="{y+4}" class="small">{int(round(value))}</text>')


def add_heatmap_legend(body: list[str], x: int, y: int, width: int, max_value: float, label: str) -> None:
    steps = 12
    for i in range(steps):
        intensity = i / (steps - 1)
        red = int(255 * intensity)
        blue = int(180 * (1 - intensity))
        body.append(
            f'<rect x="{x + i * width / steps}" y="{y}" width="{width / steps + 1}" height="14" '
            f'fill="rgb({red},80,{blue})"/>'
        )
    body.append(f'<text x="{x}" y="{y-8}" class="small">{html.escape(label)}</text>')
    body.append(f'<text x="{x}" y="{y+32}" class="small">0</text>')
    body.append(f'<text x="{x+width-36}" y="{y+32}" class="small">{max_value:.2f}</text>')


def histogram_table(values: pd.Series, bins: np.ndarray) -> pd.DataFrame:
    counts, edges = np.histogram(values, bins=bins)
    return pd.DataFrame({"bin_start": edges[:-1], "bin_end": edges[1:], "count": counts})


def plot_probability_distribution(preds: pd.DataFrame, output_dir: Path) -> None:
    bins = np.linspace(0, 1, 21)
    no_card = histogram_table(preds[preds["card"] == 0]["expected_card_probability"], bins)
    card = histogram_table(preds[preds["card"] == 1]["expected_card_probability"], bins)
    table = no_card.rename(columns={"count": "no_card_count"})
    table["card_count"] = card["count"]
    table.to_csv(output_dir / "probability_distribution.csv", index=False)

    width, height = 760, 420
    left, top, plot_w, plot_h = 70, 55, 640, 290
    max_count = max(table["no_card_count"].max(), table["card_count"].max(), 1)
    bar_w = plot_w / len(table)
    body = [f'<text x="{left}" y="28" class="title">Predicted Probability Distribution</text>']
    body.append(f'<text x="{left}" y="45" class="subtitle">Test fouls, model_6_advantage</text>')
    body += [f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>']
    body += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>']
    add_y_axis_ticks(body, left, top, plot_w, plot_h, max_count)
    for i, row in table.iterrows():
        x = left + i * bar_w
        h1 = row["no_card_count"] / max_count * plot_h
        h2 = row["card_count"] / max_count * plot_h
        body.append(f'<rect x="{x+1}" y="{top+plot_h-h1}" width="{bar_w-2}" height="{h1}" fill="#4e79a7" opacity="0.55"/>')
        body.append(f'<rect x="{x+1}" y="{top+plot_h-h2}" width="{bar_w-2}" height="{h2}" fill="#e15759" opacity="0.65"/>')
    for tick in np.linspace(0, 1, 6):
        x = left + tick * plot_w
        body.append(f'<line x1="{x}" y1="{top+plot_h}" x2="{x}" y2="{top+plot_h+5}" class="axis"/>')
        body.append(f'<text x="{x-10}" y="{top+plot_h+24}" class="small">{tick:.1f}</text>')
    body.append(f'<text x="{left+plot_w/2-25}" y="{height-25}" class="label">P(card)</text>')
    body.append(f'<text x="18" y="{top+165}" class="label" transform="rotate(-90 18,{top+165})">Foul count</text>')
    body.append(f'<rect x="{left+430}" y="20" width="14" height="14" fill="#4e79a7" opacity="0.55"/><text x="{left+450}" y="32" class="small">No card</text>')
    body.append(f'<rect x="{left+530}" y="20" width="14" height="14" fill="#e15759" opacity="0.65"/><text x="{left+550}" y="32" class="small">Card</text>')
    write_svg(output_dir / "probability_distribution.svg", width, height, "\n".join(body))


def plot_calibration(preds: pd.DataFrame, output_dir: Path) -> None:
    bins = np.linspace(0, 1, 11)
    data = preds.copy()
    data["bin"] = pd.cut(data["expected_card_probability"], bins=bins, include_lowest=True)
    calib = (
        data.groupby("bin", observed=False)
        .agg(
            fouls=("foul_id", "count"),
            predicted_mean=("expected_card_probability", "mean"),
            observed_rate=("card", "mean"),
        )
        .reset_index()
    )
    calib["bin"] = calib["bin"].astype(str)
    calib.to_csv(output_dir / "calibration_bins.csv", index=False)

    width, height = 520, 520
    left, top, size = 70, 55, 360
    body = [f'<text x="{left}" y="28" class="title">Calibration Plot</text>']
    body.append(f'<text x="{left}" y="45" class="subtitle">Bubble size reflects fouls per probability bin</text>')
    body.append(f'<rect x="{left}" y="{top}" width="{size}" height="{size}" fill="white" stroke="#444"/>')
    for tick in np.linspace(0, 1, 6):
        x = left + tick * size
        y = top + size - tick * size
        body.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+size}" class="grid"/>')
        body.append(f'<line x1="{left}" y1="{y}" x2="{left+size}" y2="{y}" class="grid"/>')
        body.append(f'<text x="{x-9}" y="{top+size+20}" class="small">{tick:.1f}</text>')
        body.append(f'<text x="{left-38}" y="{y+4}" class="small">{tick:.1f}</text>')
    body.append(f'<line x1="{left}" y1="{top+size}" x2="{left+size}" y2="{top}" stroke="#888" stroke-dasharray="5 4"/>')
    points = []
    for _, row in calib.dropna(subset=["predicted_mean", "observed_rate"]).iterrows():
        x = left + row["predicted_mean"] * size
        y = top + size - row["observed_rate"] * size
        r = max(4, min(16, row["fouls"] ** 0.5))
        body.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#59a14f" opacity="0.75"/>')
        points.append(f"{x},{y}")
    if points:
        body.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#59a14f" stroke-width="2"/>')
    body.append(f'<text x="{left+110}" y="{height-28}" class="label">Mean predicted probability</text>')
    body.append(f'<text x="12" y="{top+190}" class="label" transform="rotate(-90 12,{top+190})">Observed card rate</text>')
    write_svg(output_dir / "calibration_plot.svg", width, height, "\n".join(body))


def plot_residual_histogram(preds: pd.DataFrame, output_dir: Path) -> None:
    bins = np.linspace(-1, 1, 41)
    table = histogram_table(preds["residual"], bins)
    table.to_csv(output_dir / "residual_histogram.csv", index=False)
    width, height = 720, 380
    left, top, plot_w, plot_h = 70, 45, 600, 260
    max_count = max(table["count"].max(), 1)
    bar_w = plot_w / len(table)
    body = [f'<text x="{left}" y="26" class="title">Residuals: observed - predicted</text>']
    body.append(f'<text x="{left}" y="42" class="subtitle">Positive residuals are cards the model underpredicted</text>')
    body += [f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>']
    body += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>']
    add_y_axis_ticks(body, left, top, plot_w, plot_h, max_count)
    for i, row in table.iterrows():
        x = left + i * bar_w
        h = row["count"] / max_count * plot_h
        body.append(f'<rect x="{x+1}" y="{top+plot_h-h}" width="{bar_w-2}" height="{h}" fill="#f28e2b" opacity="0.75"/>')
    for tick in np.linspace(-1, 1, 5):
        x = left + (tick + 1) / 2 * plot_w
        body.append(f'<text x="{x-12}" y="{top+plot_h+24}" class="small">{tick:.1f}</text>')
    body.append(f'<text x="{left+plot_w/2-38}" y="{height-25}" class="label">Residual</text>')
    body.append(f'<text x="18" y="{top+150}" class="label" transform="rotate(-90 18,{top+150})">Foul count</text>')
    write_svg(output_dir / "residual_histogram.svg", width, height, "\n".join(body))


def save_biggest_errors(preds: pd.DataFrame, output_dir: Path) -> None:
    cols = [
        "match_id",
        "match_date",
        "minute",
        "second",
        "team",
        "home_team",
        "away_team",
        "expected_card_probability",
        "card",
        "card_category",
        "residual",
        "absolute_error",
        "stage_category",
        "game_state",
        "pitch_third",
        "pitch_lane",
    ]
    biggest = preds.sort_values("absolute_error", ascending=False)[cols].head(20)
    biggest.to_csv(output_dir / "biggest_prediction_errors.csv", index=False)
    low_expected_cards = preds[preds["card"] == 1].sort_values("expected_card_probability", ascending=True)[cols].head(20)
    high_expected_no_cards = preds[preds["card"] == 0].sort_values("expected_card_probability", ascending=False)[cols].head(20)
    low_expected_cards.to_csv(output_dir / "surprise_cards_low_expected_probability.csv", index=False)
    high_expected_no_cards.to_csv(output_dir / "surprise_no_cards_high_expected_probability.csv", index=False)


def plot_feature_group_contribution(metrics: pd.DataFrame, output_dir: Path) -> None:
    labels = ["Time", "Score", "Location", "Tactical", "360", "Advantage"]
    contribution = metrics[["model", "test_log_loss", "test_auc", "test_brier"]].copy()
    contribution["group"] = labels
    contribution["delta_auc"] = contribution["test_auc"].diff()
    contribution["delta_log_loss"] = -contribution["test_log_loss"].diff()
    contribution.loc[0, ["delta_auc", "delta_log_loss"]] = [contribution.loc[0, "test_auc"], np.nan]
    contribution.to_csv(output_dir / "feature_group_contribution.csv", index=False)

    plot_df = contribution.iloc[1:].copy()
    width, height = 680, 390
    left, top, plot_w, plot_h = 140, 45, 470, 260
    max_val = max(plot_df["delta_auc"].abs().max(), 0.001)
    body = [f'<text x="{left}" y="26" class="title">Feature Group Contribution: ΔAUC</text>']
    body.append(f'<text x="{left}" y="42" class="subtitle">Incremental change from the previous model</text>')
    for i, row in plot_df.iterrows():
        y = top + (i - 1) * 46
        w = max(0, row["delta_auc"]) / max_val * plot_w
        color = "#59a14f" if row["delta_auc"] >= 0 else "#e15759"
        body.append(f'<text x="20" y="{y+18}" class="label">{html.escape(row["group"])}</text>')
        body.append(f'<rect x="{left}" y="{y}" width="{w}" height="24" fill="{color}" opacity="0.8"/>')
        body.append(f'<text x="{left+w+8}" y="{y+17}" class="small">{row["delta_auc"]:+.4f}</text>')
    write_svg(output_dir / "feature_group_contribution_auc.svg", width, height, "\n".join(body))


def reliability_metrics(group: pd.DataFrame) -> pd.Series:
    y = group["card"].to_numpy(float)
    p = group["expected_card_probability"].to_numpy(float)
    return pd.Series(
        {
            "fouls": len(group),
            "cards": int(y.sum()),
            "observed_rate": round(float(y.mean()), 4) if len(y) else np.nan,
            "predicted_mean": round(float(p.mean()), 4) if len(p) else np.nan,
            "log_loss": round(log_loss(y, p), 5) if len(y) else np.nan,
            "auc": round(auc_score(y, p), 5) if len(y) and len(set(y)) > 1 else np.nan,
            "brier": round(brier_score(y, p), 5) if len(y) else np.nan,
        }
    )


def plot_reliability(preds: pd.DataFrame, output_dir: Path) -> None:
    frames = []
    for group_col in ["stage_category", "game_state"]:
        table = preds.groupby(group_col).apply(reliability_metrics, include_groups=False).reset_index()
        table.insert(0, "group_type", group_col)
        table = table.rename(columns={group_col: "group"})
        frames.append(table)
    tmp = preds.copy()
    tmp["competition_phase"] = tmp["stage_category"].where(tmp["stage_category"].eq("Group"), "Knockout")
    table = tmp.groupby("competition_phase").apply(reliability_metrics, include_groups=False).reset_index()
    table.insert(0, "group_type", "competition_phase")
    table = table.rename(columns={"competition_phase": "group"})
    frames.append(table)
    reliability = pd.concat(frames, ignore_index=True)
    reliability.to_csv(output_dir / "reliability_by_group.csv", index=False)

    plot_df = reliability[reliability["group_type"].isin(["stage_category", "game_state"])].copy()
    width, height = 760, 470
    left, top, plot_w, plot_h = 170, 45, 500, 330
    max_loss = max(plot_df["log_loss"].max(), 0.001)
    body = [f'<text x="{left}" y="26" class="title">Reliability by Group: Log Loss</text>']
    body.append(f'<text x="{left}" y="42" class="subtitle">Lower is better; groups are from the held-out match split</text>')
    for i, row in plot_df.sort_values("log_loss").iterrows():
        idx = list(plot_df.sort_values("log_loss").index).index(i)
        y = top + idx * 25
        w = row["log_loss"] / max_loss * plot_w
        body.append(f'<text x="18" y="{y+15}" class="small">{html.escape(str(row["group_type"]))}: {html.escape(str(row["group"]))}</text>')
        body.append(f'<rect x="{left}" y="{y}" width="{w}" height="16" fill="#4e79a7" opacity="0.75"/>')
        body.append(f'<text x="{left+w+6}" y="{y+13}" class="small">{row["log_loss"]:.3f}</text>')
    write_svg(output_dir / "reliability_by_group_log_loss.svg", width, height, "\n".join(body))


def plot_heatmaps(preds: pd.DataFrame, output_dir: Path) -> None:
    data = preds.dropna(subset=["location_x", "location_y"]).copy()
    x_bins = np.linspace(0, 120, 13)
    y_bins = np.linspace(0, 80, 9)
    data["x_bin"] = pd.cut(data["location_x"], x_bins, include_lowest=True, labels=False)
    data["y_bin"] = pd.cut(data["location_y"], y_bins, include_lowest=True, labels=False)
    grid = (
        data.groupby(["x_bin", "y_bin"])
        .agg(
            fouls=("foul_id", "count"),
            predicted_mean=("expected_card_probability", "mean"),
            observed_rate=("card", "mean"),
        )
        .reset_index()
    )
    grid.to_csv(output_dir / "heatmap_grid.csv", index=False)

    def draw(value_col: str, filename: str, title: str) -> None:
        width, height = 780, 540
        left, top, field_w, field_h = 70, 70, 600, 400
        max_val = max(grid[value_col].max(), 0.001)
        body = [f'<text x="{left}" y="35" class="title">{title}</text>']
        body.append(f'<text x="{left}" y="52" class="subtitle">Held-out fouls binned by StatsBomb x/y location</text>')
        body.append(f'<rect x="{left}" y="{top}" width="{field_w}" height="{field_h}" fill="#fbfbfb" stroke="#333"/>')
        cell_w = field_w / 12
        cell_h = field_h / 8
        for _, row in grid.iterrows():
            x = left + row["x_bin"] * cell_w
            y = top + row["y_bin"] * cell_h
            intensity = row[value_col] / max_val
            red = int(255 * intensity)
            blue = int(180 * (1 - intensity))
            body.append(f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="rgb({red},80,{blue})" opacity="0.75"/>')
        body.append(f'<rect x="{left}" y="{top}" width="{field_w}" height="{field_h}" fill="none" stroke="#333"/>')
        body.append(f'<line x1="{left+field_w/2}" y1="{top}" x2="{left+field_w/2}" y2="{top+field_h}" stroke="#333" opacity="0.55"/>')
        body.append(f'<circle cx="{left+field_w/2}" cy="{top+field_h/2}" r="45" fill="none" stroke="#333" opacity="0.45"/>')
        body.append(f'<rect x="{left}" y="{top+field_h*0.25}" width="{field_w*0.15}" height="{field_h*0.5}" fill="none" stroke="#333" opacity="0.45"/>')
        body.append(f'<rect x="{left+field_w*0.85}" y="{top+field_h*0.25}" width="{field_w*0.15}" height="{field_h*0.5}" fill="none" stroke="#333" opacity="0.45"/>')
        for tick in [0, 30, 60, 90, 120]:
            x = left + tick / 120 * field_w
            body.append(f'<line x1="{x}" y1="{top+field_h}" x2="{x}" y2="{top+field_h+5}" class="axis"/>')
            body.append(f'<text x="{x-10}" y="{top+field_h+22}" class="small">{tick}</text>')
        for tick in [0, 20, 40, 60, 80]:
            y = top + tick / 80 * field_h
            body.append(f'<line x1="{left-5}" y1="{y}" x2="{left}" y2="{y}" class="axis"/>')
            body.append(f'<text x="{left-35}" y="{y+4}" class="small">{tick}</text>')
        body.append(f'<text x="{left+field_w/2-18}" y="{top+field_h+45}" class="label">x</text>')
        body.append(f'<text x="{left-54}" y="{top+field_h/2}" class="label" transform="rotate(-90 {left-54},{top+field_h/2})">y</text>')
        add_heatmap_legend(body, left + field_w + 25, top + 35, 70, max_val, value_col.replace("_", " "))
        body.append(f'<text x="{left}" y="{top+field_h+68}" class="small">Darker red = higher value. Cells use only held-out test fouls.</text>')
        write_svg(output_dir / filename, width, height, "\n".join(body))

    draw("predicted_mean", "heatmap_predicted_probability.svg", "Predicted Card Probability Heatmap")
    draw("observed_rate", "heatmap_observed_card_rate.svg", "Observed Card Rate Heatmap")


def plot_expected_observed_matrix(preds: pd.DataFrame, output_dir: Path) -> None:
    threshold = float(preds["card"].mean())
    data = preds.copy()
    data["expected_bucket"] = np.where(data["expected_card_probability"] >= threshold, "High P(card)", "Low P(card)")
    data["observed_bucket"] = np.where(data["card"] == 1, "Card", "No card")
    matrix = (
        data.groupby(["expected_bucket", "observed_bucket"])
        .agg(fouls=("foul_id", "count"), mean_prediction=("expected_card_probability", "mean"))
        .reset_index()
    )
    matrix["threshold"] = threshold
    matrix.to_csv(output_dir / "expected_observed_matrix.csv", index=False)

    width, height = 560, 420
    left, top, cell_w, cell_h = 130, 90, 160, 110
    body = [f'<text x="90" y="35" class="title">Expected x Observed Matrix</text>']
    body.append(f'<text x="90" y="54" class="subtitle">High/low expected split uses the test-set card rate threshold</text>')
    body.append(f'<text x="{left+cell_w*0.65}" y="65" class="label">Observed</text>')
    body.append(f'<text x="20" y="{top+cell_h}" class="label" transform="rotate(-90 20,{top+cell_h})">Expected</text>')
    cols = ["No card", "Card"]
    rows = ["Low P(card)", "High P(card)"]
    for j, col in enumerate(cols):
        body.append(f'<text x="{left+j*cell_w+50}" y="{top-15}" class="label">{col}</text>')
    for i, row_name in enumerate(rows):
        body.append(f'<text x="{left-105}" y="{top+i*cell_h+62}" class="label">{row_name}</text>')
        for j, col_name in enumerate(cols):
            rec = matrix[(matrix["expected_bucket"] == row_name) & (matrix["observed_bucket"] == col_name)]
            count = int(rec["fouls"].iloc[0]) if not rec.empty else 0
            surprise = (row_name == "Low P(card)" and col_name == "Card") or (row_name == "High P(card)" and col_name == "No card")
            color = "#e15759" if surprise else "#59a14f"
            x = left + j * cell_w
            y = top + i * cell_h
            body.append(f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{color}" opacity="0.35" stroke="#333"/>')
            body.append(f'<text x="{x+62}" y="{y+58}" class="title">{count}</text>')
            body.append(f'<text x="{x+48}" y="{y+82}" class="small">fouls</text>')
    body.append(f'<text x="{left}" y="{height-35}" class="small">High threshold = test-set card rate ({threshold:.3f}). Red cells are surprises.</text>')
    write_svg(output_dir / "expected_observed_matrix.svg", width, height, "\n".join(body))


def build_visuals(output_dir: Path, metrics_df: pd.DataFrame, preds_df: pd.DataFrame) -> list[str]:
    visuals_dir = output_dir / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    preds = preds_df[preds_df["model"] == VISUAL_MODEL].copy()
    plot_probability_distribution(preds, visuals_dir)
    plot_calibration(preds, visuals_dir)
    plot_residual_histogram(preds, visuals_dir)
    save_biggest_errors(preds, visuals_dir)
    plot_feature_group_contribution(metrics_df, visuals_dir)
    plot_reliability(preds, visuals_dir)
    plot_heatmaps(preds, visuals_dir)
    plot_expected_observed_matrix(preds, visuals_dir)
    return sorted(str(path) for path in visuals_dir.iterdir() if path.is_file())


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


def write_report(path: Path, metrics: pd.DataFrame, train_matches: set[int], test_matches: set[int], visual_files: list[str] | None = None) -> None:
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
    if visual_files:
        lines += [
            "",
            "## Visual Outputs",
            "",
            "The visual diagnostics use `model_6_advantage`, the most complete baseline model.",
            "",
        ]
        for file_path in visual_files:
            rel = Path(file_path).relative_to(path.parent)
            lines.append(f"- `{rel}`")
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
    visual_files = build_visuals(output_dir, metrics_df, preds_df)
    report_path = output_dir / "baseline_decision_models_report.md"
    write_report(report_path, metrics_df, train_matches, test_matches, visual_files)
    summary = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "target": "card",
        "visual_model": VISUAL_MODEL,
        "visual_outputs": visual_files,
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
