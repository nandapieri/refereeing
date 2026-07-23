# World Cup 2026 Refereeing

Refereeing analysis project built from StatsBomb data for the 2026 FIFA World Cup.

## Phase 1: Fouls Dataset

The `scripts/build_fouls_dataset.py` script creates a dataset where each row represents one `Foul Committed` event.

Inputs:

- `/Users/fernanda/Projetos/world-cup/data/raw/statsbomb/world_cup_2026/matches.json`
- `/Users/fernanda/Projetos/world-cup/data/raw/statsbomb/world_cup_2026/matches/<match_id>/v*/events.json`

Outputs:

- `outputs/refereeing/fouls_dataset.csv`
- `outputs/refereeing/fouls_dataset_summary.json`
- `outputs/refereeing/phase1/fouls_dataset_phase1.csv`
- `outputs/refereeing/phase1/fouls_dataset_phase1.csv.sha256`
- `outputs/refereeing/phase2/fouls_features_phase2.csv`
- `outputs/refereeing/phase2/fouls_features_phase2.csv.sha256`

To regenerate:

```bash
python scripts/build_fouls_dataset.py
```

Main fields:

- Identification: `foul_number`, `foul_id`, `event_id`, `match_id`, `event_index`
- Decision outcome: `card_type`, `yellow`, `red`, `second_yellow`, `no_card`, `card`
- Match context: `referee`, `stage`, `match_date`, `stadium`, `round`
- Expanded match context: `referee_id`, `referee_country`, `stage_id`, `stadium_id`, `stadium_country`, `attendance`, `neutral_ground`, `match_status_360`
- Current score: `home_score_before`, `away_score_before`, `score_diff`, `team_winning`, `team_drawing`, `team_losing`
- StatsBomb event fields: `minute`, `second`, `period`, `possession`, `play_pattern`, `counterpress`, `advantage`, `under_pressure`, `duration`, `location_x`, `location_y`

The current score is calculated from goals that occurred before each foul, ordered by `period` and `index`.

## Phase 2: Feature Engineering

The same script also creates the phase 2 feature dataset at `outputs/refereeing/phase2/fouls_features_phase2.csv`.

Location features:

- `pitch_third`: `defensive third`, `middle third`, `attacking third`
- `pitch_lane`: `central`, `half-space`, `wing`
- `distance_to_goal`: Euclidean distance to the attacking goal in StatsBomb pitch units

Time features:

- `time_bucket`: `0-15`, `16-30`, `31-45+`, `46-60`, `61-75`, `76-90+`, `ET`

Game-state features:

- `game_state`: `leading`, `drawing`, `trailing`
- `leading`, `drawing`, `trailing`
- `goal_difference`

Categorical features:

- `stage_category`: `Group`, `R32`, `R16`, `Quarter`, `Semi`, `3rd`, `Final`
- `card_category`: `no card`, `yellow`, `second yellow`, `red`
- `referee_name`
- `referee_country`

Location features are calculated from the committing team's attacking perspective. Away-team locations are flipped on the x-axis before assigning thirds and calculating distance to goal.

## Phase 3: Dataset Exploration

The `scripts/explore_fouls_dataset.py` script reads the phase 2 feature dataset and writes descriptive exploration outputs to `outputs/refereeing/phase3`.

To regenerate:

```bash
python scripts/explore_fouls_dataset.py
```

Outputs:

- `exploration_summary.json`
- `exploration_report.md`
- `cards_by_stage.csv`
- `cards_by_referee.csv`
- `cards_by_zone.csv`
- `cards_by_minute.csv`
- `top_card_locations.csv`
- `referee_advantage_rates.csv`
- `red_zones.csv`
- `bad_behaviour_group_vs_knockout.csv`

In phase 3, Bad Behaviour is measured as the card rate: cards divided by fouls.

## Phase 4: 360 Exploration

The `scripts/explore_360_fouls.py` script joins the phase 2 foul feature dataset with StatsBomb 360 freeze frames.

To regenerate:

```bash
python scripts/explore_360_fouls.py
```

Outputs:

- `outputs/refereeing/phase4_360/fouls_360_features.csv`
- `outputs/refereeing/phase4_360/360_exploration_summary.json`
- `outputs/refereeing/phase4_360/360_exploration_report.md`
- `outputs/refereeing/phase4_360/360_by_card_category.csv`
- `outputs/refereeing/phase4_360/360_by_zone.csv`
- `outputs/refereeing/phase4_360/360_by_stage.csv`
- `outputs/refereeing/phase4_360/360_by_referee.csv`
- `outputs/refereeing/phase4_360/red_card_360_context.csv`

The phase 4 dataset adds visibility/context proxies such as visible players, local player density, players within 5/10/15 StatsBomb units, nearest visible opponent, StatsBomb's nearest defender distance, defenders on the goal side of the actor, line-broken proxy, last-defender proxy, and free-space proxy.

These features describe what is available in the 360 freeze frame, not the referee's literal field of view. Teammate/opponent labels are relative to the event actor, so attacker/defender interpretations should be treated as proxies and checked against video before strong claims.

## Phase 5: Hypothesis Generation

The `scripts/generate_hypotheses.py` script reads the phase 4 360 feature dataset and writes an exploratory hypothesis report.

To regenerate:

```bash
python scripts/generate_hypotheses.py
```

Outputs:

- `outputs/refereeing/phase5_hypotheses/hypotheses_report.md`
- `outputs/refereeing/phase5_hypotheses/hypotheses_summary.json`
- `outputs/refereeing/phase5_hypotheses/card_vs_no_card_numeric.csv`
- `outputs/refereeing/phase5_hypotheses/card_vs_no_card_categorical.csv`
- `outputs/refereeing/phase5_hypotheses/card_associations.csv`
- `outputs/refereeing/phase5_hypotheses/foul_clusters.csv`
- `outputs/refereeing/phase5_hypotheses/cluster_profiles.csv`

Phase 5 uses descriptive comparisons for card vs no-card fouls, simple k-means clustering for exploratory foul profiles, and association metrics including Cramer's V, Spearman rank correlation, and mutual information. The clustering is exploratory only and is not intended as a publishable model.

## Phase 5.1: Decision Process Exploration

The `scripts/explore_decision_process.py` script tests simple interaction rules for card decisions.

To regenerate:

```bash
python scripts/explore_decision_process.py
```

Outputs:

- `outputs/refereeing/phase5_1_decision_process/decision_process_report.md`
- `outputs/refereeing/phase5_1_decision_process/decision_process_summary.json`
- `outputs/refereeing/phase5_1_decision_process/question_rules.csv`
- `outputs/refereeing/phase5_1_decision_process/counterpress_contexts.csv`
- `outputs/refereeing/phase5_1_decision_process/interaction_grid.csv`

Phase 5.1 asks whether weak single-variable signals become stronger in context, such as late fouls plus counterpress, trailing plus counterpress, low-space situations with few defenders goal side, and central fouls with line-broken context.

## Phase 5.2: All Pairwise Interactions

The `scripts/generate_all_interactions.py` script creates binary flags and calculates every pairwise interaction.

To regenerate:

```bash
python scripts/generate_all_interactions.py
```

Outputs:

- `outputs/refereeing/phase5_2_all_interactions/all_interactions_report.md`
- `outputs/refereeing/phase5_2_all_interactions/all_interactions_summary.json`
- `outputs/refereeing/phase5_2_all_interactions/single_flags.csv`
- `outputs/refereeing/phase5_2_all_interactions/binary_flags_matrix.csv`
- `outputs/refereeing/phase5_2_all_interactions/all_pairwise_interactions.csv`
- `outputs/refereeing/phase5_2_all_interactions/interactions_ranked_by_lift.csv`
- `outputs/refereeing/phase5_2_all_interactions/interactions_ranked_by_incremental_lift.csv`

For each pair `A+B`, the script compares `P(card | A)`, `P(card | B)`, and `P(card | A+B)`. The key incremental field is `incremental_lift_vs_best_single`, which measures how much the pair adds beyond the stronger individual flag.

## Phase 5.3: Interaction Stress Tests

The `scripts/stress_test_interactions.py` script takes the most promising interactions from phase 5.2 and tries to weaken them with simple model checks.

To regenerate:

```bash
python scripts/stress_test_interactions.py
```

Outputs:

- `outputs/refereeing/phase5_3_stress_tests/stress_test_report.md`
- `outputs/refereeing/phase5_3_stress_tests/stress_test_summary.json`
- `outputs/refereeing/phase5_3_stress_tests/tested_interactions.csv`
- `outputs/refereeing/phase5_3_stress_tests/logistic_interaction_coefficients.csv`
- `outputs/refereeing/phase5_3_stress_tests/shallow_tree_split_scan.csv`
- `outputs/refereeing/phase5_3_stress_tests/gam_like_shape_scan.csv`
- `outputs/refereeing/phase5_3_stress_tests/interaction_stress_test_verdicts.csv`

Because modeling libraries are not installed in the local environment, phase 5.3 uses lightweight NumPy/Pandas implementations: logistic regression with main effects, a shallow high-card leaf scan, and a GAM-like additive bin scan. These are stress tests for hypothesis generation, not publishable models.

## Phase 5.4: Decision Framework

The `scripts/build_decision_framework.py` script defines the moment-of-foul decision space for future modeling.

To regenerate:

```bash
python scripts/build_decision_framework.py
```

Outputs:

- `outputs/refereeing/phase5_4_decision_framework/decision_framework_report.md`
- `outputs/refereeing/phase5_4_decision_framework/decision_framework_summary.json`
- `outputs/refereeing/phase5_4_decision_framework/decision_matrix.csv`

Phase 5.4 separates features into Time, Match, Game State, Spatial, Tactical, Freeze Frame, Foul Context, and Outcome groups. It marks which variables are available to the referee at the moment of the foul and which should be excluded as leakage. The recommended operational target is binary `card`, while `disciplinary_decision` is reserved as the future multiclass label for `no_card`, `yellow`, `second_yellow`, and `red`.

## Phase 6: Baseline Decision Models

The `scripts/build_baseline_decision_models.py` script builds cumulative baseline models for expected card probability.

To regenerate:

```bash
python scripts/build_baseline_decision_models.py
```

Outputs:

- `outputs/refereeing/phase6_baseline_models/baseline_decision_models_report.md`
- `outputs/refereeing/phase6_baseline_models/baseline_decision_models_summary.json`
- `outputs/refereeing/phase6_baseline_models/model_metrics.csv`
- `outputs/refereeing/phase6_baseline_models/test_predictions.csv`
- `outputs/refereeing/phase6_baseline_models/match_split.json`

The target is binary `card`. Models are evaluated with log loss, AUC, and Brier score using a train/test split by `match_id` to avoid leakage between fouls from the same match. Baseline models exclude post-foul outcomes, final match outcomes, and referee identity.
