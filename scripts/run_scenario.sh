#!/usr/bin/env bash
# Robustness runs (note.md items 1, 3, 9): the full pipeline on another dataset, in its own folders, so the main
# results in data/, artifacts/ and reports/ are never touched.
#   scripts/run_scenario.sh <name> <config> [data_seed]
#   e.g. scripts/run_scenario.sh strong_signal configs/scenario_strong_signal.toml
#        scripts/run_scenario.sh seed_7 configs/default.toml 7
# Trains the tabular baselines and the three main temporal variants (no Phase 4 search, to keep it ~5 min).
set -euo pipefail
name=$1 cfg=$2 seed=${3:-}
raw=data/scenarios/$name/raw proc=data/scenarios/$name/processed
art=artifacts/scenarios/$name rep=reports/scenarios/$name
mkdir -p "$rep"
py() { uv run python -W ignore "$@"; }

py scripts/generate_data.py --config "$cfg" ${seed:+--seed "$seed"} --out "$raw"
py scripts/validate_data.py --data "$raw"
py scripts/build_graph.py --raw "$raw" --out "$proc" --config "$cfg" --reports "$rep"
py scripts/train.py --processed "$proc" --raw "$raw" --config "$cfg" --out "$art" --analytics "$rep/graph_analytics.csv" \
   --models logreg xgboost temporal --feature-sets tabular --variants hgt_only hgt_gru gru_no_graph
py scripts/evaluate.py --artifacts "$art" --processed "$proc" --analytics "$rep/graph_analytics.csv" --reports "$rep"
py scripts/evaluate_temporal.py --artifacts "$art" --processed "$proc" --raw "$raw" --reports "$rep"
echo "scenario $name done"
