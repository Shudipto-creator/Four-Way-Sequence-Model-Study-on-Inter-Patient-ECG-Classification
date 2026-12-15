#!/usr/bin/env bash
set -euo pipefail

CONFIG="\${1:-configs/base.yaml}"
TIER="\${2:-}"
if [[ -z "$TIER" ]]; then
  echo "Usage: bash scripts/run_all.sh configs/base.yaml A|B|C"
  echo "Select the tier only after measuring epoch time and documenting the budget at G4."
  exit 2
fi
if [[ "$TIER" != "A" && "$TIER" != "B" && "$TIER" != "C" ]]; then
  echo "Tier must be A, B, or C."
  exit 2
fi

python scripts/select_learning_rates.py --config "$CONFIG"

if [[ "$TIER" == "A" ]]; then
  WINDOWS=(0.8 3 6 12)
  SEEDS=(0 1 2 3 4)
elif [[ "$TIER" == "B" ]]; then
  WINDOWS=(0.8 3 12)
  SEEDS=(0 1 2)
else
  WINDOWS=(0.8 6)
  SEEDS=(0 1 2)
fi

for WINDOW in "\${WINDOWS[@]}"; do
  for MODEL in bilstm transformer mamba hybrid; do
    for SEED in "\${SEEDS[@]}"; do
      RUN_ID="mitbih_\${MODEL}_\${WINDOW}s_seed\${SEED}_strict_subject_full"
      if [[ -f results/runs.csv ]] && grep -q "^$RUN_ID," results/runs.csv; then
        echo "Skipping completed run $RUN_ID"
        continue
      fi
      python scripts/run_experiment.py --config "$CONFIG" --model "$MODEL" --window "$WINDOW" --seed "$SEED"
    done
  done
done

python scripts/profile_efficiency.py --config "$CONFIG" --mode synthetic
for MODEL in mamba transformer hybrid bilstm; do
  python scripts/run_probe.py --config "$CONFIG" --model "$MODEL"
done
python scripts/make_tables.py
python scripts/make_figures.py
