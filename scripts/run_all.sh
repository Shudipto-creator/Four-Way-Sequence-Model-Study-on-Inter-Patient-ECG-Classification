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
  PTB_RATES=(100 500)
  TRAIN_PROBE_DISTANCES=(2 8 32 128 512)
  TEST_PROBE_DISTANCES=(2 8 32 128 512 1024)
elif [[ "$TIER" == "B" ]]; then
  WINDOWS=(0.8 3 12)
  SEEDS=(0 1 2)
  PTB_RATES=(100)
  TRAIN_PROBE_DISTANCES=(8 32 128)
  TEST_PROBE_DISTANCES=(8 32 128 1024)
else
  WINDOWS=(0.8 6)
  SEEDS=(0 1 2)
  PTB_RATES=()
  TRAIN_PROBE_DISTANCES=(8 128)
  TEST_PROBE_DISTANCES=(8 128 1024)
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

if [[ "$TIER" != "C" ]]; then
for RATE in "\${PTB_RATES[@]}"; do
  for MODEL in bilstm transformer mamba hybrid; do
    for SEED in "\${SEEDS[@]}"; do
      RUN_ID="ptbxl_\${MODEL}_\${RATE}hz_seed\${SEED}"
      if [[ -f results/runs.csv ]] && grep -q "^$RUN_ID," results/runs.csv; then
        echo "Skipping completed run $RUN_ID"
        continue
      fi
      python scripts/run_ptbxl.py --config "$CONFIG" --model "$MODEL" --sampling-rate "$RATE" --seed "$SEED"
    done
  done
done

fi

python scripts/profile_efficiency.py --config "$CONFIG" --mode real --windows 0.8 3 6 12 --batches 1 32
python scripts/profile_efficiency.py --config "$CONFIG" --mode synthetic --models bilstm transformer_naive transformer mamba hybrid
for MODEL in mamba transformer hybrid bilstm; do
  python scripts/run_probe.py --config "$CONFIG" --model "$MODEL" --distances "\${PROBE_DISTANCES[@]}"
done
python scripts/statistical_analysis.py
python scripts/make_tables.py
python scripts/make_figures.py
