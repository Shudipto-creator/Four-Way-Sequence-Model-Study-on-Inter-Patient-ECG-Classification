#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/base.yaml}"
TIER="${2:-}"

if [[ -z "$TIER" || ( "$TIER" != "A" && "$TIER" != "B" && "$TIER" != "C" ) ]]; then
  echo "Usage: bash scripts/run_supplemental_matrix.sh configs/base.yaml A|B|C"
  exit 2
fi
python scripts/check_supplemental_gates.py --config "$CONFIG" --tier "$TIER"

if [[ "$TIER" == "A" ]]; then
  WINDOWS=(0.8 3 6 12)
  SEEDS=(0 1 2 3 4)
elif [[ "$TIER" == "B" ]]; then
  WINDOWS=(0.8 3 12)
  SEEDS=(0 1 2)
else
  # Include the three second reference so the RR only control has a
  # matching waveform baseline in the same approved supplemental tier.
  WINDOWS=(0.8 3 6)
  SEEDS=(0 1 2)
fi

for MODEL in multiscale_cnn multiscale_cnn_rr; do
  for WINDOW in "${WINDOWS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      python scripts/run_supplemental.py --config "$CONFIG" --model "$MODEL" --window "$WINDOW" --seed "$SEED"
    done
  done
done

# RR only receives no waveform samples and has no waveform context length.
# Its registered reference run is three seconds, once for each selected seed.
for SEED in "${SEEDS[@]}"; do
  python scripts/run_supplemental.py --config "$CONFIG" --model rr_only --window 3 --seed "$SEED"
done

python scripts/analyze_supplemental.py --config "$CONFIG" --tier "$TIER"
