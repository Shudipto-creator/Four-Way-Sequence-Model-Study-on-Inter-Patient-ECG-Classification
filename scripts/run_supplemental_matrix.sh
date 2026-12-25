#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/base.yaml}"
SUPPLEMENTAL_CONFIG="${2:-configs/supplemental.yaml}"

python scripts/check_supplemental_gates.py \
  --config "$CONFIG" \
  --supplemental-config "$SUPPLEMENTAL_CONFIG"
# Validate all primary Tier A archives and beat identities before any supplemental fit.
python scripts/analyze_supplemental.py \
  --config "$CONFIG" \
  --supplemental-config "$SUPPLEMENTAL_CONFIG" \
  --validate-primary-only

WINDOWS=(0.8 3 6 12)
SEEDS=(0 1 2 3 4)

# Both waveform baselines are fitted at all four registered contexts.
for MODEL in multiscale_cnn multiscale_cnn_rr; do
  for WINDOW in "${WINDOWS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      python scripts/run_supplemental.py \
        --config "$CONFIG" \
        --supplemental-config "$SUPPLEMENTAL_CONFIG" \
        --model "$MODEL" \
        --window "$WINDOW" \
        --seed "$SEED"
    done
  done
done

# The RR only diagnostic receives no waveform and is fitted once per seed.
for SEED in "${SEEDS[@]}"; do
  python scripts/run_supplemental.py \
    --config "$CONFIG" \
    --supplemental-config "$SUPPLEMENTAL_CONFIG" \
    --model rr_only \
    --window 3 \
    --seed "$SEED"
done

python scripts/profile_supplemental.py \
  --config "$CONFIG" \
  --supplemental-config "$SUPPLEMENTAL_CONFIG"

python scripts/analyze_supplemental.py \
  --config "$CONFIG" \
  --supplemental-config "$SUPPLEMENTAL_CONFIG"
