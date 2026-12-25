#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/base.yaml}"
TIER="${2:-}"

if [[ -z "$TIER" ]]; then
  echo "Usage: bash scripts/run_all.sh configs/base.yaml A|B|C"
  echo "Measure and approve G4 on the exact code revision before starting."
  exit 2
fi
if [[ "$TIER" != "A" && "$TIER" != "B" && "$TIER" != "C" ]]; then
  echo "Tier must be A, B, or C."
  exit 2
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "Configuration not found: $CONFIG"
  exit 2
fi

RAW_ROOT="$(python - "$CONFIG" <<'PY'
import sys
from ecgstudy.utils import load_yaml
print(load_yaml(sys.argv[1])["paths"]["raw_data"])
PY
)"
PROCESSED_ROOT="$(python - "$CONFIG" <<'PY'
import sys
from ecgstudy.utils import load_yaml
print(load_yaml(sys.argv[1])["paths"]["processed_data"])
PY
)"
RESULTS_ROOT="$(python - "$CONFIG" <<'PY'
import sys
from ecgstudy.utils import load_yaml
print(load_yaml(sys.argv[1])["paths"]["results"])
PY
)"
MITBIH_ROOT="$RAW_ROOT/mitbih"
PTBXL_ROOT="$RAW_ROOT/ptbxl"
PROTOCOL="$(python - "$CONFIG" <<'PY'
import sys
from ecgstudy.utils import load_yaml
print(load_yaml(sys.argv[1]).get("protocol", "strict_subject"))
PY
)"

python scripts/migrate_result_ledgers.py --config "$CONFIG" --results "$RESULTS_ROOT"

if [[ ! -f "$MITBIH_ROOT/100.hea" ]]; then
  echo "MIT-BIH source records are missing. Downloading the open PhysioNet database."
  python scripts/download_data.py --config "$CONFIG" --dataset mitbih
fi
MANIFEST_PATH="$PROCESSED_ROOT/manifest_$PROTOCOL.json"
REPROCESS_REQUIRED=0
if [[ ! -f "$MANIFEST_PATH" ]]; then
  REPROCESS_REQUIRED=1
else
  python - "$MANIFEST_PATH" <<'PY' || REPROCESS_REQUIRED=1
import json
import sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not manifest.get("raw_file_sha256"):
    raise SystemExit(1)
PY
fi
if [[ "$REPROCESS_REQUIRED" == "1" ]]; then
  echo "Preprocessing MIT-BIH with raw source hashes for data provenance."
  python scripts/preprocess.py --config "$CONFIG" --protocol "$PROTOCOL"
fi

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
  TEST_PROBE_DISTANCES=(8 128)
fi

G1_PATH="$RESULTS_ROOT/gates/G1_data_approval.json"
if [[ ! -f "$G1_PATH" ]]; then
  echo "G1 requires human review of the processed patient split and class support."
  echo "Review the processed index and manifest, then run:"
  echo "python scripts/approve_data_pipeline.py --config \"$CONFIG\" --reason \"Describe the split, exclusions, and class support reviewed.\""
  exit 2
fi

python scripts/check_parameter_match.py --config "$CONFIG"
python scripts/single_batch_overfit.py --config "$CONFIG"

python - "$CONFIG" "$TIER" "$RESULTS_ROOT" <<'PY'
import json
import sys
from pathlib import Path
from ecgstudy.utils import get_git_commit, sha256_file

config_path, requested_tier, results_root = sys.argv[1:]
gate_path = Path(results_root) / "gates" / "G4_compute_budget.json"
if not gate_path.is_file():
    raise SystemExit(
        "G4 timing report is missing. Run scripts/measure_baseline.py, "
        "review the measured budget, then scripts/approve_compute_tier.py."
    )
report = json.loads(gate_path.read_text(encoding="utf-8"))
if report.get("status") != "approved_after_measured_budget_review":
    raise SystemExit("G4 has not been explicitly approved.")
if report.get("approved_tier") != requested_tier:
    raise SystemExit("Requested tier does not match the G4 approved tier.")
if report.get("git_commit") != get_git_commit():
    raise SystemExit("G4 was measured on a different source revision. Rerun G4.")
if report.get("config_sha256") != sha256_file(config_path):
    raise SystemExit("G4 was measured with a different config. Rerun G4.")
required = {"bilstm", "transformer", "mamba", "hybrid"}
if set(report.get("models", {})) != required:
    raise SystemExit("G4 must include all four registered model families.")
for name, result in report["models"].items():
    if not result.get("epoch_time_s") or result["epoch_time_s"] <= 0:
        raise SystemExit(f"G4 has no valid epoch timing for {name}.")
    if result.get("peak_allocated_mb") is None:
        raise SystemExit(f"G4 has no measured GPU memory for {name}.")
print("G4 approved tier, code revision, config, timing and GPU memory verified.")
PY


python scripts/check_supplemental_gates.py --config "$CONFIG" --supplemental-config "configs/supplemental.yaml"
python scripts/select_learning_rates.py --config "$CONFIG"

for WINDOW in "${WINDOWS[@]}"; do
  for MODEL in bilstm transformer mamba hybrid; do
    for SEED in "${SEEDS[@]}"; do
      RUN_ID="mitbih_${MODEL}_${WINDOW}s_seed${SEED}_${PROTOCOL}_full"
      RESUME_STATUS="$(python scripts/check_run_resume.py --config "$CONFIG" --results "$RESULTS_ROOT" --run-id "$RUN_ID")"
      if [[ "$RESUME_STATUS" == "complete" ]]; then
        echo "Skipping verified completed run $RUN_ID"
        continue
      elif [[ "$RESUME_STATUS" != "new" ]]; then
        echo "Unexpected resume status for $RUN_ID: $RESUME_STATUS"
        exit 2
      fi
      python scripts/run_experiment.py --config "$CONFIG" --model "$MODEL" --window "$WINDOW" --seed "$SEED"
    done
  done
done

if [[ "$TIER" != "C" && ! -f "$PTBXL_ROOT/ptbxl_database.csv" ]]; then
  echo "PTB-XL source files are missing. Downloading the registered release."
  python scripts/download_data.py --config "$CONFIG" --dataset ptbxl
fi

if [[ "$TIER" != "C" ]]; then
  for RATE in "${PTB_RATES[@]}"; do
    for MODEL in bilstm transformer mamba hybrid; do
      for SEED in "${SEEDS[@]}"; do
        RUN_ID="ptbxl_${MODEL}_${RATE}hz_seed${SEED}"
        RESUME_STATUS="$(python scripts/check_run_resume.py --config "$CONFIG" --results "$RESULTS_ROOT" --run-id "$RUN_ID" --dataset "PTB-XL")"
        if [[ "$RESUME_STATUS" == "complete" ]]; then
          echo "Skipping verified completed PTB XL run $RUN_ID"
          continue
        elif [[ "$RESUME_STATUS" != "new" ]]; then
          echo "Unexpected PTB XL resume status for $RUN_ID: $RESUME_STATUS"
          exit 2
        fi
        python scripts/run_ptbxl.py --config "$CONFIG" --model "$MODEL" --sampling-rate "$RATE" --seed "$SEED"
      done
    done
  done
fi

python scripts/profile_efficiency.py --config "$CONFIG" --mode real --windows "${WINDOWS[@]}" --batches 1 32
python scripts/profile_efficiency.py --config "$CONFIG" --mode synthetic --models bilstm transformer mamba hybrid --attention-backends naive sdpa

for MODEL in bilstm transformer mamba hybrid; do
  for SEED in "${SEEDS[@]}"; do
    python scripts/run_probe.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" \
      --train-distances "${TRAIN_PROBE_DISTANCES[@]}" \
      --test-distances "${TEST_PROBE_DISTANCES[@]}"
    if [[ "$MODEL" == "hybrid" ]]; then
      for VARIANT in local_only summary_only no_gate mamba_only attention_only; do
        python scripts/run_probe.py --config "$CONFIG" --model hybrid --variant "$VARIANT" --seed "$SEED" \
          --train-distances "${TRAIN_PROBE_DISTANCES[@]}" \
          --test-distances "${TEST_PROBE_DISTANCES[@]}"
      done
    fi
  done
done

if [[ "$TIER" == "A" ]]; then
  python scripts/run_ablations.py --config "$CONFIG" --window 3 --seeds "${SEEDS[@]}" \
    --variants local_only summary_only no_gate mamba_only attention_only \
    --local-radii 8 32 64 --summary-tokens 8 128 --gates scalar --summary-pools max
elif [[ "$TIER" == "B" ]]; then
  python scripts/run_ablations.py --config "$CONFIG" --window 3 --seeds "${SEEDS[@]}" \
    --variants local_only summary_only no_gate mamba_only attention_only
fi

if [[ "$TIER" != "C" ]]; then
  python scripts/run_registered_ablation_matrix.py --config "$CONFIG" --tier "$TIER" --seeds "${SEEDS[@]}"
fi
if [[ "$TIER" == "A" ]]; then
  bash scripts/run_supplemental_matrix.sh "$CONFIG" "configs/supplemental.yaml"
else
  echo "Skipping supplemental comparisons for reduced tiers."
  echo "The combined analysis requires the complete Tier A primary matrix with four windows and five seeds."
fi
python scripts/statistical_analysis.py --results "$RESULTS_ROOT"
python scripts/analyze_ablations.py --results "$RESULTS_ROOT"
python scripts/analyze_probe.py --results "$RESULTS_ROOT"
python scripts/evaluate_hypotheses.py --config "$CONFIG" --results "$RESULTS_ROOT"
python scripts/make_interpretability.py --config "$CONFIG" --results "$RESULTS_ROOT"
python scripts/make_tables.py --results "$RESULTS_ROOT" --config "$CONFIG"
python scripts/make_figures.py --results "$RESULTS_ROOT" --config "$CONFIG"

echo "Experiment matrix completed for tier $TIER."
echo "Review the generated artifacts before writing any result claims."
