import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_hypotheses.py"
SPEC = importlib.util.spec_from_file_location("evaluate_hypotheses", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load hypothesis evaluator from {SCRIPT_PATH}")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

h5c_noninferiority_verdict = MODULE.h5c_noninferiority_verdict
h5a_noninferiority_verdict = MODULE.h5a_noninferiority_verdict


def crossed_row(
    model_a="hybrid",
    model_b="mamba",
    ci_low=-0.005,
    ci_high=0.004,
    seed_ids="0,1,2,3,4",
    n_seeds=5,
    protocol="strict_subject",
):
    return {
        "protocol": protocol,
        "window_s": 12.0,
        "model_a": model_a,
        "model_b": model_b,
        "variant_a": "full",
        "variant_b": "full",
        "difference": (ci_low + ci_high) / 2,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "seed_ids": seed_ids,
        "n_seeds": n_seeds,
        "n_groups": 21,
        "interval_type": "paired crossed patient and training-seed percentile bootstrap",
        "confidence": 0.95,
        "n_resamples": 2000,
    }


def test_h5c_confirms_only_when_full_seed_crossed_lower_bound_clears_margin():
    status, _ = h5c_noninferiority_verdict(
        pd.DataFrame([crossed_row()]), [0, 1, 2, 3, 4], margin=0.01
    )
    assert status == "confirmed"


def test_h5c_rejects_when_crossed_upper_bound_is_below_negative_margin():
    status, _ = h5c_noninferiority_verdict(
        pd.DataFrame([crossed_row(ci_low=-0.025, ci_high=-0.015)]),
        [0, 1, 2, 3, 4],
        margin=0.01,
    )
    assert status == "rejected"


def test_h5c_is_inconclusive_when_crossed_interval_does_not_clear_margin():
    status, _ = h5c_noninferiority_verdict(
        pd.DataFrame([crossed_row(ci_low=-0.015, ci_high=0.003)]),
        [0, 1, 2, 3, 4],
        margin=0.01,
    )
    assert status == "inconclusive"


def test_h5c_requires_every_pre_registered_seed():
    status, evidence = h5c_noninferiority_verdict(
        pd.DataFrame([crossed_row(seed_ids="0,1,2", n_seeds=3)]),
        [0, 1, 2, 3, 4],
        margin=0.01,
    )
    assert status == "inconclusive"
    assert "Reduced seed tiers are exploratory" in evidence


def test_h5c_correctly_orients_mamba_minus_hybrid_intervals():
    status, _ = h5c_noninferiority_verdict(
        pd.DataFrame([crossed_row(
            model_a="mamba",
            model_b="hybrid",
            ci_low=-0.004,
            ci_high=0.005,
        )]),
        [0, 1, 2, 3, 4],
        margin=0.01,
    )
    assert status == "confirmed"


def test_h5c_ignores_conventional_record_protocol_for_primary_inference():
    status, _ = h5c_noninferiority_verdict(
        pd.DataFrame([crossed_row(protocol="canonical_record")]),
        [0, 1, 2, 3, 4],
        margin=0.01,
    )
    assert status == "not_evaluated"


def test_h5c_rejects_patient_only_intervals_for_noninferiority():
    row = crossed_row()
    row["interval_type"] = "patient cluster bootstrap with fixed seeds"
    status, _ = h5c_noninferiority_verdict(
        pd.DataFrame([row]), [0, 1, 2, 3, 4], margin=0.01
    )
    assert status == "not_evaluated"


def test_h5c_rejects_missing_seed_metadata():
    row = crossed_row()
    row.pop("seed_ids")
    with pytest.raises(ValueError, match="missing fields"):
        h5c_noninferiority_verdict(
            pd.DataFrame([row]), [0, 1, 2, 3, 4], margin=0.01
        )



def test_h5c_rejects_wrong_confidence_level():
    row = crossed_row()
    row["confidence"] = 0.90
    status, evidence = h5c_noninferiority_verdict(
        pd.DataFrame([row]), [0, 1, 2, 3, 4],
        margin=0.01, expected_confidence=0.95,
    )
    assert status == "not_evaluated"
    assert "registered 0.950 confidence level" in evidence


def test_h5c_rejects_too_few_bootstrap_resamples():
    row = crossed_row()
    row["n_resamples"] = 500
    status, evidence = h5c_noninferiority_verdict(
        pd.DataFrame([row]), [0, 1, 2, 3, 4],
        margin=0.01, minimum_resamples=2000,
    )
    assert status == "not_evaluated"
    assert "at least 2000" in evidence



def test_h5c_rejects_duplicate_seed_ids():
    status, evidence = h5c_noninferiority_verdict(
        pd.DataFrame([crossed_row(seed_ids="0,1,2,3,3", n_seeds=5)]),
        [0, 1, 2, 3, 4],
        margin=0.01,
    )
    assert status == "inconclusive"
    assert "exactly once" in evidence


def test_h5c_rejects_duplicate_comparison_rows():
    row = crossed_row()
    status, evidence = h5c_noninferiority_verdict(
        pd.DataFrame([row, row]),
        [0, 1, 2, 3, 4],
        margin=0.01,
    )
    assert status == "not_evaluated"
    assert "exactly one" in evidence



def probe_row(
    distance,
    ci_low=-0.03,
    ci_high=0.01,
    seed_ids="0,1,2,3,4",
    n_seeds=5,
    protocol="strict_subject",
):
    return {
        "protocol": protocol,
        "d_beats": distance,
        "model_a": "hybrid",
        "variant_a": "full",
        "model_b": "transformer",
        "variant_b": "full",
        "difference": (ci_low + ci_high) / 2,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "seed_ids": seed_ids,
        "n_seeds": n_seeds,
        "n_key_groups": 4,
        "n_filler_groups": 4,
        "n_resamples": 2000,
        "confidence": 0.95,
        "interval_type": "paired crossed dyadic-patient and training-seed percentile bootstrap",
    }


EXPECTED_DISTANCES = [2, 8, 32, 128, 512, 1024]


def test_h5a_confirms_when_zero_crossing_intervals_clear_the_prespecified_margin():
    probe = pd.DataFrame([probe_row(distance) for distance in EXPECTED_DISTANCES])
    status, evidence = h5a_noninferiority_verdict(
        probe, [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "confirmed"
    assert "An interval containing zero can support non-inferiority" in evidence


def test_h5a_rejects_when_any_distance_is_worse_than_the_margin():
    rows = [probe_row(distance) for distance in EXPECTED_DISTANCES]
    rows[-1] = probe_row(1024, ci_low=-0.09, ci_high=-0.06)
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "rejected"
    assert "non-inferiority margin is 0.050" in evidence


def test_h5a_is_inconclusive_when_any_interval_does_not_clear_the_margin():
    rows = [probe_row(distance) for distance in EXPECTED_DISTANCES]
    rows[3] = probe_row(128, ci_low=-0.05, ci_high=0.02)
    status, _ = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "inconclusive"


def test_h5a_requires_all_registered_distances():
    rows = [probe_row(distance) for distance in EXPECTED_DISTANCES[:-1]]
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "inconclusive"
    assert "Missing distances: [1024]" in evidence


def test_h5a_requires_the_complete_pre_registered_seed_set():
    rows = [
        probe_row(distance, seed_ids="0,1,2", n_seeds=3)
        for distance in EXPECTED_DISTANCES
    ]
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "inconclusive"
    assert "Reduced seed tiers are exploratory" in evidence


def test_h5a_rejects_patient_only_bootstrap_intervals():
    rows = [probe_row(distance) for distance in EXPECTED_DISTANCES]
    for row in rows:
        row["interval_type"] = "patient cluster bootstrap with fixed seeds"
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "not_evaluated"
    assert "crossed dyadic-patient and training-seed" in evidence


def test_h5a_rejects_wrong_confidence_level_and_resample_count():
    rows = [probe_row(distance) for distance in EXPECTED_DISTANCES]
    rows[0]["confidence"] = 0.90
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES,
        margin=0.05, expected_confidence=0.95,
    )
    assert status == "not_evaluated"
    assert "registered 0.950 confidence level" in evidence

    rows = [probe_row(distance) for distance in EXPECTED_DISTANCES]
    rows[0]["n_resamples"] = 500
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES,
        margin=0.05, minimum_resamples=2000,
    )
    assert status == "not_evaluated"
    assert "at least 2000" in evidence


def test_h5a_ignores_conventional_record_split_for_primary_inference():
    rows = [
        probe_row(distance, protocol="canonical_record")
        for distance in EXPECTED_DISTANCES
    ]
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "not_evaluated"
    assert "strict-subject" in evidence


def test_h5a_rejects_duplicate_distance_rows_and_seed_ids():
    rows = [probe_row(distance) for distance in EXPECTED_DISTANCES]
    rows.append(probe_row(2))
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "not_evaluated"
    assert "exactly one" in evidence

    rows = [
        probe_row(distance, seed_ids="0,1,2,3,3")
        for distance in EXPECTED_DISTANCES
    ]
    status, evidence = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "inconclusive"
    assert "exactly once" in evidence


def test_h5a_rejects_non_full_model_variants():
    rows = [probe_row(distance) for distance in EXPECTED_DISTANCES]
    rows[0]["variant_a"] = "summary_only"
    status, _ = h5a_noninferiority_verdict(
        pd.DataFrame(rows), [0, 1, 2, 3, 4], EXPECTED_DISTANCES, margin=0.05
    )
    assert status == "not_evaluated"



def test_h5c_rejects_non_full_model_variants():
    row = crossed_row()
    row["variant_a"] = "local_only"
    status, _ = h5c_noninferiority_verdict(
        pd.DataFrame([row]), [0, 1, 2, 3, 4], margin=0.01
    )
    assert status == "not_evaluated"



def test_h5c_rejects_reversed_confidence_bounds():
    row = crossed_row(ci_low=0.01, ci_high=-0.01)
    status, evidence = h5c_noninferiority_verdict(
        pd.DataFrame([row]), [0, 1, 2, 3, 4], margin=0.01
    )
    assert status == "not_evaluated"
    assert "bounds are reversed" in evidence


def test_h5c_rejects_fewer_than_two_patient_clusters():
    row = crossed_row()
    row["n_groups"] = 1
    status, evidence = h5c_noninferiority_verdict(
        pd.DataFrame([row]), [0, 1, 2, 3, 4], margin=0.01
    )
    assert status == "not_evaluated"
    assert "at least two independent patient clusters" in evidence
