import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_supplemental.py"
_SPEC = importlib.util.spec_from_file_location("analyze_supplemental", _SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load supplemental analysis from {_SCRIPT_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_compare_seeded_runs = _MODULE._compare_seeded_runs
_primary_run_id = _MODULE._primary_run_id
_supplemental_run_id = _MODULE._supplemental_run_id
validate_primary_matrix = _MODULE.validate_primary_matrix


def make_prediction_bundle(y_true, records, samples, groups, y_pred=None):
    y_true = np.asarray(y_true, dtype=np.int64)
    return {
        "y_true": y_true,
        "y_pred": (
            np.asarray(y_pred, dtype=np.int64)
            if y_pred is not None
            else y_true.copy()
        ),
        "records": np.asarray(records, dtype=np.int64),
        "samples": np.asarray(samples, dtype=np.int64),
        "subject_groups": np.asarray(groups, dtype=str),
    }


def make_paired_seed_predictions():
    y_true = np.tile(np.asarray([0, 1, 2, 3], dtype=np.int64), 5)
    records = np.repeat(np.asarray([100, 101, 103, 105, 106]), 4)
    samples = np.tile(np.asarray([100, 200, 300, 400]), 5)
    groups = np.repeat(
        np.asarray(["p100", "p101", "p103", "p105", "p106"]), 4
    )
    model_a = {}
    model_b = {}
    for seed in range(5):
        model_a[seed] = make_prediction_bundle(
            y_true, records, samples, groups, y_true
        )
        prediction = y_true.copy()
        if seed % 2 == 0:
            prediction[::5] = (prediction[::5] + 1) % 4
        model_b[seed] = make_prediction_bundle(
            y_true, records, samples, groups, prediction
        )
    return model_a, model_b


def test_crossed_supplemental_comparison_returns_paired_patient_and_seed_interval():
    model_a, model_b = make_paired_seed_predictions()
    result = _compare_seeded_runs(
        model_a,
        model_b,
        (0, 1, 2, 3, 4),
        context="CNN versus Transformer at 3s",
        n_resamples=1000,
        confidence=0.95,
        bootstrap_seed=91,
    )
    assert result["n_seeds"] == 5
    assert result["seed_ids"] == "0,1,2,3,4"
    assert result["n_groups"] == 5
    assert result["test_beats"] == 20
    assert result["ci_low"] <= result["ci_high"]
    assert result["interval_type"] == (
        "paired crossed patient and training-seed percentile bootstrap"
    )
    assert set(result["class_subject_support"]) == {"0", "1", "2", "3"}
    assert set(result["bootstrap_absent_class_fraction"]) == {"0", "1", "2", "3"}


def test_crossed_supplemental_comparison_rejects_missing_training_seed():
    model_a, model_b = make_paired_seed_predictions()
    model_b.pop(4)
    with pytest.raises(ValueError, match="incomplete training seed set"):
        _compare_seeded_runs(
            model_a,
            model_b,
            (0, 1, 2, 3, 4),
            context="CNN versus Transformer",
            n_resamples=1000,
            confidence=0.95,
            bootstrap_seed=92,
        )


def test_crossed_supplemental_comparison_rejects_shifted_sample_identity():
    model_a, model_b = make_paired_seed_predictions()
    model_b[2]["samples"] = model_b[2]["samples"].copy()
    model_b[2]["samples"][0] += 1
    with pytest.raises(ValueError, match="not aligned|maps to multiple subjects"):
        _compare_seeded_runs(
            model_a,
            model_b,
            (0, 1, 2, 3, 4),
            context="CNN versus Transformer",
            n_resamples=1000,
            confidence=0.95,
            bootstrap_seed=93,
        )


def test_crossed_supplemental_comparison_rejects_changed_patient_identity():
    model_a, model_b = make_paired_seed_predictions()
    model_b[1]["subject_groups"] = model_b[1]["subject_groups"].copy()
    model_b[1]["subject_groups"][0] = "different_patient"
    with pytest.raises(ValueError, match="not aligned|maps to multiple subjects"):
        _compare_seeded_runs(
            model_a,
            model_b,
            (0, 1, 2, 3, 4),
            context="CNN versus Transformer",
            n_resamples=1000,
            confidence=0.95,
            bootstrap_seed=94,
        )


def test_crossed_supplemental_comparison_rejects_different_true_labels():
    model_a, model_b = make_paired_seed_predictions()
    model_b[3]["y_true"] = model_b[3]["y_true"].copy()
    model_b[3]["y_true"][0] = (model_b[3]["y_true"][0] + 1) % 4
    with pytest.raises(ValueError, match="not aligned|True labels differ"):
        _compare_seeded_runs(
            model_a,
            model_b,
            (0, 1, 2, 3, 4),
            context="CNN versus Transformer",
            n_resamples=1000,
            confidence=0.95,
            bootstrap_seed=95,
        )


def test_supplemental_run_identifiers_keep_rr_only_context_independent():
    assert _primary_run_id("bilstm", 3.0, 4, "strict_subject") == (
        "mitbih_bilstm_3s_seed4_strict_subject_full"
    )
    assert _supplemental_run_id(
        "multiscale_cnn", 0.8, 2, "strict_subject"
    ) == "supplemental_multiscale_cnn_0.8s_seed2_strict_subject"
    assert _supplemental_run_id(
        "rr_only", 3.0, 2, "strict_subject"
    ) == "supplemental_rr_only_context_independent_seed2_strict_subject"


def test_primary_matrix_preflight_requires_all_five_registered_seeds():
    context = {
        "seeds": (0, 1, 2),
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "base_config": {
            "data": {"mitbih": {"window_seconds": [0.8, 3.0, 6.0, 12.0]}}
        },
    }
    with pytest.raises(RuntimeError, match="complete five seed primary matrix"):
        validate_primary_matrix(context)


def test_primary_matrix_preflight_requires_all_four_registered_windows():
    context = {
        "seeds": (0, 1, 2, 3, 4),
        "windows_seconds": (0.8, 3.0, 12.0),
        "base_config": {
            "data": {"mitbih": {"window_seconds": [0.8, 3.0, 12.0]}}
        },
    }
    with pytest.raises(RuntimeError, match="complete Tier A primary window matrix"):
        validate_primary_matrix(context)


def test_primary_matrix_preflight_validates_all_80_runs_and_alignment(monkeypatch):
    base = make_prediction_bundle(
        y_true=[0, 1, 2, 3],
        records=[100, 101, 103, 105],
        samples=[100, 200, 300, 400],
        groups=["p100", "p101", "p103", "p105"],
    )
    calls = []

    def fake_load_primary(context, model, window, run_seed):
        calls.append((model, float(window), int(run_seed)))
        bundle = {key: value.copy() for key, value in base.items()}
        run_id = f"mitbih_{model}_{window:g}s_seed{run_seed}_strict_subject_full"
        return bundle, 1000, "prediction-sha", run_id

    monkeypatch.setattr(_MODULE, "_load_primary", fake_load_primary)
    context = {
        "seeds": (0, 1, 2, 3, 4),
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "protocol": "strict_subject",
        "base_config": {
            "model": {
                "parameter_match_tolerance": 0.10,
                "parameter_match_hard_limit": 0.20,
            },
            "data": {"mitbih": {"window_seconds": [0.8, 3.0, 6.0, 12.0]}},
        },
    }
    report = validate_primary_matrix(context)
    assert len(calls) == 80
    assert report["validated_run_count"] == 80
    assert report["expected_run_count"] == 80
    assert report["tier"] == "A"


def test_primary_matrix_preflight_rejects_misaligned_prediction_archives(monkeypatch):
    base = make_prediction_bundle(
        y_true=[0, 1, 2, 3],
        records=[100, 101, 103, 105],
        samples=[100, 200, 300, 400],
        groups=["p100", "p101", "p103", "p105"],
    )
    calls = 0

    def fake_load_primary(context, model, window, run_seed):
        nonlocal calls
        calls += 1
        bundle = {key: value.copy() for key, value in base.items()}
        if calls == 2:
            bundle["samples"][0] += 1
        run_id = f"mitbih_{model}_{window:g}s_seed{run_seed}_strict_subject_full"
        return bundle, 1000, "prediction-sha", run_id

    monkeypatch.setattr(_MODULE, "_load_primary", fake_load_primary)
    context = {
        "seeds": (0, 1, 2, 3, 4),
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "protocol": "strict_subject",
        "base_config": {
            "data": {"mitbih": {"window_seconds": [0.8, 3.0, 6.0, 12.0]}}
        },
    }
    with pytest.raises(ValueError, match="not aligned"):
        validate_primary_matrix(context)


def make_primary_run_artifacts(tmp_path):
    run_id = _primary_run_id("bilstm", 3.0, 0, "strict_subject")
    results_root = tmp_path / "results"
    checkpoint_root = tmp_path / "checkpoints"
    metadata_dir = results_root / "metadata"
    history_dir = results_root / "history"
    prediction_dir = results_root / "preds"
    for directory in (metadata_dir, history_dir, prediction_dir, checkpoint_root):
        directory.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_root / f"{run_id}.pt"
    history_path = history_dir / f"{run_id}.csv"
    prediction_path = prediction_dir / f"{run_id}.npz"
    checkpoint_path.write_bytes(b"checkpoint content")
    history_path.write_text("epoch,val_macro_f1\n1,0.5\n", encoding="utf-8")

    predictions = make_prediction_bundle(
        y_true=[0, 1, 2, 3],
        records=[100, 101, 103, 105],
        samples=[100, 200, 300, 400],
        groups=["p100", "p101", "p103", "p105"],
    )
    np.savez_compressed(prediction_path, **predictions)
    from ecgstudy.utils import sha256_file

    metadata = {
        "run_id": run_id,
        "git_commit": "commit-a",
        "base_config_sha256": "base-config-a",
        "protocol": "strict_subject",
        "primary_classes": ["N", "S", "V", "F"],
        "test_examples": 4,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "history_sha256": sha256_file(history_path),
        "predictions_sha256": sha256_file(prediction_path),
        "selected_model_capacity": {
            "model_name": "BiLSTM",
            "variant": "full",
            "trainable_parameters": 1000,
        },
    }
    (metadata_dir / f"{run_id}.json").write_text(
        __import__("json").dumps(metadata), encoding="utf-8"
    )
    context = {
        "protocol": "strict_subject",
        "git_commit": "commit-a",
        "primary_classes": ("N", "S", "V", "F"),
        "base_config_sha256": "base-config-a",
        "base_config": {
            "paths": {
                "results": str(results_root),
                "checkpoints": str(checkpoint_root),
            }
        },
    }
    return context, checkpoint_path, history_path, prediction_path


def test_primary_loader_verifies_checkpoint_history_and_prediction_hashes(tmp_path):
    context, _checkpoint, _history, prediction_path = make_primary_run_artifacts(tmp_path)
    predictions, params, digest, run_id = _MODULE._load_primary(
        context, "bilstm", 3.0, 0
    )
    assert params == 1000
    assert digest
    assert run_id == "mitbih_bilstm_3s_seed0_strict_subject_full"
    np.testing.assert_array_equal(predictions["y_true"], np.asarray([0, 1, 2, 3]))


@pytest.mark.parametrize("artifact", ["checkpoint", "history", "prediction"])
def test_primary_loader_rejects_tampered_artifact_hash(tmp_path, artifact):
    context, checkpoint, history, prediction = make_primary_run_artifacts(tmp_path)
    path = {
        "checkpoint": checkpoint,
        "history": history,
        "prediction": prediction,
    }[artifact]
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(RuntimeError, match=f"Primary {artifact} artifact hash mismatch"):
        _MODULE._load_primary(context, "bilstm", 3.0, 0)


def test_primary_loader_rejects_artifact_path_outside_run_metadata(tmp_path):
    context, checkpoint, _history, _prediction = make_primary_run_artifacts(tmp_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    wrong_checkpoint = checkpoint.parent / "different.pt"
    wrong_checkpoint.write_bytes(b"another checkpoint")
    run_id = _primary_run_id("bilstm", 3.0, 0, "strict_subject")
    metadata_path = (
        Path(context["base_config"]["paths"]["results"])
        / "metadata"
        / f"{run_id}.json"
    )
    metadata = __import__("json").loads(metadata_path.read_text(encoding="utf-8"))
    metadata["checkpoint"] = str(wrong_checkpoint)
    metadata_path.write_text(__import__("json").dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="checkpoint path mismatch"):
        _MODULE._load_primary(context, "bilstm", 3.0, 0)


def test_primary_loader_rejects_wrong_model_identity(tmp_path):
    context, _checkpoint, _history, _prediction = make_primary_run_artifacts(tmp_path)
    run_id = _primary_run_id("bilstm", 3.0, 0, "strict_subject")
    metadata_path = (
        Path(context["base_config"]["paths"]["results"])
        / "metadata"
        / f"{run_id}.json"
    )
    metadata = __import__("json").loads(metadata_path.read_text(encoding="utf-8"))
    metadata["selected_model_capacity"]["model_name"] = "Hybrid-full"
    metadata_path.write_text(__import__("json").dumps(metadata), encoding="utf-8")

    with pytest.raises(RuntimeError, match="expected the registered 'bilstm' family"):
        _MODULE._load_primary(context, "bilstm", 3.0, 0)


def test_primary_matrix_preflight_rejects_parameter_count_changes_across_windows(monkeypatch):
    base = make_prediction_bundle(
        y_true=[0, 1, 2, 3],
        records=[100, 101, 103, 105],
        samples=[100, 200, 300, 400],
        groups=["p100", "p101", "p103", "p105"],
    )

    def fake_load_primary(context, model, window, run_seed):
        count = 1000 + (100 if model == "bilstm" and float(window) == 12.0 else 0)
        run_id = f"mitbih_{model}_{window:g}s_seed{run_seed}_strict_subject_full"
        return {key: value.copy() for key, value in base.items()}, count, "sha", run_id

    monkeypatch.setattr(_MODULE, "_load_primary", fake_load_primary)
    context = {
        "seeds": (0, 1, 2, 3, 4),
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "protocol": "strict_subject",
        "base_config": {
            "model": {
                "parameter_match_tolerance": 0.10,
                "parameter_match_hard_limit": 0.20,
            },
            "data": {"mitbih": {"window_seconds": [0.8, 3.0, 6.0, 12.0]}},
        },
    }
    with pytest.raises(RuntimeError, match="parameter count changes across waveform windows"):
        validate_primary_matrix(context)


def test_primary_matrix_preflight_enforces_registered_hard_parameter_spread(monkeypatch):
    base = make_prediction_bundle(
        y_true=[0, 1, 2, 3],
        records=[100, 101, 103, 105],
        samples=[100, 200, 300, 400],
        groups=["p100", "p101", "p103", "p105"],
    )
    counts = {"bilstm": 1000, "transformer": 2000, "mamba": 3000, "hybrid": 4000}

    def fake_load_primary(context, model, window, run_seed):
        run_id = f"mitbih_{model}_{window:g}s_seed{run_seed}_strict_subject_full"
        return {key: value.copy() for key, value in base.items()}, counts[model], "sha", run_id

    monkeypatch.setattr(_MODULE, "_load_primary", fake_load_primary)
    context = {
        "seeds": (0, 1, 2, 3, 4),
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "protocol": "strict_subject",
        "base_config": {
            "model": {
                "parameter_match_tolerance": 0.10,
                "parameter_match_hard_limit": 0.20,
            },
            "data": {"mitbih": {"window_seconds": [0.8, 3.0, 6.0, 12.0]}},
        },
    }
    with pytest.raises(RuntimeError, match="above the registered hard limit"):
        validate_primary_matrix(context)


def test_primary_matrix_preflight_reports_soft_parameter_target_separately(monkeypatch):
    base = make_prediction_bundle(
        y_true=[0, 1, 2, 3],
        records=[100, 101, 103, 105],
        samples=[100, 200, 300, 400],
        groups=["p100", "p101", "p103", "p105"],
    )
    counts = {"bilstm": 1000, "transformer": 1080, "mamba": 1040, "hybrid": 1060}

    def fake_load_primary(context, model, window, run_seed):
        run_id = f"mitbih_{model}_{window:g}s_seed{run_seed}_strict_subject_full"
        return {key: value.copy() for key, value in base.items()}, counts[model], "sha", run_id

    monkeypatch.setattr(_MODULE, "_load_primary", fake_load_primary)
    context = {
        "seeds": (0, 1, 2, 3, 4),
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "protocol": "strict_subject",
        "base_config": {
            "model": {
                "parameter_match_tolerance": 0.05,
                "parameter_match_hard_limit": 0.20,
            },
            "data": {"mitbih": {"window_seconds": [0.8, 3.0, 6.0, 12.0]}},
        },
    }
    report = validate_primary_matrix(context)
    assert report["within_soft_parameter_target_by_window"] == {
        "0.8s": False, "3s": False, "6s": False, "12s": False,
    }
    assert report["parameter_match_soft_target"] == 0.05
    assert report["parameter_match_hard_limit"] == 0.20
