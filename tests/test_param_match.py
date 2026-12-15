from ecgstudy.models.factory import (
    assert_parameter_match, build_model, count_parameters, parameter_match_report,
)
from ecgstudy.utils import load_yaml

def test_all_four_model_families_build_and_have_countable_parameters():
    config = {
        "model": {
            "d_model": 16, "patch_size": 8, "dropout": 0.0,
            "lstm": {"layers": 1, "hidden_per_direction": 16},
            "transformer": {"layers": 1, "heads": 2, "ffn_multiplier": 2, "attention_backend": "sdpa"},
            "mamba": {"layers": 1, "d_state": 4, "d_conv": 3, "expand": 1.0, "implementation": "fallback"},
            "hybrid": {"layers": 1, "d_state": 4, "d_conv": 3, "mamba_expand": 1.0,
                       "attention_dim": 8, "attention_heads": 2, "local_radius": 2,
                       "summary_tokens": 4, "implementation": "fallback"},
        }
    }
    models = {name: build_model(name, config) for name in ("bilstm", "transformer", "mamba", "hybrid")}
    assert all(count_parameters(model) > 0 for model in models.values())
    assert set(parameter_match_report(models)["counts"]) == set(models)

def test_full_configuration_meets_parameter_match_limit():
    config = load_yaml("configs/base.yaml")
    models = {name: build_model(name, config) for name in ("bilstm", "transformer", "mamba", "hybrid")}
    report = assert_parameter_match(models, tolerance=0.10, hard_limit=0.20)
    assert report["relative_spread"] <= 0.10, report["counts"]
