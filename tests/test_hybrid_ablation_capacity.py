import pytest
import torch

from ecgstudy.models.factory import build_model, count_parameters, model_capacity_report


@pytest.fixture
def small_config():
    return {
        "model": {
            "num_classes": 4,
            "d_model": 8,
            "patch_size": 8,
            "dropout": 0.0,
            "readout": "center_plus_global",
            "hybrid": {
                "layers": 1,
                "d_state": 2,
                "d_conv": 3,
                "mamba_expand": 1.0,
                "attention_dim": 4,
                "attention_heads": 1,
                "local_radius": 2,
                "summary_tokens": 2,
                "summary_pool": "mean",
                "gate": "per_channel",
                "implementation": "fallback",
            },
        }
    }


@pytest.mark.parametrize(
    ("variant", "mamba", "local", "summary", "projection", "gate"),
    [
        ("full", True, True, True, True, True),
        ("local_only", True, True, False, True, True),
        ("summary_only", True, False, True, True, True),
        ("no_gate", True, True, True, True, False),
        ("mamba_only", True, False, False, False, False),
        ("attention_only", False, True, True, True, False),
    ],
)
def test_ablation_constructs_only_computed_components(
    small_config, variant, mamba, local, summary, projection, gate
):
    model = build_model("hybrid", small_config, variant=variant)
    block = model.encoder.blocks[0]

    assert (block.mamba is not None) is mamba
    assert (block.local is not None) is local
    assert (block.summary is not None) is summary
    assert (block.attention_projection is not None) is projection
    assert (block.gate_projection is not None) is gate

    if variant == "attention_only":
        assert model.mamba_impl == "not_used"
    if variant == "mamba_only":
        assert model.attn_impl == "not_used"
    if variant == "local_only":
        assert model.attn_impl == "local"
    if variant == "summary_only":
        assert model.attn_impl == "summary"


@pytest.mark.parametrize(
    "variant",
    ["full", "local_only", "summary_only", "no_gate", "mamba_only", "attention_only"],
)
def test_every_registered_ablation_parameter_participates_in_forward_and_backward(
    small_config, variant
):
    torch.manual_seed(1234)
    model = build_model("hybrid", small_config, variant=variant)
    x = torch.randn(2, 1, 128)
    logits = model(x)
    loss = logits.square().mean()
    loss.backward()

    missing_gradients = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    assert not missing_gradients, f"Inactive trainable parameters: {missing_gradients}"
    assert count_parameters(model) == sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )


def test_single_branch_attention_projection_has_no_dead_input_columns(small_config):
    local_model = build_model("hybrid", small_config, variant="local_only")
    summary_model = build_model("hybrid", small_config, variant="summary_only")
    full_model = build_model("hybrid", small_config, variant="full")

    assert local_model.encoder.blocks[0].attention_projection.in_features == 4
    assert summary_model.encoder.blocks[0].attention_projection.in_features == 4
    assert full_model.encoder.blocks[0].attention_projection.in_features == 8


def test_ablation_parameter_counts_reflect_removed_components(small_config):
    variants = [
        "full", "local_only", "summary_only", "no_gate", "mamba_only", "attention_only",
    ]
    counts = {
        name: count_parameters(build_model("hybrid", small_config, variant=name))
        for name in variants
    }
    assert counts["local_only"] < counts["full"]
    assert counts["summary_only"] < counts["full"]
    assert counts["no_gate"] < counts["full"]
    assert counts["mamba_only"] < counts["full"]
    assert counts["attention_only"] < counts["full"]



@pytest.mark.parametrize("variant", ["local_only", "summary_only"])
def test_single_branch_projection_preserves_full_projection_initialization_scale(
    small_config, variant
):
    attention_dim = small_config["model"]["hybrid"]["attention_dim"]
    model = build_model("hybrid", small_config, variant=variant)
    projection = model.encoder.blocks[0].attention_projection
    expected_bound = (2 * attention_dim) ** -0.5

    assert projection.weight.abs().max().item() <= expected_bound
    assert projection.bias.abs().max().item() <= expected_bound



def test_selected_capacity_report_describes_the_actual_ablation_model(small_config):
    model = build_model("hybrid", small_config, variant="local_only")
    report = model_capacity_report(model, variant="local_only")

    assert report["model_name"] == "Hybrid-local_only"
    assert report["variant"] == "local_only"
    assert report["trainable_parameters"] == count_parameters(model)
    assert report["registered_parameters"] == sum(
        parameter.numel() for parameter in model.parameters()
    )
    assert report["active_components"] == {
        "mamba": True,
        "local": True,
        "summary": False,
        "attention_projection": True,
        "gate_projection": True,
    }


def test_selected_capacity_report_detects_inconsistent_hybrid_blocks(small_config):
    model = build_model("hybrid", small_config, variant="full")
    model.encoder.blocks.append(
        build_model("hybrid", small_config, variant="attention_only").encoder.blocks[0]
    )
    with pytest.raises(RuntimeError, match="disagree about active component"):
        model_capacity_report(model, variant="mixed")



def test_capacity_report_keeps_architecture_variant_separate_from_experiment_tag(small_config):
    model = build_model("hybrid", small_config, variant="full")
    report = model_capacity_report(model, variant="full")
    report["experiment_tag"] = "radius32"

    assert report["variant"] == "full"
    assert report["experiment_tag"] == "radius32"
