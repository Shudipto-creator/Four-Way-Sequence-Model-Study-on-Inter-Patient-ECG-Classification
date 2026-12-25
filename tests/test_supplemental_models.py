import pytest
import torch

from ecgstudy.models.supplemental import (
    SUPPLEMENTAL_MODEL_NAMES,
    build_supplemental_model,
)


@pytest.fixture
def small_config():
    return {
        "model": {
            "d_model": 32,
            "patch_size": 8,
            "dropout": 0.0,
            "supplemental": {
                "d_model": 32,
                "patch_size": 8,
                "dropout": 0.0,
                "branch_channels": 8,
                "kernels": [7, 15, 31],
                "residual_layers": 1,
            },
        }
    }


@pytest.mark.parametrize("name", SUPPLEMENTAL_MODEL_NAMES)
@pytest.mark.parametrize("samples", [288, 4320])
def test_supplemental_model_emits_four_logits_and_backpropagates(
    small_config, name, samples
):
    model = build_supplemental_model(name, small_config)
    waveform = torch.randn(3, 1, samples)
    rr = torch.randn(3, 9)
    rr[:, -3:] = 1.0
    logits = (
        model(waveform, rr_features=rr)
        if name != "multiscale_cnn"
        else model(waveform)
    )
    assert logits.shape == (3, 4)
    logits.square().mean().backward()
    assert all(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_waveform_only_cnn_rejects_rr_features(small_config):
    model = build_supplemental_model("multiscale_cnn", small_config)
    with pytest.raises(ValueError, match="must not receive RR features"):
        model(torch.randn(2, 1, 288), rr_features=torch.ones(2, 9))


def test_waveform_plus_rr_and_rr_only_require_rr_inputs(small_config):
    waveform = torch.randn(2, 1, 288)
    for name in ("multiscale_cnn_rr", "rr_only"):
        model = build_supplemental_model(name, small_config)
        with pytest.raises(ValueError, match="requires RR features"):
            model(waveform)


def test_rr_only_prediction_is_invariant_to_waveform_samples(small_config):
    model = build_supplemental_model("rr_only", small_config).eval()
    rr = torch.randn(2, 9)
    rr[:, -3:] = 1.0
    first = model(torch.randn(2, 1, 288), rr_features=rr)
    second = model(torch.randn(2, 1, 4320), rr_features=rr)
    torch.testing.assert_close(first, second)


def test_rr_only_model_does_not_create_waveform_encoder(small_config):
    model = build_supplemental_model("rr_only", small_config)
    assert hasattr(model, "encoder")
    assert not hasattr(model, "readout")
    assert not hasattr(model, "waveform_encoder")
