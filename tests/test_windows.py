import numpy as np
import pytest
from ecgstudy.data.windows import bandpass_record, extract_centered_window, zscore_record

def test_centered_window_has_r_peak_at_center():
    signal = np.arange(100, dtype=np.float32)
    window = extract_centered_window(signal, center_sample=40, length_samples=20)
    assert len(window) == 20
    assert window[10] == signal[40]

def test_centered_window_edge_padding():
    signal = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    left = extract_centered_window(signal, 0, 4)
    right = extract_centered_window(signal, 3, 4)
    # The annotated sample must remain at index length_samples // 2.
    np.testing.assert_array_equal(left, [1, 1, 1, 2])
    np.testing.assert_array_equal(right, [2, 3, 4, 4])

def test_filter_and_record_normalization_are_finite():
    rng = np.random.default_rng(42)
    t = np.arange(3600) / 360
    signal = np.sin(2 * np.pi * 10 * t) + 0.2 * np.sin(2 * np.pi * 80 * t)
    filtered = bandpass_record(signal)
    normalized, mean, std = zscore_record(filtered)
    assert filtered.dtype == np.float32
    assert np.isfinite(normalized).all()
    assert abs(float(normalized.mean())) < 1e-5
    assert np.isclose(float(normalized.std()), 1.0, atol=1e-5)
    assert np.isfinite(mean) and std > 0

@pytest.mark.parametrize("length", [0, -1])
def test_invalid_window_length_fails(length):
    with pytest.raises(ValueError):
        extract_centered_window(np.ones(10), 5, length)
