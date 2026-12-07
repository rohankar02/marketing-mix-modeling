import numpy as np
import pytest

from mmm.transforms import geometric_adstock, logistic_saturation, transform_channel


def test_geometric_adstock_zero_alpha_is_identity():
    x = np.array([10.0, 0.0, 5.0, 0.0])
    out = geometric_adstock(x, alpha=0.0, l_max=4, normalize=True)
    np.testing.assert_allclose(out, x)


def test_geometric_adstock_normalized_conserves_steady_state():
    x = np.ones(60) * 100.0
    out = geometric_adstock(x, alpha=0.6, l_max=8, normalize=True)
    assert np.isclose(out[-1], 100.0, atol=1e-6)


def test_geometric_adstock_invalid_alpha_raises():
    with pytest.raises(ValueError):
        geometric_adstock([1.0, 2.0], alpha=1.0)


def test_logistic_saturation_bounds_and_monotonicity():
    x = np.array([0.0, 0.5, 1.0, 2.0, 10.0])
    out = logistic_saturation(x, lam=2.0)
    assert out[0] == pytest.approx(0.0)
    assert np.all(np.diff(out) > 0)
    assert np.all(out < 1.0)


def test_transform_channel_output_range():
    spend = np.linspace(1000.0, 50000.0, 20)
    out = transform_channel(spend, alpha=0.5, lam=2.0, scale=50000.0, l_max=8)
    assert out.shape == spend.shape
    assert np.all(out > 0.0)
    assert np.all(out < 1.0)
