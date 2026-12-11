import numpy as np
import pytest

from gear_sonic.scripts.verify_xr_dex3_controller_pinch import (
    DEPLOY_HAND_HARD_MAX,
    DEPLOY_HAND_HARD_MIN,
)
from gear_sonic.utils.vla_adapter.dex3_pinch_mapper import (
    DEX3_PINCH,
    grip_to_hand_joints,
    hand_joints_to_grip,
)


def test_constants_match_contact_margin_spec():
    assert DEX3_PINCH["left"][5] == pytest.approx(-1.278903)
    assert DEX3_PINCH["right"][5] == pytest.approx(1.278907)


@pytest.mark.parametrize("side", ["left", "right"])
def test_open_closed_and_middle(side):
    np.testing.assert_array_equal(grip_to_hand_joints(side, 0.0), np.zeros(7, np.float32))
    np.testing.assert_allclose(grip_to_hand_joints(side, 1.0), DEX3_PINCH[side])
    np.testing.assert_allclose(grip_to_hand_joints(side, 7.0), DEX3_PINCH[side])  # clip
    for c in np.linspace(0, 1, 11):
        q = grip_to_hand_joints(side, c)
        assert q.shape == (7,) and q.dtype == np.float32
        assert q[3] == 0.0 and q[4] == 0.0
        assert np.all(q >= DEPLOY_HAND_HARD_MIN[side]) and np.all(q <= DEPLOY_HAND_HARD_MAX[side])


@pytest.mark.parametrize("side", ["left", "right"])
def test_reverse_roundtrip(side):
    for c in (0.0, 0.25, 0.5, 1.0):
        assert hand_joints_to_grip(side, grip_to_hand_joints(side, c)) == pytest.approx(c, abs=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_reverse_clips(side):
    assert hand_joints_to_grip(side, -DEX3_PINCH[side] * 3) == 0.0
    assert hand_joints_to_grip(side, DEX3_PINCH[side] * 3) == 1.0


def test_nan_raises():
    with pytest.raises(ValueError):
        grip_to_hand_joints("left", float("nan"))
