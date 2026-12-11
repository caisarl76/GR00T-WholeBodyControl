"""Map a gripper scalar (0 = open, 1 = closed) to Dex3 pinch joint targets and back."""

from typing import Literal

import numpy as np

DEX3_JOINT_ORDER = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")

# Source of truth is `teleop/utils/dex3_controller_pinch.py` in the external XR repo.
# If those values change, change these too.
DEX3_PINCH = {
    "left": np.array([-0.379616, 0.516712, 0.121406, 0.0, 0.0, -1.278903, -0.419393], dtype=np.float32),
    "right": np.array([-0.379617, -0.516714, -0.121407, 0.0, 0.0, 1.278907, 0.419395], dtype=np.float32),
}


def grip_to_hand_joints(side: Literal["left", "right"], grip_closed: float) -> np.ndarray:
    """Return 7 hand joint targets: clip(grip_closed, 0, 1) * pinch pose."""
    if np.isnan(grip_closed):
        raise ValueError("grip_closed is NaN")
    return (float(np.clip(grip_closed, 0.0, 1.0)) * DEX3_PINCH[side]).astype(np.float32)


def hand_joints_to_grip(side: Literal["left", "right"], q_measured: np.ndarray) -> float:
    """Estimate grip_closed from the measured index_0 joint (index 5)."""
    return float(np.clip(q_measured[5] / DEX3_PINCH[side][5], 0.0, 1.0))
