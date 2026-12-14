"""Pink IK wrapper: two pelvis-frame wrist SE(3) targets -> 17 upper-body joints (3 waist + 14 arm)."""

import numpy as np
import pinocchio as pin

from decoupled_wbc.control.robot_model.instantiation import instantiate_g1_robot_model
from decoupled_wbc.control.robot_model.robot_model import ReducedRobotModel
from decoupled_wbc.control.teleop.solver.body.body_ik_solver import BodyIKSolver
from decoupled_wbc.control.teleop.solver.body.body_ik_solver_settings import BodyIKSolverSettings
from gear_sonic.utils.teleop.xr_upperbody_bridge import G1_UPPER_BODY_JOINT_INDICES

_ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
UPPER17_JOINT_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(
    f"{side}_{j}_joint" for j in _ARM_JOINTS for side in ("left", "right")
)
_LEFT, _RIGHT = "left_wrist_yaw_link", "right_wrist_yaw_link"
# Live sim run 1: the default 0.01 cost with per-joint weights moved R_wrist_roll 1.7 rad for a 5 cm target shift.
POSTURE_COST = 0.1
# Live sim run 2: the controller barely follows waist pitch, so keep the waist stiff (pitch 5: 10 gave 4.7 mm residual).
# Joints not listed (all arm joints) get weight 1.
POSTURE_WEIGHT = {"waist_pitch": 5.0, "waist_roll": 10.0, "waist_yaw": 2.0}


def upper17_from_body29(body_q: np.ndarray) -> np.ndarray:
    return np.asarray(body_q)[G1_UPPER_BODY_JOINT_INDICES]


class Pink17DIK:
    def __init__(
        self,
        dt: float = 0.02,
        num_step_per_frame: int = 3,
        waist_pitch_limit: tuple[float, float] = (-0.25, 0.45),
    ):
        robot = ReducedRobotModel.from_active_groups(
            instantiate_g1_robot_model(waist_location="upper_body"), ["upper_body_no_hands"]
        )
        settings = BodyIKSolverSettings()
        settings.posture_cost = POSTURE_COST
        settings.posture_weight = POSTURE_WEIGHT
        settings.dt = dt
        settings.num_step_per_frame = num_step_per_frame
        self.ik = BodyIKSolver(settings)
        self.ik.register_robot(robot)
        self.model = self.ik.configuration.model
        # BodyIKSolverSettings.ik_joint_limits is never read, so override the model limits directly.
        lo, hi = self.model.lowerPositionLimit.copy(), self.model.upperPositionLimit.copy()
        j = robot.joint_to_dof_index["waist_pitch_joint"]
        lo[j], hi[j] = waist_pitch_limit
        self.model.lowerPositionLimit, self.model.upperPositionLimit = lo, hi
        robot.clip_configuration = lambda q, margin=1e-6: np.clip(q, lo + margin, hi - margin)
        self._robot = robot
        self._idx = [robot.joint_to_dof_index[n] for n in UPPER17_JOINT_NAMES]
        self._q_default = self.ik.configuration.q.copy()
        self._data = self.model.createData()  # own data: never write into the solver's cache
        self._seeded = False

    def _full_q(self, upper17: np.ndarray) -> np.ndarray:
        q = self._q_default.copy()
        q[self._idx] = upper17
        return q

    def seed(self, upper17: np.ndarray) -> None:
        if not np.all(np.isfinite(upper17)):
            raise ValueError("seed() got a non-finite joint value")
        # Real feedback may sit outside the (narrowed) limits; Pink raises on an out-of-limit configuration.
        self.ik.configuration.q = self._robot.clip_configuration(self._full_q(upper17))
        self.ik.configuration.update()
        # Pull the posture regularizer toward the seed, not the model default, so a solve at the current pose holds still.
        self.ik.tasks["posture"].set_target_from_configuration(self.ik.configuration)
        self._seeded = True

    def solve(self, left_wrist_T: np.ndarray, right_wrist_T: np.ndarray) -> np.ndarray:
        if not self._seeded:
            raise RuntimeError("Pink17DIK.solve called before seed()")
        if not (np.all(np.isfinite(left_wrist_T)) and np.all(np.isfinite(right_wrist_T))):
            raise ValueError("solve() got a non-finite wrist target")
        return np.asarray(self.ik({_LEFT: left_wrist_T, _RIGHT: right_wrist_T}))[self._idx]

    def fk_frame(self, upper17: np.ndarray, frame_name: str) -> np.ndarray:
        pin.framesForwardKinematics(self.model, self._data, self._full_q(upper17))
        return self._data.oMf[self.model.getFrameId(frame_name)].homogeneous

    def fk_wrists(self, upper17: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.fk_frame(upper17, _LEFT), self.fk_frame(upper17, _RIGHT)
