"""Feedback-paced return to SONIC's existing straight standing planner pose."""

from dataclasses import replace
import numbers

import numpy as np

from gear_sonic.utils.teleop.xr_upperbody_bridge import (
    G1_UPPER_BODY_JOINT_INDICES,
    UpperBodyFrame,
    anchor_frame_planner_heading,
    build_stop_standing_command,
    feedback_payload_heading_yaw,
)

# Planner order interleaves the arms; body motor indices 22..28 are the right arm.
_RIGHT_ARM_PLANNER_INDICES = [
    G1_UPPER_BODY_JOINT_INDICES.index(motor_index) for motor_index in range(22, 29)
]
# Left shoulder pitch/roll/yaw and elbow (motors 15-18); the left wrist is always held.
_LEFT_READY_PLANNER_INDICES = [
    G1_UPPER_BODY_JOINT_INDICES.index(motor_index) for motor_index in range(15, 19)
]
# Waist and both arms, motors 12-28 in motor order, matching WAIST_BOUNDS + LEFT_ARM_BOUNDS + RIGHT_ARM_BOUNDS.
_BOUNDED_PLANNER_INDICES = [G1_UPPER_BODY_JOINT_INDICES.index(motor_index) for motor_index in range(12, 29)]
_LEFT_WRIST_PLANNER_INDICES = [G1_UPPER_BODY_JOINT_INDICES.index(motor_index) for motor_index in range(19, 22)]
_WRIST_PLANNER_INDICES = _LEFT_WRIST_PLANNER_INDICES + [
    G1_UPPER_BODY_JOINT_INDICES.index(motor_index) for motor_index in range(26, 29)
]
LEAD_RAD = 0.15
# Ready returns only: SONIC can lag a wrist by more than LEAD_RAD in simulation,
# which would stall the reference before trim engages.
READY_WRIST_LEAD_RAD = 0.30
# A ready return holds the left wrist; it need only stay near where it started.
HELD_WRIST_TOLERANCE_RAD = 0.15


def _vector(value, size):
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"Standing reset requires {size} finite joint values")
    return array.copy()


def _measured_joints(state):
    body = _vector(state.get("body_q_measured_motor", state.get("body_q_measured", state.get("body_q"))), 29)
    return np.concatenate(
        [
            body[G1_UPPER_BODY_JOINT_INDICES],
            _vector(state.get("left_hand_q_measured", state.get("left_hand_q")), 7),
            _vector(state.get("right_hand_q_measured", state.get("right_hand_q")), 7),
        ]
    )


class StandingReset:
    """Hold first, then approach standing at <=0.5 rad/s per joint.

    Limit the commanded lead over measured joints to 0.15 rad. In particular,
    waiting for SONIC's planner to initialize cannot advance a timed ramp all
    the way to its endpoint before the robot has started following it.
    Missing/invalid feedback holds the last command; it never advances the ramp.
    Harness resets may compensate a steady upper-body tracking offset after
    reaching the nominal reference. Trim is capped at the joint's lead limit; the
    same rate and measured-lead caps apply. The physical settling target never changes.
    Ready returns allow wrists a 0.30 rad lead and trim, and settle the held left
    wrist within 0.15 rad; shoulders, elbows, waist and fingers keep 0.15 rad.

    Handover returns can first raise to a reviewed right-arm waypoint, retaining
    entry fingers until fresh upper-body and heading measurements settle. The
    final target then opens the hand. An optional left shoulder/elbow ready target
    moves those four joints with the right arm, under the same rate and lead limits,
    instead of holding them as measured; the left wrist stays held. Bounds do not certify obstacle clearance.
    """

    def __init__(
        self, state, left_hand_target, right_hand_target, *,
        compensate_tracking_bias=False, joint_tolerance_rad=0.05,
        right_arm_target=None, right_arm_waypoint=None, left_arm_target=None,
        yaw_tolerance_rad=np.pi / 36, settle_dwell_s=0.5,
    ):
        self._position = _measured_joints(state)
        from .harness_profile import LEFT_ARM_BOUNDS, RIGHT_ARM_BOUNDS, WAIST_BOUNDS

        self._right_arm_bounds = np.asarray(list(RIGHT_ARM_BOUNDS.values())).T
        model_low, model_high = np.asarray(
            list(WAIST_BOUNDS.values()) + list(LEFT_ARM_BOUNDS.values()) + list(RIGHT_ARM_BOUNDS.values())).T
        low, high = self._right_arm_bounds
        measured = self._position[_BOUNDED_PLANNER_INDICES]
        if np.any(measured < model_low) or np.any(measured > model_high):
            raise ValueError("Measured waist or arm exceeds G1 joint limits")
        # The planner encodes positions as float32. Round each endpoint inward.
        command_low = model_low.astype(np.float32)
        command_high = model_high.astype(np.float32)
        self._command_low = np.where(
            command_low < model_low, np.nextafter(command_low, command_high), command_low)
        self._command_high = np.where(
            command_high > model_high, np.nextafter(command_high, command_low), command_high)
        self._compensate_tracking_bias = compensate_tracking_bias
        if not np.isfinite(joint_tolerance_rad) or joint_tolerance_rad <= 0:
            raise ValueError("Standing reset requires a positive finite joint tolerance")
        self._tracking_deadband = joint_tolerance_rad * 0.5
        self._joint_tolerance = joint_tolerance_rad
        if (not np.isfinite(yaw_tolerance_rad) or yaw_tolerance_rad <= 0
                or not np.isfinite(settle_dwell_s) or settle_dwell_s <= 0):
            raise ValueError("Ready reset requires positive finite heading tolerance and dwell")
        self._yaw_tolerance = yaw_tolerance_rad
        self._settle_dwell = settle_dwell_s
        self._lift_dwell = None
        self._last_lift_index = None
        self.stage = 1
        self._tracking_trim = np.zeros(17)
        self._lead = np.full(31, LEAD_RAD)
        self._settle_floor = np.zeros(31)
        if right_arm_target is not None:
            self._lead[_WRIST_PLANNER_INDICES] = READY_WRIST_LEAD_RAD
            self._settle_floor[_LEFT_WRIST_PLANNER_INDICES] = HELD_WRIST_TOLERANCE_RAD
        self._nominal_reached = False
        yaw = feedback_payload_heading_yaw(state)
        if yaw is None:
            raise ValueError("Standing reset requires a valid measured heading")
        self._yaw = yaw
        frame = anchor_frame_planner_heading(UpperBodyFrame(self._position[:17], np.zeros(17)), yaw)
        self._standing = build_stop_standing_command(frame, hand_preset="open")
        self._target = np.concatenate(
            [
                self._standing.upper_body_position,
                _vector(left_hand_target, 7),
                _vector(right_hand_target, 7),
            ]
        )
        if right_arm_target is not None:
            self._target[:17] = self._position[:17]
            self._target[_RIGHT_ARM_PLANNER_INDICES] = _vector(right_arm_target, 7)
            if (np.any(self._target[_RIGHT_ARM_PLANNER_INDICES] < low)
                    or np.any(self._target[_RIGHT_ARM_PLANNER_INDICES] > high)):
                raise ValueError("Ready target exceeds G1 right-arm joint limits")
        if left_arm_target is not None:
            if right_arm_target is None:
                raise ValueError("Left-arm ready target requires a right-arm ready target")
            from .harness_profile import LEFT_READY_JOINTS

            left = _vector(left_arm_target, 4)
            left_low, left_high = np.asarray(list(LEFT_READY_JOINTS.values())).T
            if np.any(left < left_low) or np.any(left > left_high):
                raise ValueError("Ready target exceeds G1 left-arm joint limits")
            self._target[_LEFT_READY_PLANNER_INDICES] = left
        self._final_target = self._target.copy()
        if right_arm_waypoint is not None:
            if right_arm_target is None:
                raise ValueError("Raised waypoint requires a final right-arm target")
            waypoint = _vector(right_arm_waypoint, 7)
            low, high = self._right_arm_bounds
            if np.any(waypoint < low) or np.any(waypoint > high):
                raise ValueError("Raised waypoint exceeds G1 right-arm joint limits")
            self._target[_RIGHT_ARM_PLANNER_INDICES] = waypoint
            # Retain entry fingers while near the desk; open only after raising.
            self._target[24:] = self._position[24:]
            self.stage = 0

        # Capture the physical ready target before clipping the first hold command.
        self._position[_BOUNDED_PLANNER_INDICES] = np.clip(measured, self._command_low, self._command_high)

    @property
    def target(self):
        return self._final_target.copy()

    def is_settled(self, state, joint_tolerance, yaw_tolerance_rad):
        if self.stage == 0:
            return False
        try:
            measured = _measured_joints(state)
            yaw = feedback_payload_heading_yaw(state)
            if yaw is None:
                return False
            yaw_error = np.arctan2(np.sin(yaw - self._yaw), np.cos(yaw - self._yaw))
            return bool(
                np.all(np.abs(measured - self._target) <= np.maximum(joint_tolerance, self._settle_floor))
                and abs(yaw_error) <= yaw_tolerance_rad
            )
        except (TypeError, ValueError):
            return False

    @property
    def command(self):
        return replace(
            self._standing,
            upper_body_position=self._position[:17].tolist(),
            left_hand_position=self._position[17:24].tolist(),
            right_hand_position=self._position[24:].tolist(),
        )

    def advance(self, state, dt):
        if (not isinstance(state, dict) or isinstance(dt, bool)
                or not isinstance(dt, numbers.Real) or not np.isfinite(dt) or dt <= 0):
            self._lift_dwell = None
            return self.command
        try:
            measured = _measured_joints(state)
        except (TypeError, ValueError):
            self._lift_dwell = None
            return self.command
        if self.stage == 0:
            index = state.get("index")
            if (isinstance(index, bool) or not isinstance(index, numbers.Integral) or index < 0
                    or (self._last_lift_index is not None and index < self._last_lift_index)):
                self._lift_dwell = None
                return self.command
            if index == self._last_lift_index:
                return self.command
            self._last_lift_index = index
        dt = np.clip(dt, 0.0, 0.05)
        step = 0.5 * dt
        reference = self._target.copy()
        if self._compensate_tracking_bias:
            self._nominal_reached |= bool(np.max(np.abs(self._position[:17] - self._target[:17])) < 1e-6)
            if self._nominal_reached:
                error = self._target[:17] - measured[:17]
                error = np.where(np.abs(error) > self._tracking_deadband, error, 0.0)
                self._tracking_trim = np.clip(self._tracking_trim + dt * error, -self._lead[:17], self._lead[:17])
                reference[:17] += self._tracking_trim
        reference[_BOUNDED_PLANNER_INDICES] = np.clip(
            reference[_BOUNDED_PLANNER_INDICES], self._command_low, self._command_high)
        # A measured joint can fall back after reaching a reference. Retract
        # toward the feasible interval rather than freezing an excessive lead.
        lower, upper = measured - self._lead, measured + self._lead
        lower[_BOUNDED_PLANNER_INDICES] = np.maximum(lower[_BOUNDED_PLANNER_INDICES], self._command_low)
        upper[_BOUNDED_PLANNER_INDICES] = np.minimum(upper[_BOUNDED_PLANNER_INDICES], self._command_high)
        if np.any(lower > upper):
            raise ValueError("Joint feedback cannot satisfy G1 joint and lead bounds")
        bounded_reference = np.clip(reference, lower, upper)
        candidate = self._position + np.clip(bounded_reference - self._position, -step, step)
        if np.any(np.abs(candidate - measured) > self._lead + 1e-8):
            raise ValueError("Joint feedback moved beyond the rate-limited lead bound")
        bounded = candidate[_BOUNDED_PLANNER_INDICES]
        if np.any(bounded < self._command_low) or np.any(bounded > self._command_high):
            raise ValueError("Joint feedback cannot satisfy G1 joint and lead bounds")
        self._position = candidate
        if self.stage == 0:
            yaw = feedback_payload_heading_yaw(state)
            yaw_error = None if yaw is None else np.arctan2(np.sin(yaw - self._yaw), np.cos(yaw - self._yaw))
            # Intermediate settling covers the preserved upper body and heading.
            # Final settling still requires all arm and finger measurements.
            raised = (yaw_error is not None and abs(yaw_error) <= self._yaw_tolerance
                      and np.all(np.abs(measured[:17] - self._target[:17])
                                 <= np.maximum(self._joint_tolerance, self._settle_floor[:17])))
            if raised:
                self._lift_dwell = 0.0 if self._lift_dwell is None else self._lift_dwell + dt
            else:
                self._lift_dwell = None
            if self._lift_dwell is not None and self._lift_dwell >= self._settle_dwell:
                self.stage = 1
                self._target = self._final_target.copy()
                self._tracking_trim[:] = 0
                self._nominal_reached = False
        return self.command
