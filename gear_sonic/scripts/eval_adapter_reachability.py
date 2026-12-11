"""Phase 0 (1) reachability gate and calibration for the bimanual VLA adapter.

Subcommands (each writes a JSON report to --out; exit 0 = pass, 1 = fail):
  tcp-offset   wrist_yaw_link -> Dex3 pinch point, measured from the MuJoCo model.
  waist-reach  extra forward reach that the waist adds (design doc 5.4 estimate vs measured).
  reach        recorded source-robot TCP poses -> mapper -> IK -> UpperBodyFilter -> FK residuals.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from gear_sonic.utils.teleop.xr_upperbody_bridge import BridgeConfig, UpperBodyFilter
from gear_sonic.utils.vla_adapter.dex3_pinch_mapper import DEX3_JOINT_ORDER, grip_to_hand_joints
from gear_sonic.utils.vla_adapter.gates import hands_too_close, pose_error
from gear_sonic.utils.vla_adapter.pink_17d_ik import Pink17DIK
from gear_sonic.utils.vla_adapter.workspace_mapper import load_workspace_config, source_tcp_to_g1_wrist

_REPO = Path(__file__).resolve().parents[2]
G1_XML = _REPO / "gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.xml"
DEFAULT_CFG = _REPO / "gear_sonic/config/vla_adapter/agilex_xvla.yaml"
STANDING = np.array([0, 0, 0, 0.2, 0.2, 0.2, -0.2, 0, 0, 0.6, 0.6, 0, 0, 0, 0, 0, 0], dtype=np.float64)
MAX_JOINT_STEP = 0.05  # rad per 50 Hz step, same as the adapter runtime
STEP_DT_S = 0.02
POS_TOL_M, ROT_TOL_DEG = 0.01, 5.0
PASS_RATIO = 0.90
SEED_SOLVES = 100  # 2 s of IK at dt 0.02
_SIDES = ("left", "right")
_REQUIRED = ("left_tcp", "right_tcp", "episode_index", "step_dt_s", "task")


def _write(out, report, rc):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return rc


def _mj_id(m, kind, name):
    i = _mj().mj_name2id(m, kind, name)
    if i < 0:
        raise ValueError(f"{G1_XML.name} has no {kind.name} named {name!r}")
    return i


def _mj():
    import mujoco

    return mujoco


def _collision_geom(m, body_id, name):
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body_id and m.geom_contype[g] != 0]
    if len(geoms) != 1:
        raise ValueError(f"expected exactly 1 collision geom on {name}, found {len(geoms)}")
    return geoms[0]


def _far_end(m, d, geom_id, origin):
    """Mesh vertex of a geom that is farthest from `origin` (world frame): the fingertip."""
    mesh = m.geom_dataid[geom_id]
    v = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
    world = v @ d.geom_xmat[geom_id].reshape(3, 3).T + d.geom_xpos[geom_id]
    return world[np.argmax(np.linalg.norm(world - origin, axis=1))]


def cmd_tcp_offset(args) -> int:
    """Pinch TCP = midpoint of the closest points of the thumb and index distal collision geoms at grip 1.0."""
    mj = _mj()
    m = mj.MjModel.from_xml_path(str(G1_XML))
    d = mj.MjData(m)
    report = {}
    for side in _SIDES:
        joint = lambda n: _mj_id(m, mj.mjtObj.mjOBJ_JOINT, f"{side}_hand_{n}_joint")
        body = lambda n: _mj_id(m, mj.mjtObj.mjOBJ_BODY, n)
        wrist = body(f"{side}_wrist_yaw_link")
        thumb, index = body(f"{side}_hand_thumb_2_link"), body(f"{side}_hand_index_1_link")
        g_thumb, g_index = _collision_geom(m, thumb, "thumb_2"), _collision_geom(m, index, "index_1")

        def pose(grip):
            for name, v in zip(DEX3_JOINT_ORDER, grip_to_hand_joints(side, grip)):
                d.qpos[m.jnt_qposadr[joint(name)]] = v
            mj.mj_kinematics(m, d)
            return d.xmat[wrist].reshape(3, 3), d.xpos[wrist]

        R_w, p_w = pose(1.0)
        fromto = np.zeros(6)
        gap = mj.mj_geomDistance(m, d, g_thumb, g_index, 1.0, fromto)
        if gap >= 1.0:
            raise ValueError(f"{side}: thumb and index are not within 1 m of each other (distmax)")
        pinch = R_w.T @ (0.5 * (fromto[:3] + fromto[3:]) - p_w)  # contact midpoint, wrist frame
        R_w, p_w = pose(0.5)
        tips = [_far_end(m, d, g, d.xpos[b]) for g, b in ((g_thumb, thumb), (g_index, index))]
        tip_mid = R_w.T @ (0.5 * (tips[0] + tips[1]) - p_w)
        T = np.eye(4)
        T[:3, 3] = pinch  # rotation stays identity: pinch frame axes = wrist axes
        report[side] = {
            "translation": pinch.tolist(),
            "wrist_T_pinch_tcp": T.tolist(),
            "definition": "midpoint of closest points of thumb_2/index_1 collision geoms at grip 1.0",
            "finger_gap_grip1_m": float(gap),
            "reference_fingertip_midpoint_grip0p5": tip_mid.tolist(),
        }
    return _write(args.out, report, 0)


_WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def _waist_fixed_ik() -> Pink17DIK:
    ik = Pink17DIK()
    lo, hi = ik.model.lowerPositionLimit.copy(), ik.model.upperPositionLimit.copy()
    for n in _WAIST:
        j = ik._robot.joint_to_dof_index[n]
        lo[j], hi[j] = -1e-4, 1e-4
    ik.model.lowerPositionLimit, ik.model.upperPositionLimit = lo, hi
    return ik


def _max_forward_reach(ik: Pink17DIK) -> tuple[float, list]:
    """Largest forward shift d (m, 1 cm grid) of both standing wrist targets that IK still reaches, and the waist q there."""
    base = ik.fk_wrists(STANDING)
    best, best_waist = 0.0, [0.0, 0.0, 0.0]
    for d in np.arange(0.0, 1.0, 0.01):
        targets = [T.copy() for T in base]
        for T in targets:
            T[0, 3] += d
        ik.seed(STANDING)
        for _ in range(SEED_SOLVES):
            q = ik.solve(*targets)
        errs = [pose_error(T, A) for T, A in zip(targets, ik.fk_wrists(q))]
        if any(p >= POS_TOL_M or np.degrees(r) >= ROT_TOL_DEG for p, r in errs):
            break
        best, best_waist = float(d), q[:3].tolist()
    return best, best_waist


def cmd_waist_reach(args) -> int:
    free_ik = Pink17DIK()
    j = free_ik._robot.joint_to_dof_index["waist_pitch_joint"]
    pitch_limit = [float(free_ik.model.lowerPositionLimit[j]), float(free_ik.model.upperPositionLimit[j])]
    (fixed, _), (free, free_waist) = _max_forward_reach(_waist_fixed_ik()), _max_forward_reach(free_ik)
    report = {
        "max_reach_waist_fixed_m": fixed,
        "max_reach_waist_free_m": free,
        "gain_m": free - fixed,
        "waist_pitch_limit": pitch_limit,
        "fixed_run_joints": {"fixed_at_0": list(_WAIST)},
        "free_run_joints": {"free": list(_WAIST), "pitch_limit": pitch_limit},
        # At the maximum yaw and roll stay 0 and pitch sits at its upper limit, so the gain is a pure pitch number
        # capped by the pitch limit.
        "waist_q_at_free_max_yaw_roll_pitch": free_waist,
        "design_estimate_pitch_gain_m": 0.15,  # design doc 5.4: URDF-geometry estimate, not a measurement
        "criterion": f"both wrists forward-shifted from standing pose, pos < {POS_TOL_M} m, rot < {ROT_TOL_DEG} deg",
    }
    return _write(args.out, report, 0)


def _evidence_missing(args, detail) -> int:
    return _write(args.out, {"verdict": "FAIL", "reason": "evidence_missing", "detail": detail}, 1)


def _ratio(ok, mask=None):
    ok = ok if mask is None else ok[mask]
    return float(ok.mean())


def cmd_reach(args) -> int:
    try:
        return _reach(args)
    except Exception as e:  # any crash must overwrite a stale report, never leave an old PASS behind
        return _evidence_missing(args, repr(e))


def _reach(args) -> int:
    poses_path = Path(args.poses)
    if not poses_path.is_file():
        return _evidence_missing(args, f"pose file not found: {poses_path}")
    with np.load(poses_path, allow_pickle=False) as z:
        missing = [k for k in _REQUIRED if k not in z.files]
        if missing:
            return _evidence_missing(args, f"missing keys: {missing}")
        data = {k: z[k] for k in _REQUIRED}
    n = len(data["episode_index"])
    if n < args.min_frames:
        return _evidence_missing(args, f"{n} frames < min_frames {args.min_frames}")
    if any(data[f"{s}_tcp"].shape != (n, 4, 4) for s in _SIDES) or len(data["task"]) != n:
        return _evidence_missing(args, "left_tcp/right_tcp/task shapes do not match episode_index")
    if data["step_dt_s"].shape != ():
        return _evidence_missing(args, f"step_dt_s must be a scalar, got shape {data['step_dt_s'].shape}")
    if not np.isclose(float(data["step_dt_s"]), STEP_DT_S):
        return _evidence_missing(args, f"step_dt_s {float(data['step_dt_s'])} != {STEP_DT_S}; resample to 50 Hz first")

    cfg_path = Path(args.config)
    cfg = load_workspace_config(cfg_path)
    ik = Pink17DIK()
    filt = UpperBodyFilter(BridgeConfig(max_joint_step=MAX_JOINT_STEP))
    ik_res, sent_res = np.zeros((n, 2)), np.zeros((n, 2))  # (frame, [pos m, rot deg]), worst of both arms
    too_close = np.zeros(n, dtype=bool)
    solver_error = np.zeros(n, dtype=bool)
    first_solver_error = None
    episodes = data["episode_index"]
    for ep in np.unique(episodes):
        idx = np.flatnonzero(episodes == ep)
        wrist = lambda i: [source_tcp_to_g1_wrist(cfg, s, data[f"{s}_tcp"][i]) for s in _SIDES]
        ik.seed(STANDING)
        for _ in range(SEED_SOLVES):  # 2 s convergence on the first pose
            q = ik.solve(*wrist(idx[0]))
        ik.seed(q)
        filt.seed(q)
        for i in idx:
            targets = wrist(i)
            try:
                q_ik = ik.solve(*targets)
            except Exception as e:  # e.g. a non-finite pose: this frame fails, the run goes on
                solver_error[i] = True
                first_solver_error = first_solver_error or repr(e)
                ik_res[i] = sent_res[i] = [np.inf, np.inf]
                continue
            q_sent = filt.apply(q_ik).astype(float)  # same order as the runtime: IK -> filter -> FK of sent values
            for res, q_eval in ((ik_res, q_ik), (sent_res, q_sent)):
                errs = [pose_error(T, A) for T, A in zip(targets, ik.fk_wrists(q_eval))]
                res[i] = [max(e[0] for e in errs), np.degrees(max(e[1] for e in errs))]
            palms = [ik.fk_frame(q_sent, f"{s}_hand_palm_link")[:3, 3] for s in _SIDES]
            too_close[i] = hands_too_close(*palms)  # the runtime holds instead of sending such a frame
    ok = lambda r: (r[:, 0] < POS_TOL_M) & (r[:, 1] < ROT_TOL_DEG)
    ok_sent, ok_ik = ok(sent_res) & ~too_close, ok(ik_res)
    tasks = data["task"].astype(str)
    pass_ratio = _ratio(ok_sent)
    report = {
        "verdict": "PASS" if pass_ratio >= PASS_RATIO else "FAIL",
        "pass_ratio": pass_ratio,  # sent-value residual and hands not too close
        "ik_pass_ratio": _ratio(ok_ik),  # IK-output residual: separates reach cause from speed cause (design 7.1.1)
        "per_task": {t: {"pass_ratio": _ratio(ok_sent, tasks == t), "n_frames": int((tasks == t).sum())} for t in np.unique(tasks)},
        "per_task_ik": {t: _ratio(ok_ik, tasks == t) for t in np.unique(tasks)},
        "hands_too_close_ratio": float(too_close.mean()),
        "n_solver_errors": int(solver_error.sum()),
        "first_solver_error": first_solver_error,
        "residual_sent": _pct(sent_res),
        "residual_ik": _pct(ik_res),
        "n_frames": n,
        "min_frames": args.min_frames,
        "max_joint_step": MAX_JOINT_STEP,
        "calibrated": cfg.calibrated,
        "config": str(cfg_path),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "poses": str(poses_path),
    }
    return _write(args.out, report, 0 if report["verdict"] == "PASS" else 1)


def _pct(res):
    """Percentiles over the finite rows only (failed frames are inf / NaN and are counted by the pass ratio)."""
    res = res[np.all(np.isfinite(res), axis=1)]
    if len(res) == 0:
        return dict.fromkeys(("pos_m_p50", "pos_m_p95", "rot_deg_p50", "rot_deg_p95"))
    return {
        "pos_m_p50": float(np.percentile(res[:, 0], 50)),
        "pos_m_p95": float(np.percentile(res[:, 0], 95)),
        "rot_deg_p50": float(np.percentile(res[:, 1], 50)),
        "rot_deg_p95": float(np.percentile(res[:, 1], 95)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("tcp-offset", cmd_tcp_offset), ("waist-reach", cmd_waist_reach), ("reach", cmd_reach)):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.set_defaults(fn=fn)
    r = sub.choices["reach"]
    r.add_argument("--poses", required=True)
    r.add_argument("--config", default=str(DEFAULT_CFG))
    r.add_argument("--min-frames", type=int, default=500)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
