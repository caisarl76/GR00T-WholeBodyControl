import json
from pathlib import Path

import numpy as np
import pytest

from gear_sonic.scripts.eval_adapter_reachability import main
from gear_sonic.utils.vla_adapter.pink_17d_ik import Pink17DIK
from gear_sonic.utils.vla_adapter.workspace_mapper import g1_wrist_to_source_tcp, load_workspace_config

CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "vla_adapter" / "agilex_xvla.yaml"
STANDING = np.array([0, 0, 0, 0.2, 0.2, 0.2, -0.2, 0, 0, 0.6, 0.6, 0, 0, 0, 0, 0, 0], dtype=np.float64)


def poses_around_standing_tcp(n, radius_m, offset=(0.0, 0.0, 0.0), task="t0", side_offset=None, roll_deg=None):
    """Slow circle of radius_m around the standing-pose TCP (shifted by offset in the pelvis frame), in source frames."""
    cfg = load_workspace_config(CFG_PATH)
    wrists = dict(zip(("left", "right"), Pink17DIK().fk_wrists(STANDING)))
    t = np.arange(n) * 0.02
    circle = radius_m * np.stack([np.cos(2 * np.pi * t / 4), np.sin(2 * np.pi * t / 4), np.zeros(n)], axis=1)
    out = {}
    for side, T_w in wrists.items():
        poses = []
        for c in circle:
            T = T_w.copy()
            T[:3, 3] += np.asarray(offset) + c + np.asarray((side_offset or {}).get(side, (0, 0, 0)))
            if roll_deg is not None:  # rotate about the wrist +X (approach axis), in the wrist frame
                a = np.radians(roll_deg[len(poses)])
                T[:3, :3] = T[:3, :3] @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            poses.append(g1_wrist_to_source_tcp(cfg, side, T))
        out[f"{side}_tcp"] = np.array(poses)
    return dict(
        **out, episode_index=np.zeros(n, dtype=int), step_dt_s=np.array(0.02), task=np.array([task] * n)
    )


def run_reach(tmp_path, poses, min_frames=500):
    np.savez(tmp_path / "p.npz", **poses)
    rc = main(["reach", "--poses", str(tmp_path / "p.npz"), "--config", str(CFG_PATH),
               "--out", str(tmp_path / "r.json"), "--min-frames", str(min_frames)])
    r = json.loads((tmp_path / "r.json").read_text())
    r["rc"] = rc
    return r


def run_tcp_offset(tmp_path):
    assert main(["tcp-offset", "--out", str(tmp_path / "t.json")]) == 0
    return json.loads((tmp_path / "t.json").read_text())


def test_missing_pose_file_is_evidence_missing(tmp_path):
    rc = main(["reach", "--poses", str(tmp_path / "none.npz"), "--config", str(CFG_PATH), "--out", str(tmp_path / "r.json")])
    r = json.loads((tmp_path / "r.json").read_text())
    assert rc == 1 and r["verdict"] == "FAIL" and r["reason"] == "evidence_missing"


def test_too_few_frames_is_evidence_missing(tmp_path):
    r = run_reach(tmp_path, poses_around_standing_tcp(n=10, radius_m=0.03))
    assert r["rc"] == 1 and r["verdict"] == "FAIL" and r["reason"] == "evidence_missing"


def test_missing_key_is_evidence_missing(tmp_path):
    poses = poses_around_standing_tcp(n=600, radius_m=0.03)
    del poses["right_tcp"]
    r = run_reach(tmp_path, poses)
    assert r["rc"] == 1 and r["reason"] == "evidence_missing"


def test_reachable_poses_pass_and_far_poses_fail(tmp_path):
    r = run_reach(tmp_path, poses_around_standing_tcp(n=600, radius_m=0.03))
    assert r["rc"] == 0 and r["verdict"] == "PASS" and r["pass_ratio"] >= 0.90
    assert r["n_frames"] == 600 and len(r["config_sha256"]) == 64
    assert r["per_task"]["t0"] == {"pass_ratio": r["pass_ratio"], "n_frames": 600}
    assert r["hands_too_close_ratio"] == 0.0
    assert r["ik_pass_ratio"] >= r["pass_ratio"]
    r = run_reach(tmp_path, poses_around_standing_tcp(n=600, radius_m=0.03, offset=[0.8, 0, 0]))
    assert r["rc"] == 1 and r["verdict"] == "FAIL" and "reason" not in r
    assert r["ik_pass_ratio"] < 0.90  # reach cause, not speed cause


def test_filter_speed_limit_fails_sent_but_not_ik(tmp_path):
    # 60 deg wrist-roll square wave, 1 s per level: IK follows, the 0.05 rad/step filter cannot.
    roll = np.where((np.arange(600) // 50) % 2 == 0, -30.0, 30.0)
    r = run_reach(tmp_path, poses_around_standing_tcp(n=600, radius_m=0.0, roll_deg=roll))
    assert r["ik_pass_ratio"] >= 0.9 > r["pass_ratio"]
    assert r["rc"] == 1 and r["verdict"] == "FAIL" and "reason" not in r


def test_hands_too_close_frames_count_as_failed(tmp_path):
    squeeze = {"left": (0.0, -0.2, 0.0), "right": (0.0, 0.2, 0.0)}
    r = run_reach(tmp_path, poses_around_standing_tcp(n=600, radius_m=0.0, side_offset=squeeze))
    assert r["hands_too_close_ratio"] > 0.9
    assert r["rc"] == 1 and r["verdict"] == "FAIL" and r["pass_ratio"] < 0.1


def stale_pass(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps({"verdict": "PASS"}))


def reach_rc(tmp_path, npz_args=None):
    return main(["reach", "--poses", str(tmp_path / "p.npz"), "--config", str(CFG_PATH), "--out", str(tmp_path / "r.json")])


def test_corrupt_npz_overwrites_stale_pass(tmp_path):
    stale_pass(tmp_path)
    (tmp_path / "p.npz").write_bytes(b"not a zip")
    assert reach_rc(tmp_path) == 1
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["verdict"] == "FAIL" and r["reason"] == "evidence_missing"


def test_object_array_task_overwrites_stale_pass(tmp_path):
    stale_pass(tmp_path)
    poses = poses_around_standing_tcp(n=600, radius_m=0.03)
    poses["task"] = np.array(["t0"] * 600, dtype=object)
    np.savez(tmp_path / "p.npz", **poses)
    assert reach_rc(tmp_path) == 1
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["verdict"] == "FAIL" and r["reason"] == "evidence_missing"


def test_non_scalar_or_wrong_step_dt_is_evidence_missing(tmp_path):
    for bad in (np.full(600, 0.02), np.array(0.04)):
        poses = poses_around_standing_tcp(n=600, radius_m=0.03)
        poses["step_dt_s"] = bad
        r = run_reach(tmp_path, poses)
        assert r["rc"] == 1 and r["reason"] == "evidence_missing"


def test_missing_config_overwrites_stale_pass(tmp_path):
    stale_pass(tmp_path)
    np.savez(tmp_path / "p.npz", **poses_around_standing_tcp(n=600, radius_m=0.03))
    rc = main(["reach", "--poses", str(tmp_path / "p.npz"), "--config", str(tmp_path / "none.yaml"), "--out", str(tmp_path / "r.json")])
    r = json.loads((tmp_path / "r.json").read_text())
    assert rc == 1 and r["reason"] == "evidence_missing"


def test_nan_pose_fails_that_frame_without_crashing(tmp_path):
    stale_pass(tmp_path)
    poses = poses_around_standing_tcp(n=600, radius_m=0.03)
    poses["left_tcp"][300, 0, 3] = np.nan
    r = run_reach(tmp_path, poses)
    assert r["n_solver_errors"] == 1 and r["pass_ratio"] < 1.0 and "verdict" in r


def test_tcp_offset_is_in_front_of_wrist(tmp_path):
    r = run_tcp_offset(tmp_path)
    for side in ("left", "right"):
        assert 0.08 < r[side]["translation"][0] < 0.25  # wrist +X
        assert np.asarray(r[side]["wrist_T_pinch_tcp"]).shape == (4, 4)
    assert r["left"]["translation"][1] == pytest.approx(-r["right"]["translation"][1], abs=0.005)


def test_yaml_matches_tcp_offset_tool(tmp_path):
    r = run_tcp_offset(tmp_path)
    cfg = load_workspace_config(CFG_PATH)
    for side in ("left", "right"):
        np.testing.assert_allclose(cfg.wrist_T_pinch_tcp[side], r[side]["wrist_T_pinch_tcp"], atol=1e-12)


def test_waist_reach_reports_gain_and_estimate(tmp_path):
    assert main(["waist-reach", "--out", str(tmp_path / "w.json")]) == 0
    r = json.loads((tmp_path / "w.json").read_text())
    assert r["max_reach_waist_free_m"] >= r["max_reach_waist_fixed_m"] > 0.0
    assert r["design_estimate_pitch_gain_m"] == 0.15 and r["waist_pitch_limit"] == [-0.25, 0.45]
    assert r["free_run_joints"]["free"] and r["fixed_run_joints"]["fixed_at_0"]
    assert r["gain_m"] == pytest.approx(r["max_reach_waist_free_m"] - r["max_reach_waist_fixed_m"])


def test_many_nan_frames_still_give_a_strict_json_report_with_finite_percentiles(tmp_path):
    poses = poses_around_standing_tcp(n=600, radius_m=0.03)
    poses["left_tcp"][300:340, 0, 3] = np.nan  # more than 5 % of the frames: p95 over all rows would not be finite
    np.savez(tmp_path / "p.npz", **poses)
    reach_rc(tmp_path)

    def not_json(token):
        raise AssertionError(f"{token} is not JSON")

    r = json.loads((tmp_path / "r.json").read_text(), parse_constant=not_json)
    assert r["n_solver_errors"] == 40 and "non-finite" in r["first_solver_error"]
    for key in ("residual_sent", "residual_ik"):
        assert all(isinstance(v, float) and np.isfinite(v) for v in r[key].values())
    assert r["residual_sent"]["pos_m_p95"] < 0.01  # the percentiles describe the frames that were solved


def test_report_without_solver_errors_has_no_first_solver_error(tmp_path):
    r = run_reach(tmp_path, poses_around_standing_tcp(n=600, radius_m=0.03))
    assert r["n_solver_errors"] == 0 and r["first_solver_error"] is None
