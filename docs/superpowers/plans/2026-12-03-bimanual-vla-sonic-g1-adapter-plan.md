# 양팔 VLA → SONIC → G1 + Dex3 런타임 어댑터 (코어) 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 양팔 그리퍼 로봇의 EE 목표(20D)와 R²SI식 기본 동작을 G1 상체 17관절 + Dex3 손 관절로 바꿔 SONIC에 50 Hz로 보내는 어댑터 코어를 만들고, Phase 0~1 게이트를 측정한다.

**Architecture:** 어댑터는 새 프로세스 하나다. 이 프로세스는 `UpperBodyFrame` JSON을 ZMQ로 발행한다. 기존 `xr_upperbody_bridge.py --source zmq-json`이 그 JSON을 받아 SONIC `planner` 메시지로 보낸다. 그래서 시딩, 헤딩 고정, 손 변화율 제한, 정지 램프는 기존 브릿지 코드를 그대로 쓴다. 어댑터 안의 흐름은 `디코더 → 청크 스케줄러(Hold 상태 머신) → 작업공간 매퍼 → Pink 17D IK → UpperBodyFilter → 잔차 게이트 → JSON 발행`이다.

**Tech Stack:** Python 3.10, numpy, pinocchio (`pin`), Pink (`pin-pink`), qpsolvers + quadprog, pyzmq, msgpack, mujoco (Phase 0 측정용), pytest.

**Spec:** [docs/superpowers/specs/2026-12-03-bimanual-vla-sonic-g1-adapter-design.md](../specs/2026-12-03-bimanual-vla-sonic-g1-adapter-design.md). 실행자는 이 계획과 설계서를 함께 읽는다. 범위는 설계서 §1.2의 "범위 안" 행이다.

## Global Constraints

- **환경**: 기존 가상환경(`.venv`, `.venv_sim`, `.venv_teleop`, `.venv_inference`, `.venv_act`, `.venv_data_collection`), 시스템 Python, 기존 conda 환경에 아무것도 설치하지 않는다. 새 환경 `.venv_adapter`만 쓴다. (현재 어느 환경에도 `pink`가 없다.)
- **커밋**: 사용자가 요청할 때만 커밋하거나 푸시한다. 각 Task는 "테스트 통과" 상태로 끝내고 커밋 단계는 두지 않는다. 계획과 코드에 커밋 해시를 적지 않는다.
- **로봇**: 실기체 시험은 사용자가 입회할 때만 한다. 시뮬레이션은 `h100_174` 서버의 `jihun-`으로 시작하는 도커 컨테이너에서 돌린다.
- **기존 코드**: `decoupled_wbc/`와 `gear_sonic/utils/teleop/`의 기존 파일은 수정하지 않는다. import만 한다.
- **단일 바디 명령 작성자**: 어댑터는 Unitree DDS(`rt/lowcmd`, `rt/dex3/*/cmd`)에 쓰지 않는다. ZMQ JSON만 발행한다.
- **용어**: 코드와 문서에서 `17D-IK` 모드와 `3PT` 모드라는 이름만 쓴다. "Option B"는 쓰지 않는다.
- **스케일**: 절대 EE 소스(`pose_mode="absolute"`)에서는 `scale = [1, 1, 1]`만 허용한다.
- **증거 규칙**: 모든 게이트 스크립트는 JSON 보고서를 쓰고, 합격이면 종료 코드 0, 불합격이면 1을 낸다. 입력 파일이 없거나, 표본 수가 최소값보다 적거나, 필요한 피드백 필드가 없으면 불합격(`"reason": "evidence_missing"`)이다.
- **설정에 든 값**: `PLANNER_TIMEOUT` 1 s, `max_joint_step` 0.05 rad (어댑터 안의 필터와 브릿지 `--max-joint-step` 둘 다. 브릿지 기본값 0.03은 바꾸지 않는다), 손 스텝 0.25 rad, IK `dt` 0.02, 발행 50 Hz.
- **테스트 실행**: `.venv_adapter/bin/python -m pytest gear_sonic/tests/<파일> -v` (저장소 루트에서, `PYTHONPATH=.`).

## Review Focus

설계서가 암시하지만 놓치기 쉬운 입력들이다. 각 항목의 테스트는 표시한 Task에 들어 있다.

1. **NaN/Inf 또는 모양이 틀린 청크** (모델 서버 오류): 청크를 거부하고 HOLD를 유지해야 한다. 프레임을 발행하지 않거나 NaN을 발행하면 안 된다. → Task 6, Task 7
2. **정규화되지 않은 rot6d** (두 열이 평행하거나 0): Gram-Schmidt가 실패한다. 청크를 거부해야 한다. → Task 1
3. **늦게 온 청크** (지연이 청크 전체 길이보다 김, `k_start ≥ H`): 청크를 버리고 HOLD를 유지해야 한다. 인덱스 오류가 나면 안 된다. → Task 6
4. **피드백이 중간에 끊김** (`g1_debug` 500 ms 초과 무응답): SAFE_STOP으로 가고 `stop=true` 프레임을 보내야 한다. 옛 피드백으로 계속 추종하면 안 된다. → Task 6, Task 9
5. **도달 불가능한 목표가 계속 들어옴**: IK는 예외 없이 가장 가까운 해를 준다. 잔차 게이트가 HOLD로 바꿔야 한다. 팔이 한계에 붙은 채 계속 밀면 안 된다. → Task 5, Task 9

---

## File Structure

| 파일 | 책임 |
|---|---|
| `install_scripts/install_adapter.sh` | `.venv_adapter` 생성 |
| `gear_sonic/utils/vla_adapter/__init__.py` | 빈 파일 |
| `gear_sonic/utils/vla_adapter/canonical_types.py` | `CanonicalArmTarget`, `CanonicalBimanualChunk`, rot6d 변환, 청크 검증 |
| `gear_sonic/utils/vla_adapter/dex3_pinch_mapper.py` | 핀치 상수, 그립 스칼라 ↔ 7D 손 관절 |
| `gear_sonic/utils/vla_adapter/pink_17d_ik.py` | `BodyIKSolver` 50 Hz 래퍼, 시딩, 17D 추출, 손목 FK |
| `gear_sonic/utils/vla_adapter/workspace_mapper.py` | 소스 TCP ↔ G1 손목 변환, 카메라 결합 제약, 설정 로더 |
| `gear_sonic/utils/vla_adapter/gates.py` | 잔차 게이트, 양손 거리 게이트 |
| `gear_sonic/utils/vla_adapter/chunk_scheduler.py` | 50 Hz 리샘플, 지연 스킵, 블렌딩, Hold 상태 머신 |
| `gear_sonic/utils/vla_adapter/reverse_state_mapper.py` | G1 상태 → 소스 EE 상태(20D), 카메라 외참 |
| `gear_sonic/utils/vla_adapter/decoders/xvla_ee6d.py` | X-VLA `(H, 20)` → 청크 |
| `gear_sonic/utils/vla_adapter/decoders/r2si_primitives.py` | 기본 동작 6개 → 청크 |
| `gear_sonic/config/vla_adapter/agilex_xvla.yaml` | 소스 로봇별 변환 설정 |
| `gear_sonic/scripts/run_bimanual_vla_adapter.py` | 50 Hz 실행 진입점 |
| `gear_sonic/scripts/eval_adapter_reachability.py` | Phase 0 ① 게이트, TCP 오프셋 계산 |
| `gear_sonic/scripts/eval_adapter_sim_gates.py` | Phase 0 ②, Phase 1 Sim 게이트 판정 |
| `gear_sonic/tests/test_vla_adapter_*.py` | Task별 단위 테스트 |

설계서 §6과 다른 점 두 가지. (1) `gates.py`를 따로 둔다. 잔차 게이트는 IK와 필터 뒤에서 돌기 때문이다. (2) 설계서의 미터 폭 모드(`aperture_m` 역보간 LUT)는 만들지 않는다. 범위 안의 디코더 2종은 폭을 주지 않는다. RDT2를 붙일 때 만든다.

---

### Task 0: `.venv_adapter` 환경

**Files:**
- Create: `install_scripts/install_adapter.sh`
- Test: `gear_sonic/tests/test_vla_adapter_env.py`

**Interfaces:**
- Produces: `.venv_adapter/bin/python`. 이후 모든 Task가 이 인터프리터로 테스트를 돌린다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_ik_stack_imports():
    import pink, pinocchio, qpsolvers, zmq, msgpack, mujoco  # noqa: F401
    assert "quadprog" in qpsolvers.available_solvers
    from decoupled_wbc.control.robot_model.instantiation import instantiate_g1_robot_model
    from decoupled_wbc.control.teleop.solver.body.body_ik_solver import BodyIKSolver  # noqa: F401
    from gear_sonic.utils.teleop.xr_upperbody_bridge import UpperBodyFilter, frame_from_mapping  # noqa: F401
    robot = instantiate_g1_robot_model(waist_location="upper_body")
    assert robot.supplemental_info.hand_frame_names == {
        "left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
```

- [ ] **Step 2: `install_adapter.sh` 작성.** `install_scripts/install_mujoco_sim.sh`의 형식을 따른다(`uv venv .venv_adapter --python <같은 관리형 Python> --prompt gear_sonic_adapter`). 그 뒤 `uv pip install --python .venv_adapter/bin/python numpy==1.26.4 scipy pin pin-pink "qpsolvers[quadprog]" pyzmq msgpack msgpack-numpy mujoco pyyaml pytest`. 패키지를 editable로 설치하지 않는다. 저장소 루트를 `PYTHONPATH`로 쓴다.
- [ ] **Step 3: 스크립트를 실행한다.** 테스트의 import가 다른 모듈이 없어서 실패하면, 오류 메시지에 나온 그 모듈 하나만 설치 목록에 더한다. `torch`가 필요하다고 나오면 CPU 휠을 쓴다. 더한 모듈은 스크립트에 주석으로 이유를 적는다.
- [ ] **Step 4: 검증.** `PYTHONPATH=. .venv_adapter/bin/python -m pytest gear_sonic/tests/test_vla_adapter_env.py -v` → PASS. 그리고 `for v in .venv .venv_sim .venv_teleop .venv_inference; do $v/bin/python -c "import pink" 2>&1 | tail -1; done` → 네 줄 모두 `ModuleNotFoundError` (기존 환경을 건드리지 않았다는 증거).

---

### Task 1: 표준 데이터 계약

**Files:**
- Create: `gear_sonic/utils/vla_adapter/__init__.py`, `gear_sonic/utils/vla_adapter/canonical_types.py`
- Test: `gear_sonic/tests/test_vla_adapter_canonical.py`

**Interfaces:**
- Produces:
  - `CanonicalArmTarget(pos_m: np.ndarray(3), rot6d: np.ndarray(6), grip_closed: float)` (frozen dataclass)
  - `CanonicalBimanualChunk(created_monotonic_s: float, step_dt_s: float, frame_convention: Literal["source_base", "ee_delta_chunk_start", "g1_pelvis"], left: list[CanonicalArmTarget], right: list[CanonicalArmTarget])` (frozen dataclass). 설계서 §4의 `aperture_m`, `base_height_m`, `nav_cmd_vx_vy_wz`, `"source_arm_local"`는 범위 안에서 쓰는 곳이 없으므로 넣지 않는다.
  - `rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray` (3×3). 두 열이 평행하거나 길이가 `1e-6` 미만이면 `ValueError`.
  - `matrix_to_rot6d(R: np.ndarray) -> np.ndarray` (6,), 첫 두 열을 열 순서로 이어 붙인다: `[R[:,0], R[:,1]]`. 이것은 내부 표현이다. X-VLA의 행 우선 배치는 Task 7의 디코더가 바꾼다.
  - `arm_target_to_se3(t: CanonicalArmTarget) -> np.ndarray` (4×4), `se3_to_arm_target(T: np.ndarray, grip_closed: float) -> CanonicalArmTarget`
  - `validate_chunk(chunk) -> None`: 길이 0, 좌우 길이 불일치, NaN/Inf, `step_dt_s <= 0`, `grip_closed`가 `[0, 1]` 밖, 잘못된 rot6d이면 `ValueError`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_rot6d_roundtrip():
    R = pin.rpy.rpyToMatrix(0.3, -0.5, 1.1)
    np.testing.assert_allclose(rot6d_to_matrix(matrix_to_rot6d(R)), R, atol=1e-9)

def test_rot6d_unnormalized_input_is_orthonormalized():
    R = rot6d_to_matrix(np.array([2.0, 0, 0, 0.5, 3.0, 0]))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) > 0.999

@pytest.mark.parametrize("bad", [np.zeros(6), np.array([1.0, 0, 0, 2.0, 0, 0])])
def test_rot6d_degenerate_raises(bad):
    with pytest.raises(ValueError):
        rot6d_to_matrix(bad)

@pytest.mark.parametrize("mutate", ["nan_pos", "empty", "len_mismatch", "bad_dt", "grip_out_of_range", "bad_rot6d"])
def test_validate_chunk_rejects(mutate):
    with pytest.raises(ValueError):
        validate_chunk(make_chunk(mutate))   # make_chunk: 테스트 파일 안의 도우미
```

- [ ] **Step 2: 실패 확인.** `pytest gear_sonic/tests/test_vla_adapter_canonical.py -v` → import 오류로 FAIL.
- [ ] **Step 3: 위 Interfaces의 시그니처대로 구현.**
- [ ] **Step 4: 통과 확인.** 같은 명령 → PASS.

---

### Task 2: Dex3 핀치 매퍼

**Files:**
- Create: `gear_sonic/utils/vla_adapter/dex3_pinch_mapper.py`
- Test: `gear_sonic/tests/test_vla_adapter_dex3_pinch.py`

**Interfaces:**
- Produces:
  - 상수 (설계서 §5.5에서 그대로 복사):
    ```python
    DEX3_JOINT_ORDER = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
    DEX3_PINCH = {
        "left":  np.array([-0.379616,  0.516712,  0.121406, 0.0, 0.0, -1.278903, -0.419393], dtype=np.float32),
        "right": np.array([-0.379617, -0.516714, -0.121407, 0.0, 0.0,  1.278907,  0.419395], dtype=np.float32),
    }
    ```
    상수 위에 주석: 원본은 외부 XR 저장소의 `teleop/utils/dex3_controller_pinch.py`다. 그쪽 값이 바뀌면 이 값도 바꾼다.
  - `grip_to_hand_joints(side: Literal["left", "right"], grip_closed: float) -> np.ndarray` (7,) float32. `clip(c, 0, 1) * DEX3_PINCH[side]`. NaN이면 `ValueError`.
  - `hand_joints_to_grip(side, q_measured: np.ndarray) -> float`. `clip(q[5] / DEX3_PINCH[side][5], 0, 1)`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
from gear_sonic.scripts.verify_xr_dex3_controller_pinch import DEPLOY_HAND_HARD_MAX, DEPLOY_HAND_HARD_MIN

def test_constants_match_contact_margin_spec():
    assert DEX3_PINCH["left"][5] == pytest.approx(-1.278903)
    assert DEX3_PINCH["right"][5] == pytest.approx(1.278907)

@pytest.mark.parametrize("side", ["left", "right"])
def test_open_closed_and_middle(side):
    np.testing.assert_array_equal(grip_to_hand_joints(side, 0.0), np.zeros(7, np.float32))
    np.testing.assert_allclose(grip_to_hand_joints(side, 1.0), DEX3_PINCH[side])
    np.testing.assert_allclose(grip_to_hand_joints(side, 7.0), DEX3_PINCH[side])   # clip
    for c in np.linspace(0, 1, 11):
        q = grip_to_hand_joints(side, c)
        assert q[3] == 0.0 and q[4] == 0.0
        assert np.all(q >= DEPLOY_HAND_HARD_MIN[side]) and np.all(q <= DEPLOY_HAND_HARD_MAX[side])

@pytest.mark.parametrize("side", ["left", "right"])
def test_reverse_roundtrip(side):
    for c in (0.0, 0.25, 0.5, 1.0):
        assert hand_joints_to_grip(side, grip_to_hand_joints(side, c)) == pytest.approx(c, abs=1e-6)

def test_nan_raises():
    with pytest.raises(ValueError):
        grip_to_hand_joints("left", float("nan"))
```

- [ ] **Step 2: 실패 확인.** → FAIL (import 오류).
- [ ] **Step 3: 구현.**
- [ ] **Step 4: 통과 확인.** → PASS.

---

### Task 3: Pink 17D IK 래퍼

**Files:**
- Create: `gear_sonic/utils/vla_adapter/pink_17d_ik.py`
- Test: `gear_sonic/tests/test_vla_adapter_ik.py`

**Interfaces:**
- Consumes: `instantiate_g1_robot_model(waist_location="upper_body")`, `BodyIKSolver`, `BodyIKSolverSettings`, `G1_UPPER_BODY_JOINT_INDICES` (`xr_upperbody_bridge.py`).
- Produces:
  - `UPPER17_JOINT_NAMES: tuple[str, ...]` — 순서: `waist_yaw_joint, waist_roll_joint, waist_pitch_joint`, 그 뒤 `shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw` 각각을 `left_…_joint, right_…_joint` 순으로.
  - `upper17_from_body29(body_q: np.ndarray) -> np.ndarray` — `body_q[G1_UPPER_BODY_JOINT_INDICES]`.
  - `class Pink17DIK:`
    - `__init__(self, dt: float = 0.02, num_step_per_frame: int = 3, waist_pitch_limit: tuple[float, float] = (-0.25, 0.45))`
    - `seed(self, upper17: np.ndarray) -> None` — IK 내부 구성을 이 17관절 값으로 놓는다. 나머지 관절은 모델 기본값.
    - `solve(self, left_wrist_T: np.ndarray, right_wrist_T: np.ndarray) -> np.ndarray` — 골반 기준 4×4 손목 목표 → 17D (IsaacLab 순서). `seed` 전에 부르면 `RuntimeError`.
    - `fk_wrists(self, upper17: np.ndarray) -> tuple[np.ndarray, np.ndarray]` — 골반 기준 좌/우 `*_wrist_yaw_link` 4×4. IK 내부 상태를 바꾸지 않는다.
    - `fk_frame(self, upper17: np.ndarray, frame_name: str) -> np.ndarray` — 골반 기준 임의 프레임 4×4 (Task 5와 Task 8이 쓴다).
- **결정**: `BodyIKSolverSettings.ik_joint_limits`는 저장소 어디에서도 읽지 않는다. 그래서 래퍼는 `register_robot` 전에 Pinocchio 모델의 `lowerPositionLimit` / `upperPositionLimit`에서 `waist_pitch_joint` 값을 `waist_pitch_limit`으로 덮어쓴다. 골반은 고정 베이스로 본다(모든 포즈는 골반 프레임).

- [ ] **Step 1: 실패하는 테스트 작성**

```python
STANDING = np.array([0, 0, 0, 0.2, 0.2, 0.2, -0.2, 0, 0, 0.6, 0.6, 0, 0, 0, 0, 0, 0], dtype=np.float64)

def test_upper17_order_is_interleaved():
    body = np.arange(29, dtype=float)
    np.testing.assert_array_equal(upper17_from_body29(body),
        [12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])
    assert UPPER17_JOINT_NAMES[3] == "left_shoulder_pitch_joint"
    assert UPPER17_JOINT_NAMES[4] == "right_shoulder_pitch_joint"

def test_left_joint_moves_only_left_wrist():
    ik = Pink17DIK()
    l0, r0 = ik.fk_wrists(STANDING)
    q = STANDING.copy(); q[3] += 0.3            # left_shoulder_pitch
    l1, r1 = ik.fk_wrists(q)
    assert np.linalg.norm(l1[:3, 3] - l0[:3, 3]) > 0.02
    np.testing.assert_allclose(r1, r0, atol=1e-9)

def test_solve_before_seed_raises():
    with pytest.raises(RuntimeError):
        Pink17DIK().solve(np.eye(4), np.eye(4))

def test_seeded_solve_at_current_pose_does_not_jump():
    ik = Pink17DIK(); ik.seed(STANDING)
    q = ik.solve(*ik.fk_wrists(STANDING))
    assert np.max(np.abs(q - STANDING)) < 0.01

def test_reachable_target_converges():
    ik = Pink17DIK(); ik.seed(STANDING)
    l, r = ik.fk_wrists(STANDING)
    l = l.copy(); l[:3, 3] += [0.05, 0.03, 0.05]
    for _ in range(100):                         # 2초
        q = ik.solve(l, r)
    got, _ = ik.fk_wrists(q)
    assert np.linalg.norm(got[:3, 3] - l[:3, 3]) < 0.01

def test_waist_pitch_limit_holds_for_far_target():
    ik = Pink17DIK(); ik.seed(STANDING)
    l, r = ik.fk_wrists(STANDING)
    l = l.copy(); r = r.copy(); l[0, 3] += 1.0; r[0, 3] += 1.0
    for _ in range(200):
        q = ik.solve(l, r)
    assert -0.25 - 1e-6 <= q[2] <= 0.45 + 1e-6   # waist_pitch
    assert np.all(np.isfinite(q))

def test_solve_time_budget():
    ik = Pink17DIK(); ik.seed(STANDING)
    targets = ik.fk_wrists(STANDING)
    t = []
    for _ in range(200):
        t0 = time.perf_counter(); ik.solve(*targets); t.append(time.perf_counter() - t0)
    assert np.percentile(t, 99) < 0.005
```

- [ ] **Step 2: 실패 확인.** → FAIL (import 오류).
- [ ] **Step 3: 구현.** 17D ↔ 모델 `q`의 대응은 관절 이름으로 한다(`robot.dof_index(name)`). `solve`는 `BodyIKSolver.__call__({"left_wrist_yaw_link": T_l, "right_wrist_yaw_link": T_r})`를 부르고 결과에서 17개를 뽑는다. `test_solve_time_budget`이 떨어지면 `num_step_per_frame` 기본값을 2로 낮추고 `test_reachable_target_converges`가 여전히 통과하는지 본다. 고른 값은 설계서 §5.4 표에 적는다.
- [ ] **Step 4: 통과 확인.** → PASS.

---

### Task 4: 작업공간 매퍼와 설정

**Files:**
- Create: `gear_sonic/utils/vla_adapter/workspace_mapper.py`, `gear_sonic/config/vla_adapter/agilex_xvla.yaml`
- Test: `gear_sonic/tests/test_vla_adapter_workspace.py`

**Interfaces:**
- Consumes: Task 1의 `arm_target_to_se3`.
- Produces:
  - `WorkspaceConfig` (frozen dataclass): `pose_mode: Literal["absolute", "delta_chunk_start"]`, `T_pelvis_srcbase: dict[str, np.ndarray(4,4)]` (키 `"left"`, `"right"`. 소스 포즈가 팔마다 자기 베이스 프레임 기준이라서 팔별로 둔다. 베이스가 하나인 소스는 두 값을 같게 넣는다), `scale: np.ndarray(3)`, `p_center_src: dict[str, np.ndarray(3)]`, `R_src_to_g1: dict[str, np.ndarray(3,3)]` (키 `"left"`, `"right"`), `wrist_T_pinch_tcp: dict[str, np.ndarray(4,4)]`. 생성 시 검사: `pose_mode == "absolute"`인데 `scale != [1,1,1]`이면 `ValueError`.
  - `load_workspace_config(path: str | Path) -> WorkspaceConfig` (YAML).
  - `anchor_from_camera(T_pelvis_cam: np.ndarray, T_srcbase_cam: np.ndarray) -> np.ndarray` — `T_pelvis_cam @ inv(T_srcbase_cam)`. 팔별 베이스에서는 팔마다 한 번씩 부른다(`T_srcbase_cam`이 팔마다 다르다).
  - `source_tcp_to_g1_wrist(cfg, side, T_srcbase_tcp: np.ndarray) -> np.ndarray` — 설계서 §5.3의 순서: 위치는 `S * (R_base @ (p − p_center)) + R_base @ p_center + t_base` (스케일은 `R_base` 뒤에, 골반 프레임에서 곱한다. 설계서 §5.3-1의 순서)(스케일 1에서는 `T_pelvis_srcbase[side] @ T_srcbase_tcp`와 같다. `R_base`, `t_base`, `p_center`는 모두 `side`의 값이다), 자세는 `R_base @ R_tcp @ R_src_to_g1[side]`, 마지막에 `@ inv(wrist_T_pinch_tcp[side])`.
  - `g1_wrist_to_source_tcp(cfg, side, T_pelvis_wrist: np.ndarray) -> np.ndarray` — 위의 정확한 역변환.
- YAML 시작값: `pose_mode: absolute`, `scale: [1, 1, 1]`, `T_pelvis_srcbase`는 왼팔 평행이동 `[0.0, 0.30, -0.10]`, 오른팔 `[0.0, -0.30, -0.10]` + 단위 회전(자리표시값. 설계서 §7.1.1 사전 측정의 자유 앵커와 AgileX 시뮬레이션 URDF의 팔 간격 ±0.30 m에서 온 값이다. 카메라 결합 제약을 거치지 않았다), `R_src_to_g1`은 Piper 접근축 `+Z → +X` 회전(`[[0,0,-1],[0,1,0],[1,0,0]]`, 롤 0. 롤 부호는 Task 10의 뷰어 확인 대상), `wrist_T_pinch_tcp`는 평행이동 `[0.145, 0, 0]`(자리표시값). 파일 맨 위에 `calibrated: false`를 둔다. Task 10이 측정값을 넣고 `true`로 바꾼다. `load_workspace_config`는 이 값을 `cfg.calibrated: bool`로 준다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_forward_inverse_roundtrip():
    cfg = load_workspace_config(CFG_PATH)
    T = random_se3(seed=0)
    for side in ("left", "right"):
        back = g1_wrist_to_source_tcp(cfg, side, source_tcp_to_g1_wrist(cfg, side, T))
        np.testing.assert_allclose(back, T, atol=1e-9)

def test_absolute_mode_rejects_scale():
    with pytest.raises(ValueError):
        dataclasses.replace(load_workspace_config(CFG_PATH), scale=np.array([1.0, 0.67, 1.0]))

def test_anchor_from_camera_keeps_hand_eye_consistency():
    T_srcbase_cam, T_pelvis_cam = random_se3(1), random_se3(2)
    T_pelvis_srcbase = anchor_from_camera(T_pelvis_cam, T_srcbase_cam)
    p_src = np.array([0.4, -0.1, 0.2, 1.0])                  # 소스 베이스 좌표의 한 점
    p_cam_src = np.linalg.inv(T_srcbase_cam) @ p_src           # 소스 카메라가 본 좌표
    p_cam_g1 = np.linalg.inv(T_pelvis_cam) @ (T_pelvis_srcbase @ p_src)
    np.testing.assert_allclose(p_cam_g1, p_cam_src, atol=1e-9)

def test_each_arm_uses_its_own_source_base():
    cfg = load_workspace_config(CFG_PATH)                      # 시작값: 왼팔 y +0.30, 오른팔 y -0.30
    T = np.eye(4); T[:3, 3] = [0.25, 0.0, 0.27]                # 두 팔이 각자 베이스에서 같은 좌표를 낸 경우
    d = source_tcp_to_g1_wrist(cfg, "left", T)[:3, 3] - source_tcp_to_g1_wrist(cfg, "right", T)[:3, 3]
    np.testing.assert_allclose(d[1], 0.60, atol=0.02)          # 골반 프레임에서 팔 베이스 간격만큼 떨어진다
    for side in ("left", "right"):
        np.testing.assert_allclose(g1_wrist_to_source_tcp(cfg, side, source_tcp_to_g1_wrist(cfg, side, T)), T, atol=1e-9)

def test_tcp_offset_moves_wrist_back_along_approach_axis():
    cfg = load_workspace_config(CFG_PATH)
    T_w = source_tcp_to_g1_wrist(cfg, "left", np.eye(4))
    T_tcp = T_w @ cfg.wrist_T_pinch_tcp["left"]
    assert np.linalg.norm(T_tcp[:3, 3] - T_w[:3, 3]) == pytest.approx(0.145, abs=1e-6)
```

- [ ] **Step 2: 실패 확인.** → FAIL.
- [ ] **Step 3: 구현.** `dataclasses.replace`가 검사를 다시 타도록 검사는 `__post_init__`에 둔다.
- [ ] **Step 4: 통과 확인.** → PASS.

---

### Task 5: 잔차 게이트와 양손 거리 게이트

**Files:**
- Create: `gear_sonic/utils/vla_adapter/gates.py`
- Test: `gear_sonic/tests/test_vla_adapter_gates.py`

**Interfaces:**
- Produces:
  - `pose_error(T_target: np.ndarray, T_actual: np.ndarray) -> tuple[float, float]` — (위치 오차 m, 회전 오차 rad).
  - `class ReachGate:` `__init__(self, warn_pos_m=0.04, warn_rot_rad=math.radians(20), hold_pos_m=0.10, hold_frames=10)`; `update(self, e_pos_m: float, e_rot_rad: float) -> Literal["ok", "warn", "hold"]`; `reset(self) -> None`. `hold_pos_m`을 넘는 프레임이 `hold_frames`번 연속이면 `"hold"`. 한 번이라도 아래로 내려오면 연속 횟수는 0.
  - `hands_too_close(p_left_palm: np.ndarray, p_right_palm: np.ndarray, min_dist_m: float = 0.08) -> bool`.
- 잔차는 **필터를 거친 전송 값**의 FK로 잰다(설계서 §5.3-4). 이 모듈은 숫자만 받는다. 어느 값을 넣는지는 Task 9가 정한다. 설계서의 "손바닥-몸통 최소 거리"는 만들지 않는다. 기준 거리가 설계서에 없다. Phase 1 Sim에서 충돌이 보이면 그때 값을 정한다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_gate_levels():
    g = ReachGate()
    assert g.update(0.01, 0.0) == "ok"
    assert g.update(0.05, 0.0) == "warn"
    assert g.update(0.0, math.radians(25)) == "warn"

def test_hold_needs_ten_consecutive_frames():
    g = ReachGate()
    for _ in range(9):
        assert g.update(0.12, 0.0) == "warn"
    assert g.update(0.02, 0.0) == "ok"            # 연속이 끊긴다
    for _ in range(9):
        assert g.update(0.12, 0.0) == "warn"
    assert g.update(0.12, 0.0) == "hold"

def test_hands_too_close():
    assert hands_too_close(np.zeros(3), np.array([0.0, 0.07, 0.0]))
    assert not hands_too_close(np.zeros(3), np.array([0.0, 0.09, 0.0]))

def test_pose_error_values():
    T = np.eye(4); T[:3, 3] = [0.03, 0.04, 0.0]; T[:3, :3] = pin.rpy.rpyToMatrix(0, 0, 0.5)
    e_p, e_r = pose_error(np.eye(4), T)
    assert e_p == pytest.approx(0.05) and e_r == pytest.approx(0.5)
```

- [ ] **Step 2: 실패 확인.** → FAIL.
- [ ] **Step 3: 구현.**
- [ ] **Step 4: 통과 확인.** → PASS.

---

### Task 6: 청크 스케줄러와 Hold 상태 머신

**Files:**
- Create: `gear_sonic/utils/vla_adapter/chunk_scheduler.py`
- Test: `gear_sonic/tests/test_vla_adapter_hold_fsm.py`

**Interfaces:**
- Consumes: Task 1의 타입과 `validate_chunk`.
- Produces:
  - `class AdapterState(enum.Enum)`: `IDLE_UNSEEDED, HOLD, RAMP_TO_TRACK, TRACKING, SAFE_STOP`.
  - `@dataclass(frozen=True) class TargetPair`: `left: np.ndarray(4,4)`, `right: np.ndarray(4,4)`, `left_grip: float`, `right_grip: float`.
  - `class ChunkScheduler:`
    - `__init__(self, out_dt_s: float = 0.02, blend_s: float = 0.15, feedback_timeout_s: float = 0.5)`
    - `on_feedback(self, now: float, current: TargetPair) -> None` — 처음 부르면 `IDLE_UNSEEDED → HOLD`가 되고 `current`가 유지 목표가 된다. 매번 피드백 시각을 갱신한다.
    - `push_chunk(self, chunk: CanonicalBimanualChunk, now: float) -> bool` — 받아들이면 `True`. 거부 조건: `validate_chunk` 실패, 상태가 `IDLE_UNSEEDED` 또는 `SAFE_STOP`, `frame_convention`이 `"g1_pelvis"`가 아님, `k_start >= H`. 여기서 `k_start = ceil((now − chunk.created_monotonic_s) / chunk.step_dt_s)`.
    - `request_hold(self) -> None` — `TRACKING`/`RAMP_TO_TRACK` → `HOLD`. 유지 목표는 마지막으로 내보낸 목표.
    - `request_stop(self) -> None` — 어느 상태에서든 `SAFE_STOP`.
    - `step(self, now: float) -> tuple[AdapterState, TargetPair | None]` — `out_dt_s`마다 한 번 부른다. `IDLE_UNSEEDED`와 `SAFE_STOP`에서는 `None`. 피드백이 `feedback_timeout_s`보다 오래됐으면 `SAFE_STOP`. 청크를 다 쓰면 `HOLD`.
  - 스케줄러는 **골반 프레임의 핀치 TCP 포즈**만 다룬다. 소스 좌표 → 골반 변환은 디코더 뒤, 스케줄러 앞에서 한다(Task 9).
  - 리샘플: 위치는 선형 보간, 자세는 slerp, 그립은 선형 보간. 블렌딩: 새 청크를 받은 뒤 `blend_s` 동안, 마지막으로 내보낸 목표에서 새 청크의 현재 값으로 가중치를 0 → 1로 올린다.

- [ ] **Step 1: 실패하는 테스트 작성** (시각은 테스트가 직접 넘긴다. `time.sleep`을 쓰지 않는다.)

```python
def test_unseeded_emits_nothing_and_rejects_chunks():
    s = ChunkScheduler()
    assert s.step(0.0) == (AdapterState.IDLE_UNSEEDED, None)
    assert s.push_chunk(straight_chunk(t0=0.0), now=0.0) is False

def test_feedback_seeds_hold_at_current_pose():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    state, tgt = s.step(0.02)
    assert state is AdapterState.HOLD and same_pose(tgt, POSE_A)

def test_chunk_ramps_then_tracks_then_holds_last():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    chunk = straight_chunk(t0=0.0, start=POSE_A, end=POSE_B, steps=30, dt=1 / 30)   # 1초
    assert s.push_chunk(chunk, now=0.0)
    states, t = [], 0.0
    while t < 1.5:
        s.on_feedback(t, POSE_A); st, tgt = s.step(t); states.append(st); t += 0.02
    assert states[1] is AdapterState.RAMP_TO_TRACK and AdapterState.TRACKING in states
    assert states[-1] is AdapterState.HOLD and same_pose(tgt, POSE_B)

def test_no_step_exceeds_speed_of_chunk_plus_blend():
    # 블렌딩 때문에 불연속이 없어야 한다: 연속한 두 출력의 위치 차이 < 1 cm
    ...  # POSE_A 유지 중, POSE_A에서 5 cm 떨어진 곳에서 시작하는 청크를 넣는다

def test_latency_skip():
    s = ChunkScheduler(blend_s=0.0); s.on_feedback(0.0, POSE_A)
    chunk = straight_chunk(t0=0.0, start=POSE_A, end=POSE_B, steps=30, dt=1 / 30)
    assert s.push_chunk(chunk, now=0.5)            # 0.5초 늦음 → k_start = 15
    s.on_feedback(0.5, POSE_A); _, tgt = s.step(0.5)
    assert same_pose(tgt, pose_at(chunk, 15), atol=1e-6)

def test_chunk_older_than_its_length_is_dropped():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(straight_chunk(t0=0.0, steps=30, dt=1 / 30), now=1.2) is False
    s.on_feedback(1.2, POSE_A)
    assert s.step(1.2)[0] is AdapterState.HOLD

def test_nan_chunk_rejected_and_hold_kept():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.push_chunk(nan_chunk(t0=0.0), now=0.0) is False
    s.on_feedback(0.02, POSE_A)
    state, tgt = s.step(0.02)
    assert state is AdapterState.HOLD and same_pose(tgt, POSE_A)

def test_feedback_loss_goes_to_safe_stop_and_stays():
    s = ChunkScheduler(); s.on_feedback(0.0, POSE_A)
    assert s.step(0.4)[0] is AdapterState.HOLD
    assert s.step(0.6) == (AdapterState.SAFE_STOP, None)
    s.on_feedback(0.7, POSE_A)
    assert s.step(0.7)[0] is AdapterState.SAFE_STOP          # 자동 복귀 없음
    assert s.push_chunk(straight_chunk(t0=0.7), now=0.7) is False

def test_request_hold_freezes_last_emitted_target():
    ...  # TRACKING 중 request_hold() → 다음 step들이 같은 목표를 준다
```

- [ ] **Step 2: 실패 확인.** → FAIL.
- [ ] **Step 3: 구현.** `SAFE_STOP`에서 나오는 길은 없다. 새 `ChunkScheduler`를 만들어야 한다(프로세스 재시작과 같다).
- [ ] **Step 4: 통과 확인.** → PASS.

---

### Task 7: 디코더 2종

**Files:**
- Create: `gear_sonic/utils/vla_adapter/decoders/__init__.py`, `decoders/xvla_ee6d.py`, `decoders/r2si_primitives.py`
- Test: `gear_sonic/tests/test_vla_adapter_decoders.py`

**Interfaces:**
- Consumes: Task 1의 타입, Task 6의 `TargetPair`.
- Produces:
  - `decode_xvla_ee6d(raw: np.ndarray, *, created_monotonic_s: float, step_dt_s: float, pose_mode: Literal["absolute", "delta_chunk_start"], grip_binary: bool = True) -> CanonicalBimanualChunk`
    - `raw` 모양은 `(H, 20)`이어야 한다. 아니면 `ValueError`. NaN/Inf도 `ValueError`.
    - 팔 하나의 배치: `[0:3]` 위치, `[3:9]` rot6d, `[9]` 그리퍼. 왼팔이 앞 10개, 오른팔이 뒤 10개.
    - **rot6d 배치**: X-VLA는 행 우선이다(`R[:, :2].flatten()` = `[R00, R01, R10, R11, R20, R21]`). 내부 표현은 열 우선이므로 `r6.reshape(3, 2).T.reshape(6)`으로 바꾼 뒤 `rot6d_to_matrix`에 넣는다. 같은 파일에 `matrix_to_xvla_rot6d(R: np.ndarray) -> np.ndarray` (`R[:, :2].reshape(6)`)를 둔다. Task 8이 역방향에서 쓴다.
    - **프레임과 시간**: Soft-FOLD 체크포인트는 절대 포즈이고 팔마다 자기 베이스 프레임 기준이다. `step_dt_s`는 `1 / 15`(2초에 30스텝)이다.
    - 그리퍼: X-VLA 서버는 sigmoid를 이미 적용한 확률을 준다. `grip_binary=True`이면 `> 0.5 → 1.0`, 아니면 `0.0`. `False`이면 `clip(x, 0, 1)`.
    - **그리퍼 극성**: 체크포인트마다 다르다. Soft-FOLD는 값 1 = 닫힘(폭 < 0.02 m), RoboTwin 2.0 계열은 값 1 = 열림이다(데이터셋으로 확인). 그래서 키워드 인자 `grip_one_means_closed: bool = True`를 둔다. Soft-FOLD는 기본값을 쓴다.
    - `frame_convention`은 `pose_mode`에 따라 `"source_base"` 또는 `"ee_delta_chunk_start"`.
  - `apply_delta_chunk(chunk: CanonicalBimanualChunk, T_start_left: np.ndarray, T_start_right: np.ndarray) -> CanonicalBimanualChunk` — `"ee_delta_chunk_start"` 청크를 `"source_base"` 절대 청크로 바꾼다. 각 스텝: 위치 `p_start + Δp`, 자세 `R_start @ ΔR`.
  - 기본 동작 (모두 골반 프레임, 50 Hz, `frame_convention="g1_pelvis"`의 청크를 준다. 움직이지 않는 팔은 `current`의 포즈를 유지한다):
    - `move_tcp(current: TargetPair, side, T_target_tcp: np.ndarray, now: float) -> CanonicalBimanualChunk`
    - `shift_ee(current, side, dxyz_pelvis: np.ndarray, now)` — 자세는 그대로.
    - `rotate_ee(current, side, rotvec_pelvis: np.ndarray, now)` — TCP 위치는 그대로, 골반 축 기준 회전.
    - `move_ee(current, side, T_target_wrist: np.ndarray, wrist_T_pinch_tcp: np.ndarray, now)` — 손목 목표를 TCP 목표로 바꾼 뒤 `move_tcp`.
    - `grip(current, side, closed: float, now, duration_s: float = 0.5)`
    - `wait(current, seconds: float, now)`
    - 속도 제한: 선속도 최대 `0.15 m/s`, 각속도 최대 `0.8 rad/s`, 사다리꼴 프로파일(가속 구간 `0.2 s`). 동작 시간은 두 제한 중 더 긴 쪽을 따른다.
  - 이 시그니처는 본 계획이 정한 것이다. 실제 R²SI 하네스의 RPC 이름·인자와 잇는 일은 후속 설계서 4의 범위다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_xvla_layout_and_binary_grip():
    raw = np.zeros((30, 20)); raw[:, 3:9] = raw[:, 13:19] = [1, 0, 0, 1, 0, 0]      # 단위 회전, 행 우선 배치
    raw[:, 0:3] = [0.1, 0.2, 0.3]; raw[:, 10:13] = [0.4, 0.5, 0.6]; raw[:, 9] = 0.8; raw[:, 19] = 0.2
    c = decode_xvla_ee6d(raw, created_monotonic_s=1.0, step_dt_s=1 / 15, pose_mode="absolute")
    assert len(c.left) == len(c.right) == 30 and c.frame_convention == "source_base"
    np.testing.assert_allclose(c.left[0].pos_m, [0.1, 0.2, 0.3]); np.testing.assert_allclose(c.right[0].pos_m, [0.4, 0.5, 0.6])
    assert c.left[0].grip_closed == 1.0 and c.right[0].grip_closed == 0.0

def test_xvla_rot6d_is_row_major():
    R = pin.rpy.rpyToMatrix(0.3, -0.5, 1.1)                 # 비대칭 회전: 열 우선으로 읽으면 틀린다
    raw = np.zeros((30, 20)); raw[:, 3:9] = raw[:, 13:19] = R[:, :2].reshape(6)
    c = decode_xvla_ee6d(raw, created_monotonic_s=0.0, step_dt_s=1 / 15, pose_mode="absolute")
    np.testing.assert_allclose(arm_target_to_se3(c.left[0])[:3, :3], R, atol=1e-9)
    np.testing.assert_allclose(matrix_to_xvla_rot6d(R), R[:, :2].reshape(6))

def test_xvla_polarity_flag():
    ...  # grip_one_means_closed=False → 0.8은 0.0(열림)

@pytest.mark.parametrize("bad", [np.zeros((30, 14)), np.full((30, 20), np.nan), np.zeros((0, 20))])
def test_xvla_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        decode_xvla_ee6d(bad, created_monotonic_s=0.0, step_dt_s=1 / 30, pose_mode="absolute")

def test_apply_delta_chunk_composes_from_start_pose():
    ...  # Δp = [0.01, 0, 0], ΔR = I → 위치 = 시작 + [0.01, 0, 0], 자세 = 시작 자세

def test_move_tcp_respects_speed_limits_and_reaches_target():
    target = POSE_A.left.copy(); target[:3, 3] += [0.30, 0, 0]
    c = move_tcp(POSE_A, "left", target, now=0.0)
    p = np.array([t.pos_m for t in c.left])
    assert np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) / 0.02 <= 0.15 + 1e-6
    np.testing.assert_allclose(p[-1], target[:3, 3], atol=1e-6)
    assert c.step_dt_s == 0.02 and c.frame_convention == "g1_pelvis"
    assert all(np.allclose(t.pos_m, POSE_A.right[:3, 3]) for t in c.right)     # 다른 팔은 그대로

def test_rotate_ee_keeps_tcp_position_and_limits_angular_speed(): ...
def test_grip_ramps_linearly_and_keeps_pose(): ...
def test_wait_holds_pose_for_duration():
    c = wait(POSE_A, 1.0, now=0.0); assert len(c.left) == 50
```

- [ ] **Step 2: 실패 확인.** → FAIL.
- [ ] **Step 3: 구현.**
- [ ] **Step 4: 통과 확인.** → PASS.

---

### Task 8: 역방향 상태 매핑 (EE 공간)과 카메라 외참

**Files:**
- Create: `gear_sonic/utils/vla_adapter/reverse_state_mapper.py`
- Test: `gear_sonic/tests/test_vla_adapter_reverse_state.py`

**Interfaces:**
- Consumes: Task 2 `hand_joints_to_grip`, Task 3 `Pink17DIK.fk_wrists` / `fk_frame`, `upper17_from_body29`, Task 4 `g1_wrist_to_source_tcp`, Task 1 `matrix_to_rot6d`.
- Produces:
  - `g1_state_to_target_pair(ik: Pink17DIK, cfg: WorkspaceConfig, body_q: np.ndarray, left_hand_q: np.ndarray, right_hand_q: np.ndarray) -> TargetPair` — 골반 프레임의 현재 핀치 TCP 포즈와 그립 값. 스케줄러의 `on_feedback`에 넣는 값이다.
  - `g1_state_to_source_ee20(ik, cfg, body_q, left_hand_q, right_hand_q) -> np.ndarray` (20,) — X-VLA 배치의 가상 소스 상태. 팔마다 자기 소스 베이스 프레임 기준이다(`g1_wrist_to_source_tcp(cfg, side, ...)`). rot6d 칸은 Task 7의 `matrix_to_xvla_rot6d`(행 우선)로 채운다. 그리퍼 칸은 `grip_closed` 값(0~1).
  - `camera_extrinsics(ik, body_q: np.ndarray, mounts: dict[str, tuple[str, np.ndarray]]) -> dict[str, np.ndarray]` — `mounts[name] = (부모 링크 이름, T_link_cam 4×4)` → 골반 기준 `T_pelvis_cam`. `base_quat_measured`는 쓰지 않는다. 모든 포즈가 골반 프레임이기 때문이다.
- 관절 공간 소스(pi0 ALOHA)의 Source IK는 만들지 않는다(후속 설계서 2).

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_forward_then_reverse_recovers_source_pose():
    ik, cfg = Pink17DIK(), load_workspace_config(CFG_PATH)
    body = np.zeros(29); body[G1_UPPER_BODY_JOINT_INDICES] = STANDING
    ee20 = g1_state_to_source_ee20(ik, cfg, body, grip_to_hand_joints("left", 0.5), grip_to_hand_joints("right", 0.0))
    assert ee20.shape == (20,) and ee20[9] == pytest.approx(0.5, abs=1e-5) and ee20[19] == pytest.approx(0.0)
    T_l = np.eye(4); T_l[:3, 3] = ee20[0:3]; T_l[:3, :3] = rot6d_to_matrix(ee20[3:9].reshape(3, 2).T.reshape(6))   # 행 우선 → 열 우선
    wrist = source_tcp_to_g1_wrist(cfg, "left", T_l)
    np.testing.assert_allclose(wrist, ik.fk_wrists(STANDING)[0], atol=1e-6)

def test_camera_extrinsics_follow_waist_yaw():
    ik = Pink17DIK(); mounts = {"head": ("torso_link", np.eye(4))}
    b0 = np.zeros(29); b1 = b0.copy(); b1[12] = 0.4            # waist_yaw
    T0 = camera_extrinsics(ik, b0, mounts)["head"]; T1 = camera_extrinsics(ik, b1, mounts)["head"]
    assert pose_error(T0, T1)[1] == pytest.approx(0.4, abs=1e-6)

def test_missing_hand_feedback_raises():
    with pytest.raises(ValueError):
        g1_state_to_target_pair(Pink17DIK(), load_workspace_config(CFG_PATH), np.zeros(29), None, np.zeros(7))
```

- [ ] **Step 2: 실패 확인.** → FAIL.
- [ ] **Step 3: 구현.**
- [ ] **Step 4: 통과 확인.** → PASS.

---

### Task 9: 실행 진입점과 통합 테스트

**Files:**
- Create: `gear_sonic/scripts/run_bimanual_vla_adapter.py`
- Test: `gear_sonic/tests/test_vla_adapter_runtime.py`

**Interfaces:**
- Consumes: Task 1~8 전부. `ZMQStateSubscriber` (`gear_sonic/utils/data_collection/zmq_state_subscriber.py`, `get_msg()`는 최신 dict 또는 `None`), `UpperBodyFilter`, `BridgeConfig`, `frame_from_mapping` (`xr_upperbody_bridge.py`).
- Produces:
  - `class AdapterCore:` (ZMQ 없이 테스트할 수 있는 순수 로직)
    - `__init__(self, cfg: WorkspaceConfig, ik: Pink17DIK | None = None)`
    - `tick(self, now: float, feedback: dict | None) -> dict | None` — 50 Hz마다 한 번. 반환값은 브릿지에 보낼 JSON용 dict (`upper_body_position` 17개, `upper_body_velocity` 17개 0, `left_hand_joints` 7개, `right_hand_joints` 7개, `mode: 0`, `movement: [0, 0, 0]`, `speed: 0.0`, `stop: bool`). `IDLE_UNSEEDED`에서는 `None`. `SAFE_STOP`에 들어간 첫 tick은 `stop: true`인 dict, 그 뒤는 `None`.
    - `push_chunk(self, chunk: CanonicalBimanualChunk, now: float) -> bool` — `"source_base"` 청크는 `source_tcp_to_g1_wrist`의 TCP 단계까지 적용해 `"g1_pelvis"` 청크로 바꾼 뒤 스케줄러에 넣는다. `"ee_delta_chunk_start"`는 먼저 `apply_delta_chunk`(시작 포즈 = 현재 측정 포즈의 소스 좌표 값)를 적용한다.
    - `last_log: dict` — 그 tick의 기록: `t`, `state`, `e_pos_ik`, `e_rot_ik`, `e_pos_sent`, `e_rot_sent` (좌/우), `gate`, `palm_dist`, `ik_ms`, 목표 TCP 포즈, 보낸 17D.
  - `tick` 안의 순서: 피드백 → `g1_state_to_target_pair` → `scheduler.on_feedback` → `scheduler.step` → TCP 목표를 손목 목표로 → `ik.solve` → `UpperBodyFilter.apply` (처음 피드백에서 `filt.seed(upper17)`) → 필터를 거친 값의 `fk_wrists`로 잔차 계산 → `ReachGate.update` (`"hold"`이면 `scheduler.request_hold()`와 `ik.seed(보낸 값)`) → `hands_too_close`이면 `request_hold()` → `grip_to_hand_joints`.
  - CLI: `--config <yaml>`, `--source {replay,primitives}`, `--input <파일>`, `--feedback-host localhost`, `--feedback-port 5557`, `--pub-port 5560`, `--pub-topic xr_teleop`, `--log <jsonl 경로>` (필수), `--allow-uncalibrated` (없으면 `cfg.calibrated == false`일 때 시작을 거부한다), `--record-feedback <jsonl 경로>` (받은 피드백을 시각과 함께 그대로 적는다), `--record-only` (발행하지 않고 피드백만 기록한다. Task 11의 `kill` 게이트용), `--reanchor-measured` (`primitives` 모드에서 각 동작의 시작점을 `current_target` 대신 측정 포즈로 잡는다).
    - `replay` 입력: npz, 키 `raw` `(H, 20)`, `step_dt_s`, `pose_mode`. 피드백을 받은 뒤 한 번 밀어 넣는다.
    - `primitives` 입력: JSONL, 한 줄에 `{"op": "move_tcp" | "shift_ee" | "rotate_ee" | "move_ee" | "grip" | "wait", ...인자}`. 앞 동작의 청크가 끝나 `HOLD`가 되면 다음 줄을 실행한다.
    - 발행 형식: `토픽 문자열 + JSON` 한 프레임 (브릿지의 `--source zmq-json`이 읽는 형식).
    - `Ctrl+C`: `request_stop()` 뒤 `stop: true` 프레임을 한 번 보내고 끝낸다.
- 브릿지는 따로 띄운다. 명령은 Task 11에 있다.

- [ ] **Step 1: 실패하는 테스트 작성** (가짜 피드백 dict를 쓴다. ZMQ를 열지 않는다.)

```python
def fb(upper17=STANDING, lh=None, rh=None):
    body = np.zeros(29); body[G1_UPPER_BODY_JOINT_INDICES] = upper17
    return {"body_q_measured": body.tolist(), "left_hand_q": (lh if lh is not None else np.zeros(7)).tolist(),
            "right_hand_q": (rh if rh is not None else np.zeros(7)).tolist()}

def run(core, seconds, t0=0.0, feedback=fb):
    out, t = [], t0
    while t < t0 + seconds:
        out.append(core.tick(t, feedback() if feedback else None)); t += 0.02
    return out

def test_no_output_before_feedback():
    assert AdapterCore(CFG).tick(0.0, None) is None

def test_hold_frames_are_valid_bridge_frames_and_equal_measured_pose():
    frames = run(AdapterCore(CFG), 1.0)
    assert all(f is not None for f in frames)
    f = frame_from_mapping(frames[-1])                      # 브릿지가 받아들이는 형식
    np.testing.assert_allclose(f.upper_body_position, STANDING, atol=0.01)
    assert f.mode == 0 and not f.stop

def test_joint_step_never_exceeds_filter_limit_during_primitive():
    core = AdapterCore(CFG); run(core, 0.1)
    core.push_chunk(shift_ee(core.current_target, "left", np.array([0.10, 0, 0.05]), now=0.1), now=0.1)
    frames = [f for f in run(core, 3.0, t0=0.1)]
    q = np.array([f["upper_body_position"] for f in frames])
    assert np.max(np.abs(np.diff(q, axis=0))) <= 0.05 + 1e-6
    assert core.last_log["state"] == "HOLD" and core.last_log["e_pos_sent"]["left"] < 0.01

def test_unreachable_target_ends_in_hold_not_at_joint_limits():
    core = AdapterCore(CFG); run(core, 0.1)
    core.push_chunk(shift_ee(core.current_target, "left", np.array([1.0, 0, 0]), now=0.1), now=0.1)
    frames = run(core, 12.0, t0=0.1)
    assert core.last_log["state"] == "HOLD"
    assert frames[-1]["upper_body_position"] == frames[-10]["upper_body_position"]   # 멈춰 있다
    assert any(l == "hold" for l in core.gate_history)

def test_feedback_loss_sends_one_stop_frame_then_nothing():
    core = AdapterCore(CFG); run(core, 0.2)
    late = run(core, 1.0, t0=0.2, feedback=None)
    stops = [f for f in late if f is not None and f["stop"]]   # 0.5초 타임아웃 전의 HOLD 프레임은 정상이다
    assert len(stops) == 1 and stops[0]["stop"] is True

def test_nan_feedback_is_treated_as_missing():
    core = AdapterCore(CFG)
    bad = fb(); bad["body_q_measured"][15] = float("nan")
    assert core.tick(0.0, bad) is None

def test_grip_primitive_reaches_calibrated_pinch():
    core = AdapterCore(CFG); run(core, 0.1)
    core.push_chunk(grip(core.current_target, "right", 1.0, now=0.1), now=0.1)
    frames = run(core, 1.0, t0=0.1)
    np.testing.assert_allclose(frames[-1]["right_hand_joints"], DEX3_PINCH["right"], atol=1e-5)
    np.testing.assert_allclose(frames[-1]["left_hand_joints"], np.zeros(7), atol=1e-6)

def test_uncalibrated_config_refuses_to_start(tmp_path):
    assert main(["--config", str(CFG_PATH), "--source", "primitives", "--input", "x.jsonl", "--log", str(tmp_path / "l.jsonl")]) != 0
```

`AdapterCore`에는 테스트가 쓰는 읽기 전용 속성 두 개를 둔다: `current_target: TargetPair` (마지막으로 내보낸 목표), `gate_history: list[str]`.

- [ ] **Step 2: 실패 확인.** → FAIL.
- [ ] **Step 3: 구현.** `main(argv) -> int`는 설정 검사와 입력 파일 검사를 ZMQ를 열기 전에 한다.
- [ ] **Step 4: 통과 확인.** `pytest gear_sonic/tests/test_vla_adapter_runtime.py -v` → PASS. 그리고 전체: `pytest gear_sonic/tests/test_vla_adapter_*.py -v` → 전부 PASS.

---

### Task 10: Phase 0 ① — 도달률 게이트와 보정값

**Files:**
- Create: `gear_sonic/scripts/eval_adapter_reachability.py`
- Modify: `gear_sonic/config/vla_adapter/agilex_xvla.yaml` (측정값 기입)
- Test: `gear_sonic/tests/test_vla_adapter_reachability.py`

**Interfaces:**
- Consumes: `AdapterCore`가 쓰는 것과 같은 매퍼·IK·필터·게이트.
- Produces: CLI 하위 명령 세 개. 모두 `--out <json>`에 보고서를 쓴다.
  - `tcp-offset`: `gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.xml`을 mujoco로 읽는다. 손 관절을 `grip_to_hand_joints(side, 1.0)`(닫힌 핀치)으로 놓는다. 엄지 끝 마디와 검지 끝 마디 충돌 지오메트리의 최근접점 중점(접촉 중점)을 `*_wrist_yaw_link` 프레임으로 표현한다. 좌/우 `wrist_T_pinch_tcp`를 출력한다.
  - `waist-reach`: 허리를 0에 고정했을 때와 `waist_pitch_limit` 안에서 풀었을 때, 전방 목표에 대한 최대 도달 거리 차이(m)를 잰다. 설계서 §5.4의 추정값과 함께 보고한다.
  - `reach --poses <npz> --config <yaml> [--min-frames 500]`: npz의 키는 `left_tcp (N, 4, 4)`, `right_tcp (N, 4, 4)`, `episode_index (N,)`, `step_dt_s`, `task (N,)` (문자열)이다. 각 팔의 포즈는 그 팔의 소스 베이스 프레임 기준이다. 에피소드마다 첫 포즈에서 IK를 시딩하고(2초 수렴) 실행 경로와 같은 순서(IK → `UpperBodyFilter` → FK)로 돌린다. 프레임마다 전송 값 기준 잔차를 잰다.
    - 보고서: `pass_ratio` (위치 < 0.01 m 그리고 회전 < 5°인 프레임 비율), `per_task` 비율, 잔차 p50/p95, `n_frames`, `config_sha256`, `verdict`.
    - 판정: `pass_ratio >= 0.90` → `PASS`, 종료 코드 0. 그 밖은 `FAIL`, 종료 코드 1. 파일 없음, 키 없음, `N < min_frames` → `FAIL` + `"reason": "evidence_missing"`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_missing_pose_file_is_evidence_missing(tmp_path):
    rc = main(["reach", "--poses", str(tmp_path / "none.npz"), "--config", str(CFG_PATH), "--out", str(tmp_path / "r.json")])
    r = json.loads((tmp_path / "r.json").read_text())
    assert rc == 1 and r["verdict"] == "FAIL" and r["reason"] == "evidence_missing"

def test_too_few_frames_is_evidence_missing(tmp_path): ...     # N = 10

def test_reachable_poses_pass_and_far_poses_fail(tmp_path):
    near = poses_around_standing_tcp(n=600, radius_m=0.03)       # 테스트 도우미: 기준 자세 TCP 근처, 소스 좌표로 역변환
    far = poses_around_standing_tcp(n=600, radius_m=0.03, offset=[0.8, 0, 0])
    assert run_reach(tmp_path, near)["verdict"] == "PASS"
    r = run_reach(tmp_path, far); assert r["verdict"] == "FAIL" and "reason" not in r

def test_tcp_offset_is_in_front_of_wrist(tmp_path):
    r = run_tcp_offset(tmp_path)
    for side in ("left", "right"):
        assert 0.08 < r[side]["translation"][0] < 0.25          # 손목 +X 방향
    assert r["left"]["translation"][1] == pytest.approx(-r["right"]["translation"][1], abs=0.005)
```

- [ ] **Step 2: 실패 확인.** → FAIL.
- [ ] **Step 3: 구현.**
- [ ] **Step 4: 통과 확인.** → PASS.
- [ ] **Step 5: 보정값 기입.** `tcp-offset`과 `waist-reach`를 실행한다. `wrist_T_pinch_tcp`를 YAML에 넣는다. 두 보고서를 `docs/artifacts/vla-adapter-phase0/`에 둔다. Task 4의 `test_tcp_offset_moves_wrist_back_along_approach_axis`에 든 `0.145`를 측정값으로 바꾼다. 설계서 §5.3-3과 §5.4의 추정값 옆에 측정값을 적는다.
- [ ] **Step 6: 실제 소스 데이터로 게이트 실행 (사용자 결정 필요).** 이 단계에는 입력 두 가지가 필요하다. 계획 작성 시점에는 둘 다 없다.
  1. X-VLA AgileX 에피소드의 EE 포즈 npz. 데이터셋은 Soft-FOLD(`lerobot/xvla-soft-fold`)다. `observation.state`의 `[30:40]`이 왼팔, `[40:50]`이 오른팔(`xyz + 행 우선 rot6d + 그리퍼 폭 m`)이고 `[50]`이 시각(초)이다. `info.json`의 fps 20은 틀렸고 실제는 약 28.6 Hz이므로, 시각 열로 50 Hz 리샘플한다. 13개 parquet 파일 전부를 쓴다.
  2. 그 리그의 카메라 외참 `T_srcbase_cam`과 G1 쪽 카메라 장착 위치. 이 값으로 `anchor_from_camera`를 계산해 `T_pelvis_srcbase`를 YAML에 넣는다.

  두 입력이 있으면 `reach`를 실행한다. `PASS`이면 YAML의 `calibrated`를 `true`로 바꾼다. `FAIL`이면 설계서 §7.1.1에 따라 먼저 원인을 나눈다. 보고서의 IK 출력 잔차는 합격인데 전송 값 잔차만 불합격이면 속도 원인 조치(스텝 제한 0.08 → 재생 속도 낮춤)를 따른다. IK 출력 잔차부터 불합격이면 도달 원인 순서(과제 제한 → 배치 재탐색 → 허리 한계 확장 → 제외)를 따르고, 단계마다 보고서를 남긴다. **입력이 없으면 Phase 0 ①은 "증거 없음"으로 불합격이다.** 이때 `calibrated`는 `false`로 남는다. Task 11은 `--allow-uncalibrated`로 진행할 수 있다(기본 동작은 골반 프레임이라 소스 변환을 쓰지 않는다). Task 12의 실기체 단계와 후속 설계서 1(동결 VLA)은 진행할 수 없다.

---

### Task 11: Phase 0 ② + Phase 1 Sim 게이트

**Files:**
- Create: `gear_sonic/scripts/eval_adapter_sim_gates.py`, `docs/artifacts/vla-adapter-phase1/primitives_tracking.jsonl`, `docs/artifacts/vla-adapter-phase1/primitives_grasp.jsonl`
- Test: `gear_sonic/tests/test_vla_adapter_sim_gates.py`

**Interfaces:**
- Consumes: 어댑터 로그(JSONL, Task 9의 `last_log`를 tick마다 한 줄)와 `g1_debug` 기록(JSONL, Task 9의 `--record-feedback`).
- Produces: `eval_adapter_sim_gates.py <게이트> --adapter-log <jsonl> --feedback-log <jsonl> [--base-truth <jsonl>] [--kill-time T] --out <json>`. 게이트 이름과 합격 조건(설계서 §7.1의 값):

| 게이트 | 계산 | 합격 |
|---|---|---|
| `tracking` | 목표가 0.5초 이상 멈춘 구간에서, 측정 `body_q_measured`의 FK 손목과 전송 목표 손목의 오차 | 위치 p95 ≤ 0.025 m, 회전 p95 ≤ 10°, `ik_ms` p99 < 5 |
| `hold` | `TRACKING → HOLD` 뒤 10초 구간. 넘어짐은 `base_quat_measured`(IMU, `wxyz`)의 기울기로, 골반 이동과 높이는 `--base-truth`(시뮬레이터 베이스 참값)로 잰다 | 손목 위치 드리프트 ≤ 0.01 m, 골반 수평 이동 ≤ 0.03 m, 기울기 > 0.5 rad인 프레임 0개, 높이(z)가 시작값의 80% 아래로 내려간 프레임 0개. 구간 시작에서 측정 손목이 어댑터 목표에서 0.05 m 안에 있어야 한다 |
| `step` | 연속한 전송 17D의 차이. `--received-log <jsonl>`(배포가 받은 planner 메시지, `record_planner_messages.py`)를 주면 배포가 받은 것도 잰다: (a) 인계 스텝 = 첫 수신 어댑터 프레임과 배포의 직전 기준(1초 안에 온 브릿지 `upper_body_position`이 있으면 그것, 없으면 `--feedback-log`의 그 직전 `body_q_target` 상체 17), (b) 연속한 수신 프레임의 차이. 보고서에 `max_step_rad`(어댑터), `received_max_step_rad`, `handover_step_rad`를 적는다. `--received-log`를 주었는데 파일이나 필드가 없으면 증거 없음 | (a), (b)와 어댑터 프레임 모두 0.05 rad(+1e-6)를 넘는 프레임 0개 |
| `kill` | 어댑터 강제 종료 시각 뒤 5초 구간 (`--kill-time`으로 준다). `--adapter-log`가 필요하다(마지막 틱이 `TRACKING`이고 종료 시각 직전이어야 한다). 넘어짐은 `base_quat_measured`로, 높이는 `--base-truth`로 잰다 | 기울기 > 0.5 rad인 프레임 0개, 높이가 시작값의 80% 아래로 내려간 프레임 0개. 종료 시각에 측정 손목이 어댑터의 마지막 목표에서 0.05 m 안에 있어야 한다 |
| `grasp` | `--trials <json>`: 시행별 물체 높이 시계열 | 10회 중 8회 이상: 5 cm 이상 들어 3초 유지 |

  로그 파일 없음, 필요한 필드 없음(`base_quat_measured` 등), `--base-truth` 없음, 구간 길이 부족, 로봇이 어댑터 목표를 따라가지 않음, 시행 수가 10보다 적음 → `FAIL` + `"reason": "evidence_missing"`. `base_trans_measured`는 배포 코드의 고정 상수(`output_interface.hpp:191`)이므로 어느 게이트도 읽지 않는다.

  **라이브 실행의 선행 조건 (아직 없음)**: (1) 시뮬레이터 골반 참값을 `{t, pos}` JSONL로 남기는 베이스 참값 기록기, (2) `grasp` 게이트용 `trials.json`을 쓰는 도구, (3) 어댑터를 강제 종료하고 그 시각을 `time.monotonic()` 값으로 출력하는 종료 도구. 이 셋이 없으면 `hold`, `kill`, `grasp`는 "증거 없음" 불합격이다.

- [ ] **Step 1: 실패하는 테스트 작성.** 합성 로그로 게이트마다 세 경우를 만든다: 합격, 수치 불합격, 증거 없음. 예:

```python
def test_tracking_gate_thresholds(tmp_path):
    assert run_gate(tmp_path, "tracking", synth(pos_err=0.020, rot_err_deg=5, ik_ms=2))["verdict"] == "PASS"
    assert run_gate(tmp_path, "tracking", synth(pos_err=0.030, rot_err_deg=5, ik_ms=2))["verdict"] == "FAIL"

def test_hold_gate_needs_ten_seconds(tmp_path):
    r = run_gate(tmp_path, "hold", synth_hold(duration_s=4.0)); assert r["reason"] == "evidence_missing"

def test_hold_gate_without_base_truth_is_evidence_missing(tmp_path):
    r = run_gate(tmp_path, "hold", synth_hold(duration_s=12.0, truth=False)); assert r["reason"] == "evidence_missing"

def test_grasp_gate_counts(tmp_path):
    assert run_grasp(tmp_path, successes=8, trials=10)["verdict"] == "PASS"
    assert run_grasp(tmp_path, successes=7, trials=10)["verdict"] == "FAIL"
    assert run_grasp(tmp_path, successes=8, trials=8)["reason"] == "evidence_missing"
```

- [ ] **Step 2: 실패 확인.** → FAIL.
- [ ] **Step 3: 구현.** → PASS 확인.
- [ ] **Step 4: 시뮬레이션 스택을 띄운다** (`h100_174`, `jihun-`으로 시작하는 컨테이너). 구성 요소는 넷이다. (1) MuJoCo 시뮬레이터 `gear_sonic/scripts/run_sim_loop.py`. 로봇은 처음에 탄성 밴드에 매달려 있다. 밴드를 내리고 풀어서 서 있는 상태로 만든 뒤에 측정한다. 서 있는지는 시뮬레이터 베이스 참값(`--base-truth` 로그)의 높이와 관절 변화 0.05 rad 미만으로 확인한다(`base_trans_measured`는 고정 상수라서 쓰지 않는다). (2) `gear_sonic_deploy`를 `--input-type zmq_manager`로. (3) 브릿지:
  `python gear_sonic/utils/teleop/xr_upperbody_bridge.py --source zmq-json --source-port 5560 --source-topic xr_teleop --max-joint-step 0.05 --start-control --send-stop-on-exit --bind-host 127.0.0.1 --seed-limiter-from reference` (헤딩 고정은 기본값을 쓴다. `--seed-limiter-from reference`는 브릿지의 스텝 제한기를 측정 자세가 아니라 배포가 쓰던 기준 `body_q_target`에서 첫 프레임 때, 그리고 1초 넘게 끊긴 뒤에 다시 시작한다. 기준이 없으면 발행하지 않고 기다린다. `--allow-unseeded-start-control`은 쓰지 않는다.) (4) 어댑터: `run_bimanual_vla_adapter.py --source primitives --input <jsonl> --log <jsonl> --record-feedback <jsonl> --allow-uncalibrated`. (5) 브릿지보다 먼저 `gear_sonic/scripts/record_planner_messages.py --out <jsonl>`(루프백 5556의 수동 SUB). `step` 판정은 `--received-log <그 jsonl> --feedback-log <jsonl>`을 함께 준다.
- [ ] **Step 5: 측정 실행과 판정.**
  - `primitives_tracking.jsonl`: 양팔 `shift_ee` 여섯 방향(±5 cm), `rotate_ee` 두 번, 각 동작 뒤 `wait 1.0`, 마지막에 `wait 12.0`. 이 한 번의 실행으로 `tracking`, `hold`, `step` 게이트를 판정한다.
  - `tracking`이 위치 오차만으로 불합격이면: 설계서 §7.1의 폐루프 보정(Task 9의 `--reanchor-measured`)을 켜고 한 번 더 잰다. 이 플래그는 절대 이동(`move_tcp`, `move_ee`)의 시작 포즈만 측정 포즈에 다시 고정한다. `wait`, `grip`, `shift_ee`, `rotate_ee`에는 영향이 없다. 그래도 불합격이면 불합격으로 보고한다.
  - `kill`: 추종 중에 어댑터 프로세스를 `SIGKILL`로 끝낸다. 브릿지는 프레임이 없으면 발행을 멈추고, 배포 쪽은 1초 뒤 상체 제어를 지운다. 피드백 기록은 별도 기록기(같은 스크립트의 `--record-only` 모드)로 계속 남긴다. 판정에는 `--adapter-log`, `--kill-time`, `--base-truth`가 모두 필요하다.
  - `grasp`: 물체가 있는 장면(`pnp_cube_43dof.xml`)으로 10회. `run_sim_loop.py`가 이 장면을 불러올 수 없으면 여기서 멈추고 사용자에게 보고한다(게이트는 "증거 없음" 불합격).
  - 보고서와 로그는 `docs/artifacts/vla-adapter-phase1/`에 둔다.
- [ ] **Step 6: 결과 요약을 사용자에게 보고한다.** 게이트별 수치, 판정, 로그 경로. 불합격이나 "증거 없음"은 그대로 적는다.

---

### Task 12: Phase 1 실기체 게이트 (사용자 입회 필수)

**Files:**
- Create: `docs/artifacts/vla-adapter-phase1/real_robot_checklist.md`

**Interfaces:**
- Consumes: Task 11의 모든 Sim 게이트 `PASS` 보고서, Task 10의 `calibrated: true`.

- [ ] **Step 1: 시작 조건 확인.** Task 11의 다섯 게이트 보고서가 모두 `PASS`이고 `calibrated`가 `true`인지 확인한다. 하나라도 아니면 이 Task를 시작하지 않고 사용자에게 보고한다.
- [ ] **Step 2: 체크리스트 작성.** 내용: 비상 정지 담당자, 로봇 주변 1.5 m 비우기, 물체는 500 g 이하 스펀지, 실행 순서(배포 → 브릿지 → 어댑터), `Ctrl+C`의 정지 동작(곧은 팔 + tucked-thumb, 2초 복귀 + 2초 유지), 어댑터가 죽으면 1초 뒤 팔이 기본 자세로 돌아간다는 경고.
- [ ] **Step 3: 사용자와 함께 실행.** 무부하로 `primitives_tracking.jsonl` → `hold`, `step` 게이트 판정. 그 뒤 스펀지 파지 10회 → 8회 이상 성공이면 합격. 성공 여부는 사용자가 판정하고 시행별로 기록한다.
- [ ] **Step 4: 보고.** 결과를 `docs/artifacts/vla-adapter-phase1/`에 남기고 설계서 §7.1의 Phase 1 행 옆에 판정을 적는다.

---

## 계획이 다루지 않는 것

- 후속 설계서 1~5의 범위 전부 (동결 VLA 실증, pi0 ALOHA, VPP2, R²SI 하네스 연결, 파인튜닝).
- `3PT` 모드 출력. 설계서 §5.6-3의 확장점은 `AdapterCore.tick`에서 IK 단계를 건너뛰는 분기로 나중에 넣는다.
- 모델 서버에서 청크를 받는 네트워크 입력. `AdapterCore.push_chunk`가 그 경계다.
- `--harness-planner-hold` 이식.
