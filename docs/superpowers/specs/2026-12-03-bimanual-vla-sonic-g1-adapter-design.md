# 양팔 그리퍼 VLA / 에이전트 → GEAR-SONIC → Unitree G1 + Dex3 런타임 어댑터 설계서

- **작성일**: 2026-12-03
- **상태**: 코어 범위 설계안 (§1.2 범위, Phase 0~1). 방식 1 `17D-IK` 기준. "Phase 0에서 확정"으로 표시한 상수는 아직 미정이다.
- **대상 하드웨어**: Unitree G1 (29-DoF 전신) + Unitree Dex3-1 양손 (손당 7-DoF)
- **기반 리서치 및 선행 명세**:
  - [reports/Bimanual VLA to G1 adapter.md](../../../reports/Bimanual%20VLA%20to%20G1%20adapter.md) (크로스 임바디먼트 리서치 보고서, 로컬 코드 정정 반영본)
  - [docs/superpowers/specs/2026-07-22-xr-dex3-controller-pinch-design.md](2026-07-22-xr-dex3-controller-pinch-design.md)
  - [docs/superpowers/specs/2026-07-24-xr-dex3-pinch-contact-margin-design.md](2026-07-24-xr-dex3-pinch-contact-margin-design.md)
  - [docs/source/tutorials/xr_upperbody_bridge.md](../../source/tutorials/xr_upperbody_bridge.md)
  - VPP2 / WorldScape-R²SI G1 이식 요구사항 조사 결과 및 기존 G1 하네스 브릿지(`19-g1-harness-bridge`, Hold 상태 머신, 동적 카메라 FK) 설계 맥락

---

## 1. 목적 및 핵심 의사결정 요약

본 문서는 평행 그리퍼 기반 양팔 로봇(ALOHA, AgileX Piper, ARX X5, Galaxea R1 계열 등)에서 학습된 **VLA / WAM 정책 및 에이전트 하네스(WorldScape-R²SI, VPP2 포함)**의 행동 출력을 받아, **GEAR-SONIC 전신 제어기**를 통해 **Unitree G1 + Dex3-1**을 구동하는 런타임 어댑터의 아키텍처와 구현 사양을 정의한다.

### 1.1 확정된 추진 원칙

1. **단계적 모델 운용 전략 (Frozen First → Conditional Fine-Tuning)**
   - **Stage 1 (동결 검증)**: 소스 모델 가중치를 **완전히 동결(Frozen)**한 상태로 먼저 구축·평가한다. 이를 위해 정방향 행동 변환(`Source Action → G1 17D + Dex3`)뿐 아니라 **역방향 상태 매핑(`G1 측정 상태 → 가상 소스 로봇 상태`)**과 카메라 시점/화각 정렬을 어댑터의 1차 범위에 포함한다.
   - **Stage 2 (파인튜닝 전환 게이트)**: 동결 상태에서 시각적 외형/시점 격차 등으로 인해 작업 성공률 하락이 심각하고 기구학·좌표계·카메라 배치 조정만으로 개선 가능성이 낮다고 판정될 경우(§7.2 전환 기준), 동일한 어댑터/수집 파이프라인 위에서 **소량 G1 원격조작 데이터 파인튜닝**으로 전환한다.
2. **제어 인터페이스 선택: 방식 1 — 외부 Pink IK + 17자유도 상체 관절 전송 (`17D-IK` 모드)**
   - 외부 미분 IK([body_ik_solver.py](../../../decoupled_wbc/control/teleop/solver/body/body_ik_solver.py), Pink 기반)로 허리 3관절 + 양팔 14관절을 풀어 `upper_body_position` (17D) 및 양손 `left_hand_joints` / `right_hand_joints` (7D×2)를 SONIC `planner` ZMQ 토픽으로 50 Hz 송신한다.
   - 로컬 저장소에 IK·브릿지·안전 필터·핀치 프리셋이 이미 검증되어 있으며, 매 프레임 IK 잔차(Residual)로 도달 불가능 목표를 사전 차단할 수 있고 팔꿈치/허리 자세를 직접 제어할 수 있다.
   - SONIC 3-point 손목 포즈 직접 입력(**`3PT` 모드**)은 본 단계의 주 구현 대상에서 제외하되, 상위 좌표 변환 계층을 공유하므로 추후 A/B 비교가 필요할 때 출력 패커만 교체할 수 있도록 모듈 경계를 분리한다.
3. **용어 충돌 방지 규약**
   - 저장소 내 기존 문서 [docs/option_b_vla_sonic_pipeline_spec.md](../../option_b_vla_sonic_pipeline_spec.md)의 "Option B"는 *45D hybrid 3-point 명령 기반 VLA 학습 파이프라인*을 뜻하는 반면, 리서치 보고서의 "option (b)"는 *외부 IK 기반 17D 관절 주입*을 뜻한다. 혼동을 막기 위해 본 설계서와 코드에서는 알파벳 표기 대신 **`17D-IK` 모드**와 **`3PT` 모드**로만 표기한다.
4. **단일 바디 명령 작성자(Single Body Writer) 안전 경계**
   - 어댑터 프로세스는 절대 Unitree DDS `rt/lowcmd`나 `rt/dex3/*/cmd`를 직접 쓰지 않는다. 오직 ZMQ `command` 및 `planner` 메시지만 발행하며, `gear_sonic_deploy --input-type zmq_manager`가 유일한 전신·손 하드웨어 명령 작성자로 남는다.

### 1.2 본 설계서의 범위

아래 항목들은 서로 독립인 프로젝트다. 본 설계서는 코어만 다룬다. 나머지는 후속 설계서에서 다룬다.

| 구분 | 항목 |
|---|---|
| **범위 안 (본 설계서)** | Module C~F (좌표 매핑, Pink `17D-IK`, Dex3 핀치, SONIC 브릿지), Module B의 청크 스케줄러와 Hold 상태 머신, 디코더 2종(`xvla_ee6d`, `r2si_primitives`), Module A 중 EE 공간 역방향 상태 매핑과 카메라 외참 계산, Phase 0~1 검증 |
| **후속 설계서 1** | Phase 2 동결 VLA 실증 (X-VLA / GR00T N1.7 `xdof` 카메라 배치와 평가) |
| **후속 설계서 2** | pi0 ALOHA 디코더와 관절 공간 역방향 IK 상태 매핑 |
| **후속 설계서 3** | VPP2 디코더, T자 합성기, 오버랩 파이프라이닝 |
| **후속 설계서 4** | R²SI 하네스 교체 전체(34개 스킬, WAM 연결) |
| **후속 설계서 5** | Stage 2 G1 파인튜닝 (§7.2는 전환 기준만 기록) |

범위 밖 항목의 서술(§2 표, §5.1~5.2 일부, §7 Phase 2~3)은 코어의 모듈 경계를 정하기 위한 참고 정보다. 구현 계획에는 넣지 않는다.

---

## 2. 상위 모델·에이전트 통합 범위 (일반 VLA + VPP2 + WorldScape-R²SI)

일반 양팔 VLA(X-VLA, GR00T N1.7, pi0 ALOHA)와 별도로 검토된 **VPP2** 및 **WorldScape-R²SI**는 모두 *"고정 베이스 양팔(특히 ARX X5) + 1D 평행 그리퍼 + 정지형 시뮬레이터"*를 전제로 작성되어 G1에 바로 올릴 수 없다. 그러나 아래 표와 같이 본 `17D-IK` 어댑터를 **공통 실행 하부 계층(Execution Substrate)**으로 설계하면, 각 모델·에이전트의 로봇 종속부를 중복 개발 없이 흡수할 수 있다.

| 상위 시스템 | 현재 공개 코드의 제약 | 본 어댑터가 흡수하는 공통 기능 | 시스템별 추가 필요 요소 및 적용 우선순위 |
|---|---|---|---|
| **X-VLA (`ee6d`) / GR00T N1.7 (`xdof`)** | 20D EE 또는 상대 `XYZ_ROT6D` + 1D 그리퍼 출력, 고정 탁상 시점 가정 | 20D 정규화, 작업공간 매핑, Pink `17D-IK`, Dex3 2지 핀치 보간, 50 Hz 스트리밍, 역방향 상태 매핑 | **Stage 1 최우선 검증 대상** (FK 불필요, Apache-2.0 가중치 확보 용이). 카메라 배치 정렬 필요 |
| **pi0 ALOHA** | 14D 관절 공간 출력(`adapt_to_pi` 부호 반전 + 자체 각도 그리퍼 단위) | 역변환 후 Pinocchio ViperX/ALOHA FK → 동일한 20D EE 파이프라인 및 역방향 IK 상태 주입 | **Stage 1 두 번째 검증 대상** (관절 공간 소스 모델의 정/역방향 FK·IK 경로 검증) |
| **WorldScape-R²SI** | ① 하네스가 ARX X5 URDF·속도 한계에 하드코딩, ② cuRobo 계획기 및 6개 기본 동작이 월드 EE 기준, ③ 호출당 수~수십 초 지연(에피소드당 37~40분) 동안 실기체 대기 필요, ④ Flash/Memory WAM 2종이 X5 관절로 학습됨 | ① X5 하네스/cuRobo를 본 어댑터의 **G1 명세 + Cartesian 보간 + Pink `17D-IK`**로 교체, ② **Hold 상태 머신**으로 에이전트 추론 중 자세 유지, ③ **실시간 G1 상체/목 FK 카메라 외참 계산** 제공 | **WAM 없이 에이전트 + 기본 동작 6개(`move_tcp`, `move_ee`, `shift_ee`, `rotate_ee`, `grip`, `wait`)만으로 즉시 G1 연결 가능**(선행 성공 2회 모두 WAM 호출 0회). 34개 탁상 스킬 중 양팔/그리퍼 기본 스킬부터 선별 이식, WAM 2종(80GB×2 추론, 4-GPU 학습)은 Stage 2 이후 선택 연결 |
| **VPP2** | ① RoboDojo ARX X5 16D 절대 EE(`pos 3 + quat 4 + grip 1` × 2) 고정, ② T자 합성 이미지 입력, ③ 24스텝(0.96s) 생성에 약 0.90s 소요(~56GB VRAM), ④ 재학습 시 96 GPU급 대규모 연산 및 영상 사전학습 의존 | ① 16D quat → 20D rot6d 디코더, ② **비동기 청크 지연 보상(`t - t0` 스킵 + 블렌딩)**, ③ 헤드+양손목 **T자 영상 합성기**, ④ ARX X5 작업공간 매핑 | Stage 1에서는 ARX X5 공개 가중치 동결 상태로 통신·지연 보상·합성기만 스모크 검증 가능. 단, 실기체 파인튜닝(Stage 2) 시 **96 GPU급 학습 장벽**이 가장 크므로 재학습 우선순위는 GR00T N1.7 / X-VLA / R²SI보다 낮게 배정 |

---

## 3. 전체 시스템 아키텍처 및 데이터 흐름

```mermaid
flowchart TD
    subgraph Upstream["원격 GPU 추론 서버 / 에이전트 계층 (Off-board, 48~80GB×2 VRAM)"]
        VLA["동결 VLA 서버<br/>(X-VLA / GR00T N1.7 xdof / pi0 ALOHA)"]
        VPP2["VPP2 정책 서버<br/>(16D Abs EE, ~0.90s/chunk)"]
        R2SI["WorldScape-R²SI 에이전트<br/>(6개 기본 동작 RPC + 선택적 WAM)"]
    end

    subgraph Adapter["G1 Bimanual Runtime Adapter (신규 구현 + 로컬 모듈 결합)"]
        Obs["Module A: 관측·역방향 상태 변환기<br/>- 카메라 리사이즈 / VPP2 T자 합성<br/>- 실시간 G1 FK 카메라 외참(Extrinsics)<br/>- 역방향 상태 매핑 (G1 FK → Source IK + 그리퍼 폭)"]
        Dec["Module B: 모델별 디코더 & 비동기/Hold 스케줄러<br/>- 20D 내부 표현 [xyz, rot6d, grip]×2 통일<br/>- Source Pinocchio FK (관절 모델용)<br/>- 지연 스킵(Latency Skip) & 청크 Slerp 블렌딩<br/>- Hold 상태 머신 (TRACKING / HOLD / RAMP / STOP)"]
        Map["Module C: 좌표계·작업공간 매핑 & 도달성 게이트<br/>- Source Base → G1 Pelvis/Torso 강체 변환 (Anchor)<br/>- 접근축 회전 보정 + Dex3 핀치 TCP 역오프셋<br/>- IK 사후 잔차(Residual) 및 양손 거리 검사"]
        IK["Module D: 외부 Pink 17D IK (50 Hz)<br/>- BodyIKSolver (dt=0.02, waist 3 + arm 14)<br/>- 측정 관절 초기 시딩 & 속도/한계 클램프"]
        Hand["Module E: 보정된 Dex3 핀치 보간기<br/>- 대칭 API 순서 [thumb0..2, mid0..1, idx0..1]<br/>- 접촉 마진 핀치 벡터 선형 보간 + 0.25 rad/step 제한"]
        Bridge["Module F: SONIC Planner 송신 브릿지 (50 Hz)<br/>- xr_upperbody_bridge 안전 필터 (어댑터 0.05 rad/step)<br/>- 헤딩 앵커링 & 정지 램프(tucked-thumb)"]
    end

    subgraph Deploy["온보드 / 로컬 실시간 제어 (gear_sonic_deploy --input-type zmq_manager)"]
        ZMQ["ZMQ Input Thread (100 Hz)<br/>command / planner 수신"]
        Planner["Kinematic Planner (10 Hz) +<br/>17D Upper-Body Reference Overwrite"]
        SONIC["SONIC Encoder + Decoder (50 Hz)<br/>→ 29-DoF Body PD Targets (500 Hz DDS)"]
        Dex3["Dex3Hands Driver<br/>→ rt/dex3/left,right/cmd (MAX_DELTA_Q=0.25)"]
        Debug["ZMQ g1_debug + Hand State 피드백<br/>(tcp://*:5557)"]
    end

    VLA --> Dec
    VPP2 --> Dec
    R2SI --> Dec
    Dec --> Map --> IK --> Bridge
    Dec --> Hand --> Bridge
    Bridge -->|"ZMQ command/planner (5556)"| ZMQ
    ZMQ --> Planner --> SONIC
    ZMQ --> Dex3
    Debug -->|"body_q_measured, base_quat_measured, left/right_hand_q"| Obs
    Debug -->|"초기 시딩 / 폐루프 리앵커링"| IK
    Obs -->|"변환된 영상 + 가상 소스 상태 + 카메라 외참"| Upstream
```

---

## 4. 내부 표준 데이터 계약 (Canonical Representation)

모델별 디코더(Module B 앞단) 이후의 모든 파이프라인은 아래 단일 구조체 `CanonicalBimanualFrame`만을 처리한다.

```python
@dataclass(frozen=True)
class CanonicalArmTarget:
    pos_m: np.ndarray      # shape (3,), float64 — 기준 프레임 내 그리퍼/핀치 TCP 위치 [m]
    rot6d: np.ndarray      # shape (6,), float64 — 회전행렬 앞 2열을 열 순서로 이은 값 [R[:,0], R[:,1]] (Gram-Schmidt 정규화). 소스 모델의 배치가 다르면 디코더가 바꾼다
    grip_closed: float     # float in [0.0, 1.0] — 0.0 = 완전 열림, 1.0 = 완전 닫힘(핀치 접촉)
    aperture_m: float | None = None  # 소스 모델이 물리 폭(m)을 줄 때만 채움 (선택적 1:1 폭 매핑용)

@dataclass(frozen=True)
class CanonicalBimanualChunk:
    created_monotonic_s: float
    step_dt_s: float                       # 소스 청크의 시간 간격 (예: 1/25s, 1/15s. X-VLA Soft-FOLD는 2초에 30스텝이라 1/15s)
    frame_convention: Literal["source_base", "source_arm_local", "ee_delta_chunk_start", "g1_pelvis"]
    left: list[CanonicalArmTarget]         # 길이 H
    right: list[CanonicalArmTarget]        # 길이 H
    base_height_m: float | None = None     # 리프트/스쿼트 높이 명령 (없으면 -1.0 기본값)
    nav_cmd_vx_vy_wz: tuple[float, float, float] = (0.0, 0.0, 0.0)  # 초기 정적 탁상 작업은 0 고정
```

**코드와의 차이 (코어 범위)**: 코드의 골반 프레임 이름은 `"g1_pelvis"`다(`"g1_pelvis_world"`가 아니다). `aperture_m`, `base_height_m`, `nav_cmd_vx_vy_wz`는 코어 범위에서 구현하지 않았다. 코드의 `CanonicalArmTarget`과 `CanonicalBimanualChunk`에는 이 필드가 없다.

---

## 5. 모듈별 상세 설계 사양 (로컬 코드 정정 사항 반영)

### 5.1 Module A — 관측 전처리 및 역방향 상태 매핑 (Frozen 모드 핵심)

동결된 소스 VLA는 학습 당시의 **소스 로봇 고유수용성 감각(`observation.state`)**과 **카메라 시점**을 기대한다. G1 관절값을 그대로 넣으면 분포 이탈(OOD)이 발생하므로 다음 3가지를 수행한다.

1. **역방향 상태 매핑 (`G1 State → Virtual Source Proprioception`)**
   - 입력: `g1_debug` ZMQ 스트림([xr_upperbody_bridge.py](../../../gear_sonic/utils/teleop/xr_upperbody_bridge.py#L260-L298))의 `body_q_measured` (29D) 및 측정된 좌/우 손 관절 `left_hand_q` / `right_hand_q` (7D×2). 실제 Dex3 손 상태는 `left_hand_q` / `right_hand_q`다. `left_hand_q_measured` / `right_hand_q_measured`는 측정값이 아니라 배포 쪽 손 명령의 에코다(손 명령이 없으면 주먹 상수 `{0, 0, 1.75, -1.57, -1.75, -1.57, -1.75}`). 어댑터는 `*_hand_q_measured`를 읽지 않는다.
   - **EE 공간 소스 모델(X-VLA `ee6d`, GR00T N1.7 `xdof`)**:
     1. G1 URDF로 현재 측정된 양 손목(`left/right_wrist_yaw_link`) FK 계산 후 `wrist_T_pinch_tcp`를 곱해 G1 골반 기준 현재 핀치 TCP 포즈 $T_{\text{pelvis}}^{\text{tcp,G1}}$ 산출.
     2. Module C의 정방향 변환의 정확히 역변환($T_{\text{src\_base}}^{\text{tcp,src}} = (T_{\text{pelvis}}^{\text{src\_base}})^{-1} \, T_{\text{pelvis}}^{\text{tcp,G1}} \, (R_{\text{src}\to\text{G1}})^{-1}$)을 적용해 소스 베이스 기준 가상 EE 포즈 생성.
   - **관절 공간 소스 모델(pi0 ALOHA 14D 등)**:
     1. 위에서 구한 $T_{\text{src\_base}}^{\text{tcp,src}}$를 목표 포즈로 하여 소스 로봇 URDF(`aloha.xml` ViperX 6-DoF 체인)에 대해 가벼운 Pinocchio 감쇠 최소제곱(DLS) IK를 수행(직전 스텝의 가상 소스 관절 $q_{\text{src}, t-1}$을 초기값으로 warm-start하여 해 점프 방지).
     2. 모델별 부호·단위 규약(예: openpi `adapt_to_pi` 마스크 `[1, -1, -1, 1, 1, 1, 1]` 및 그리퍼 각도 역변환)으로 패킹.
   - **역방향 그리퍼 상태**: 측정된 Dex3 `index_0` 관절 비율 $c = \text{clip}(q_{\text{meas}}[\text{index\_0}] / q_{\text{pinch}}[\text{index\_0}], 0, 1)$로부터 열린 정도 $1 - c$ (또는 $w_{\max}(1 - c)$)를 계산해 주입.
2. **실시간 동적 카메라 외참(Extrinsics) 계산 (R²SI 및 시점 검증용)**
   - G1은 서 있는 동안에도 골반 미세 흔들림과 허리(`waist_yaw/roll/pitch`) 회전으로 헤드 카메라와 손목 카메라의 월드 좌표가 매 순간 변한다.
   - G1 Pinocchio 모델에 `base_quat_measured` + `body_q_measured`를 넣어 매 추론 시점마다 $T_{\text{pelvis}}^{\text{head\_cam}}$, $T_{\text{pelvis}}^{\text{left\_wrist\_cam}}$, $T_{\text{pelvis}}^{\text{right\_wrist\_cam}}$을 계산해 R²SI 에이전트 하네스 및 디버그 로거에 함께 전달한다.
3. **카메라 뷰 어댑터**
   - 표준 3뷰(`cam_high`/`ego_view`, `left_wrist`, `right_wrist`) 리사이즈·크롭 파이프라인과 함께, VPP2 연결 시 사용하는 **T자 단일 이미지 합성기** 및 Cloak식 **손목 카메라 로봇 손 실루엣 마스킹(선택 플래그)** 훅을 동일 모듈 내에 둔다.

---

### 5.2 Module B — 모델별 디코더, 비동기 지연 보상 및 Hold 상태 머신

#### 1) 소스별 디코더 매핑

| 디코더 플러그인 | 원시 출력 | 변환 규칙 (`CanonicalBimanualChunk`) |
|---|---|---|
| `xvla_ee6d` | `(H, 20)` `[xyz(3), rot6d(6), grip_logit(1)] × 2` (좌→우) | 위치는 그대로 추출한다. rot6d는 **행 우선 배치**(`R[:, :2].flatten()` = `[R00, R01, R10, R11, R20, R21]`)이므로 내부 표현(열 우선)으로 바꾼다. 절대/상대는 체크포인트별 설정 파일로 명시한다. 그리퍼는 `sigmoid(x)` 연속값 또는 `> 0.5` 이진 선택. **데이터셋 확인값(2026-12-03)**: Soft-FOLD(`lerobot/xvla-soft-fold`, 실제 Piper 팔)는 절대 포즈이고, **팔마다 자기 베이스 프레임** 기준이며, 스텝 간격은 1/15 s(2초에 30스텝), 그리퍼 값 1 = 닫힘(폭 < 0.02 m)이다. RoboTwin 2.0 계열 체크포인트는 그리퍼 값 1 = 열림이고 월드 프레임 기준이다. 그래서 극성과 프레임은 체크포인트별 설정으로 둔다. |
| `gr00t_n17_xdof` | dict: `left/right_wrist_eef` `(H, 9)` 상대 `XYZ_ROT6D`, `left/right_gripper_pos` | 청크 시작 시점의 가상 소스 EE 포즈에 상대 포즈 합성, 그리퍼 정규화값을 닫힘 비율 `c`로 변환 |
| `openpi_aloha` | `(H, 14)` 절대 관절 `[L6, Lg, R6, Rg]` | `adapt_to_pi` 부호 복원 및 `_gripper_from_angular` 변환 후, 각 스텝마다 Pinocchio ALOHA FK 수행하여 좌/우 TCP SE(3) 추출 |
| `vpp2_arx16d` | `(H, 16)` `[xyz(3), quat(4), grip(1)] × 2` (25 Hz, H=24) | Quaternion → `rot6d` 변환, 그리퍼 `[0, 1]` 닫힘 비율 매핑 |
| `r2si_primitives` | RPC 명령: `move_tcp`, `move_ee`, `shift_ee`, `rotate_ee`, `grip`, `wait` | 현재 측정된 G1 핀치 TCP 포즈에서 목표 SE(3)까지 사다리꼴 속도 프로파일(최대 선속도 0.15 m/s, 각속도 0.8 rad/s)로 50 Hz `CanonicalBimanualChunk` 생성 |

#### 2) 비동기 청크 실행 및 지연 보상 (VLA / VPP2 실시간성 확보)
- 원격 GPU 추론 지연 $\Delta t_{\text{inf}} = t_{\text{now}} - t_0$ (일반 VLA 0.05~0.20s, VPP2 약 **0.90s**) 동안 로봇은 이전 청크를 계속 수행하거나 대기한다.
- 새 청크 도착 시 이미 지나간 과거 구간을 건너뛰도록 시작 인덱스 $k_{\text{start}} = \lceil \Delta t_{\text{inf}} / \text{step\_dt\_s} \rceil$부터 소비하며, 직전 송신 목표 포즈와 새 청크 사이에 **100~150 ms 선형/구면선형 보간(pos lerp + quat slerp)**을 적용해 불연속 점프를 제거한다. TRACKING 중 교체는 이전 청크의 현재 시각 샘플에서 새 청크의 현재 시각 샘플로 블렌딩한다; HOLD에서 시작할 때만 고정 포즈에서 블렌딩한다. 블렌딩 중(RAMP_TO_TRACK)에 들어온 청크는 마지막 전송 포즈에서 다시 블렌딩하므로, 청크 주기는 `blend_s`(0.15 s)보다 길어야 한다. 더 빠르게 재계획하는 모델은 후속 설계서에서 이 규칙을 다시 정한다.
- VPP2처럼 생성 시간(0.90s)이 청크 전체 길이(0.96s)에 육박하는 모델을 위해, 청크 잔여 길이가 `0.25s` 이하로 줄어들기 전에 백그라운드 스레드에서 다음 추론을 선발행(Overlap Pipelining)하고, 그래도 새 청크가 늦으면 자동으로 아래 `HOLD` 상태로 진입한다.

#### 3) Hold 상태 머신 (R²SI 에이전트 사고 시간 및 예외 대응)
시뮬레이터와 달리 실기체는 에이전트가 추론(R²SI의 경우 호출당 수 초~수십 초)하거나 네트워크가 지연되는 동안 중력과 균형 제어를 계속 받는다. 어댑터는 50 Hz 송신 루프에서 다음 4개 상태를 유지한다.

```mermaid
stateDiagram-v2
    [*] --> IDLE_UNSEEDED
    IDLE_UNSEEDED --> HOLD : g1_debug 피드백 수신 완료 (상체 17D + yaw 시딩)
    HOLD --> RAMP_TO_TRACK : 유효 청크/기본동작 도착 (150ms 블렌딩)
    RAMP_TO_TRACK --> TRACKING : 블렌딩 완료
    TRACKING --> HOLD : 청크 소진 / R²SI 'wait' 또는 사고 대기 / IK 잔차 초과
    TRACKING --> SAFE_STOP : stop 명령 / 피드백 단절(>500ms) / 비상 정지
    HOLD --> SAFE_STOP : stop 명령 / 피드백 단절(>500ms)
    RAMP_TO_TRACK --> SAFE_STOP : stop 명령 / 피드백 단절(>500ms)
```

- **`HOLD` 동작**: 마지막으로 검증된 17D `upper_body_position`과 좌/우 7D 손 목표값을 유지하면서 `upper_body_velocity = 0`, `mode = 0 (IDLE)`, `movement = [0, 0, 0]`, `speed = 0.0`인 planner 메시지를 50 Hz로 계속 발행한다.
- **어댑터가 죽었을 때의 실제 동작 (현재 저장소 기준)**: 본 저장소의 배포 코드는 planner 메시지가 1초 동안 없으면(`PLANNER_TIMEOUT`, [zmq_manager.hpp](../../../gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/input_interface/zmq_manager.hpp#L652-L656)) 상체 제어와 손 명령을 지우고 IDLE로 돌아간다. 따라서 어댑터 프로세스가 죽으면 팔은 planner 기본 자세로 돌아가고, 잡고 있던 물체를 놓을 수 있다. HOLD는 어댑터가 살아서 50 Hz로 계속 발행할 때만 성립한다.
- **`--harness-planner-hold`는 본 저장소에 없다.** 이 옵션은 VoLoAgent 쪽 체크아웃에만 있다(`VoLoAgent/docs/unitree-g1-harness.md`). 본 설계서의 범위에서는 이식하지 않는다. 대신 Phase 1에서 "어댑터 강제 종료 → 1초 뒤 팔 복귀" 동작을 시뮬레이션으로 확인하고, 실기체 과제는 낙하해도 안전한 경량 물체로 제한한다. 이식이 필요하면 별도 작업으로 다룬다.

---

### 5.3 Module C — 좌표계·작업공간 매핑 및 도달 가능성(Reachability) 게이트

1. **작업 중심 재앵커링 (Metric Scale 1.0 강체 변환 우선)**
   - G1의 어깨~손목 최대 도달 거리는 **0.410 m**(손바닥 원점까지 0.451 m)로 소스 로봇(0.61~0.64 m)의 약 **65%**이며, 양 어깨 롤 관절 간격도 약 **0.28 m**(ALOHA 베이스 간격 0.938 m, R1 Pro 0.50 m)로 좁다.
   - 그러나 위치에 축별 축소 배율($\beta < 1$)을 곱하면 **두 손이 하나의 물체를 동시에 잡거나 건네줄 때 물체 크기 대비 양손 간격이 찌그러지는 치명적 문제**가 생긴다.
   - 따라서 기본값은 **등방성 스케일 1.0(`scale = [1.0, 1.0, 1.0]`)**을 유지한 채, 소스 로봇 데이터셋의 조작 작업 중심점(Task Centroid $\mathbf{p}_{\text{center}}^{\text{src}}$)이 G1 골반 기준 최적 작업 중심점($\mathbf{p}_{\text{anchor}}^{\text{G1\_pelvis}} \approx [0.30, 0.0, 0.12]\text{ m}$는 초기 추정값이며, 아래 "카메라 결합 제약" 아래에서 Phase 0에 확정)에 놓이도록 **강체 평행이동 + 기준 회전**만 적용한다:
     $$\mathbf{p}_{\text{tcp}}^{\text{G1\_pelvis}} = \mathbf{p}_{\text{anchor}}^{\text{G1\_pelvis}} + S \cdot R_{\text{base}} \left(\mathbf{p}_{\text{tcp}}^{\text{src}} - \mathbf{p}_{\text{center}}^{\text{src}}\right)$$
     *(여기서 $S = \text{diag}(s_x, s_y, s_z)$의 기본값은 $I_3$이며, 단일 팔 위주 작업에서만 설정 파일로 $s_y \in [0.67, 1.0]$ 조정을 허용한다. ALOHA처럼 마주 보는 양팔은 각 팔 베이스를 먼저 공통 테이블 중앙 좌표계로 합친 뒤 위 식을 적용한다.)*
   - **팔별 베이스 변환**: 소스 포즈가 팔마다 자기 베이스 프레임 기준인 모델(X-VLA Soft-FOLD의 Piper 두 대)에서는 변환을 팔별로 둔다: $T_{\text{pelvis}}^{\text{src\_base},L}$와 $T_{\text{pelvis}}^{\text{src\_base},R}$. 두 변환의 차이는 소스 리그의 팔 베이스 간격이다(AgileX 시뮬레이션 URDF 기준 y = ±0.30 m, 실제 리그 값은 미확인). 베이스가 하나인 소스에서는 두 값이 같다. 아래 카메라 결합 제약의 식도 팔별로 적용한다.
   - **카메라 결합 제약 (앵커는 자유 변수가 아니다)**: 동결 모델은 "이미지 → 소스 베이스 좌표"의 관계를 소스 카메라 위치로 학습했다. 그래서 **절대 EE 또는 절대 관절을 내는 모델**(X-VLA 절대 설정, VPP2, pi0 ALOHA)에서는 G1 쪽 주 카메라의 위치가 정해지면 소스 베이스의 위치도 정해진다:
     $$T_{\text{pelvis}}^{\text{src\_base}} = T_{\text{pelvis}}^{\text{cam}} \cdot \left(T_{\text{src\_base}}^{\text{cam}}\right)^{-1}$$
     여기서 $T_{\text{src\_base}}^{\text{cam}}$은 소스 리그의 카메라 외참이고, $T_{\text{pelvis}}^{\text{cam}}$은 G1 쪽 카메라의 외참(§5.1-2의 FK 값, 기준 자세에서 계산)이다. 앵커 $\mathbf{p}_{\text{anchor}}$와 $R_{\text{base}}$는 이 식에서 나온다. 도달률만 보고 앵커를 옮기면 손이 화면 속 물체에서 벗어난 곳으로 간다. 같은 이유로 이 모델들에서는 $S = I_3$로 고정한다.
     - 따라서 Phase 0의 탐색 변수는 앵커가 아니라 **카메라 배치와 테이블 위치**다. 헤드 카메라는 몸통에 고정이므로, 소스 리그와 시점을 맞추려면 외부 카메라를 쓰거나 테이블 높이·거리를 바꾼다. 각 후보 배치에 대해 위 식으로 앵커를 계산하고 도달률을 잰다.
     - 소스 카메라 외참을 모르는 체크포인트는 Phase 0에서 "외참 미확인"으로 기록한다. 이 경우 데이터셋 영상과 EE 궤적으로 외참을 추정하고, 추정 오차를 함께 보고한다.
     - **상대 EE 모델**(GR00T N1.7 `xdof`, 청크 시작 기준 델타)은 이 제약이 약하다. 방향($R_{\text{base}}$)은 여전히 카메라 시점과 맞아야 하지만, 평행이동은 자유롭다. 이 모델들에서만 앵커를 도달률로 고를 수 있다.
     - `r2si_primitives`는 목표를 G1 골반/월드 좌표로 직접 받으므로(`frame_convention = "g1_pelvis"`. 코드의 프레임 이름이며 `"g1_pelvis_world"`가 아니다) 이 변환 전체를 건너뛴다.
2. **소스 그리퍼 접근축 → G1 손바닥 프레임 회전 상수 ($R_{\text{src}\to\text{G1}}$)**
   - G1 손목/손바닥(`left/right_wrist_yaw_link`, `*_hand_palm_link`)은 영점 자세에서 **$+X$가 손가락 방향(접근축)**이고, 왼손 엄지-검지 핀치 개폐축은 대략 $Y$축이다.
   - 소스 로봇별 기본 회전 보정 상수(Phase 0 뷰어에서 부호 최종 검증):
     - **ALOHA / ARX X5 / Galaxea R1·R1 Lite** (접근축 $+X$, 개폐축 $Y$): $X$축 롤 보정만 적용.
     - **AgileX Piper** (접근축 `link6`의 $+Z$, URDF로 확인): $+Z \to +X$ 고정 회전 행렬 적용. 끝점 포즈의 기준 링크가 `link6` 플랜지라는 것과 접근축 둘레 회전(롤)의 부호는 미확인이다. 사전 측정에서는 롤 0°가 도달률이 가장 높았다(98.5%, 나머지 95~96%). 뷰어로 확정한다.
     - **Galaxea R1 Pro** (접근축 $-Z$, 개폐축 $Y$): $-Z \to +X$ 고정 회전 행렬 적용.
3. **Dex3 핀치 중심 TCP 오프셋 (`wrist_T_pinch_tcp`)**
   - `xr_teleoperate`의 `[0.05, 0, 0]` m 오프셋은 손바닥 내부에 위치하므로 그대로 쓰면 그리퍼 끝점이 G1 손바닥에 파묻힌다.
   - 핀치 TCP는 닫힌 핀치(그립 1.0)의 접촉 중점이다. 로컬 `g1_29dof_with_hand.xml`에서 잰 값은 왼손 약 `[0.1183, -0.0859, 0.0207]` m이고, 오른손은 y 부호만 반대다. 이 값을(반쯤 닫힌 `c = 0.5` 자세의 손끝 중점과 손목 기준 전방 약 `0.13~0.16 m`라는 눈대중 추정값은 쓰지 않는다. **측정값(2026-12-10, `eval_adapter_reachability.py tcp-offset`): 핀치 TCP는 닫힌 핀치(그립 1.0)의 접촉 중점이다. 엄지·검지 끝 마디 충돌 지오메트리의 최근접점 중점을 `*_wrist_yaw_link` 프레임으로 표현했다. 왼손 `[0.1183, -0.0859, 0.0207]` m, 오른손 `[0.1183, +0.0859, 0.0208]` m, 손가락 틈 1.06 cm. 참고로 그립 0.5의 손끝 중점은 왼손 `[0.1406, -0.0851, 0.0163]` m이다(이전 링크 원점 중점 `[0.116, ∓0.042, 0.015]`은 쓰지 않는다). 보고서는 `docs/artifacts/vla-adapter-phase0/tcp_offset.json`**), 고정 변환 $T_{\text{wrist}}^{\text{pinch\_tcp}}$로 등록한다.
   - Pink IK에 전달할 최종 손목 목표는 다음과 같다:
     $$T_{\text{pelvis}}^{\text{wrist\_target}} = T_{\text{pelvis}}^{\text{tcp\_target}} \cdot \left(T_{\text{wrist}}^{\text{pinch\_tcp}}\right)^{-1}$$
4. **매 프레임 도달 가능성 및 자가 충돌 게이트**
   - Pink 미분 QP는 도달 불가능한 목표에 대해서도 예외 없이 가장 가까운 관절 해를 반환하므로, **실제로 전송하는 17D 값**(Module F의 `UpperBodyFilter` 0.05 rad/step 제한을 거친 뒤의 값)으로 Pinocchio FK를 계산해 목표 손목 포즈와의 오차를 구한다. IK 출력으로만 재면 필터가 만든 지연을 놓친다. IK 출력 기준 잔차는 원인 구분용으로 함께 기록한다(IK 잔차는 작고 전송 잔차만 크면 속도 제한이 원인이다):
     - 위치 잔차 $e_p = \|\mathbf{p}_{\text{target}} - \mathbf{p}_{\text{ik}}\|_2$, 자세 잔차 $e_\theta = \angle(R_{\text{target}}, R_{\text{ik}})$.
     - `e_p > 0.04 m` 또는 `e_θ > 20°`이면 작업 영역 이탈 경고를 기록하고, `e_p > 0.10 m`가 10프레임 연속 지속되면 목표를 작업 영역 경계로 클램프하거나 `HOLD`로 전환한다.
   - 양 손바닥 중심 간 거리 $\|\mathbf{p}_{L,\text{palm}} - \mathbf{p}_{R,\text{palm}}\|_2 < 0.08\text{ m}$ 및 손바닥-몸통 최소 거리를 검사하여 양손 충돌 명령을 사전 차단한다.

---

### 5.4 Module D — 외부 Pink `BodyIKSolver` (50 Hz 17D 상체 IK)

로컬 [body_ik_solver.py](../../../decoupled_wbc/control/teleop/solver/body/body_ik_solver.py) 및 [body_ik_solver_settings.py](../../../decoupled_wbc/control/teleop/solver/body/body_ik_solver_settings.py)의 코드는 수정하지 않는다. 어댑터가 `BodyIKSolverSettings` 인스턴스를 만든 뒤 아래 값만 덮어써서 50 Hz 런타임용으로 구동한다. 기존 텔레옵 경로의 기본값은 그대로 남는다.

| 설정 | 현재 기본값 (`body_ik_solver_settings.py`) | 어댑터 값 | 비고 |
|---|---|---|---|
| `dt` | 0.05 | **0.02** | 변경 |
| `num_step_per_frame` | 3 | **3** | 확정 (래퍼 테스트 실측 solve 시간 p50 0.56 ms, p99 0.94 ms로 5 ms 예산 이내) |
| `posture_cost` | 0.01 | **0.1** | 변경. 실기 시뮬레이션 1차 실행에서 기본값(0.01 + 관절별 가중치)으로 5 cm 이동에 `right_wrist_roll`이 1.7 rad 움직였다. |
| `posture_weight` | 관절별 (허리 롤·피치 10.0, 허리 요 2.0, 어깨·팔꿈치·손목 0.1~4.0) | **허리 피치 5.0, 허리 롤 10.0, 허리 요 2.0, 팔 관절 전부 1.0** | 변경. 2차 실행에서 전 관절 균일 가중치는 허리 피치를 하한 -0.25 rad까지 보냈지만 제어기는 허리 피치를 거의 따르지 않았으므로(측정 0.000~0.017 rad) IK가 허리에 기대면 안 된다(피치 10.0은 오프라인 재생 잔차 4.7 mm라서 5.0 사용). |
| `ik_joint_limits.waist_pitch` | [-0.52, 0.9] rad | **[-0.25, 0.45] rad** | 변경 (보수적 시작값, 실기 테스트 후 확장). 주의: `ik_joint_limits`는 현재 코드 어디에서도 읽지 않는 설정이다. 그래서 어댑터 래퍼가 Pinocchio 모델의 관절 한계에 이 값을 직접 넣는다. |


- **주파수 및 스텝 설정**: 프레임당 연산 시간 목표는 데스크톱 CPU 기준 5 ms 미만이다(§7.1 Phase 0 ②와 같은 기준, 실측으로 확인).
- **허리 3관절 포함 이유**: G1 팔 길이 부족(0.41 m)을 보완하기 위해 `waist_yaw`, `waist_roll`, `waist_pitch`를 IK 활성 자유도에 유지한다. 허리로 얻는 추가 도달 거리(피치로 전방 약 +0.15 m, 요로 +0.10~0.14 m)는 URDF 기하로 어림한 값이며 측정값이 아니다. Phase 0에서 위 표의 한계값으로 실제 추가 도달 거리를 재서 기록한다. **측정값(2026-12-10, `eval_adapter_reachability.py waist-reach`, 서 있는 자세 손목 목표를 전방으로 옮겨 양손 위치 1 cm·회전 5° 안에 드는 최대 이동량, 1 cm 격자): 허리 고정 0.10 m, 허리 풀이(피치 [-0.25, 0.45]) 0.25 m, 차이 0.15 m. 최대점에서 허리 요·롤은 0이고 피치가 상한 0.45에 닿는다. 그래서 0.15 m는 순수한 피치 효과이며 피치 한계가 상한이다. 요 효과(+0.10~0.14 m 추정)는 이 목표에서 쓰이지 않아 재지 못했다. 보고서는 `docs/artifacts/vla-adapter-phase0/waist_reach.json`.** 과도한 상체 기울임이 하체 균형을 흔들지 않도록 허리 복원 가중치는 기본값을 유지하고, `waist_pitch` 한계만 위 표처럼 좁힌다.
- **초기 시딩**: 기동 시 반드시 `g1_debug`에서 읽은 현재 로봇 관절각으로 `configuration.q`를 초기화하여 첫 프레임 점프를 원천 차단한다.
- **시딩과 허리 복원**: `seed()`는 자세 복원(posture) 태스크의 목표를 시딩한 자세로 다시 잡는다. 따라서 허리 "복원"은 중립 자세가 아니라 시딩한 자세로의 복원을 뜻한다.
- **17D 추출 순서**: Pinocchio 전체 모델 $q$에서 SONIC `planner`가 요구하는 **IsaacLab 17D 상체 순서**로 추출한다([xr_upperbody_bridge.py](../../../gear_sonic/utils/teleop/xr_upperbody_bridge.py#L38)의 MuJoCo 인덱스 `[12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]`: `waist_yaw, waist_roll, waist_pitch` 3개 뒤 좌/우 교차 어깨·팔꿈치·손목 14개).

---

### 5.5 Module E — 보정된 Dex3-1 핀치 보간기 (로컬 코드 정정 반영)

> **주의 (리서치 보고서 대비 정정 사항)**: `decoupled_wbc`의 구형 프리셋(`[-0.5, 0.7, ...]`)을 오른손에 단순 부호 반전(`-q`)해서 쓰면 오른손 `thumb_0` 회전 방향이 뒤집히고 중지/검지 슬롯 혼선이 발생한다. 반드시 본 포크에서 MuJoCo 접촉 마진 검증을 마친 아래 사양을 사용한다([2026-07-22-xr-dex3-controller-pinch-design.md](2026-07-22-xr-dex3-controller-pinch-design.md), [2026-07-24-xr-dex3-pinch-contact-margin-design.md](2026-07-24-xr-dex3-pinch-contact-margin-design.md)).

1. **대칭 물리/API 관절 순서 (양손 동일)**
   - 인덱스 `0..6`: **`[thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1]`**
   - `Dex3Hands`(`dex3_hands.hpp`)와 `xr_upperbody_bridge.py`는 좌/우 모두 이 대칭 순서를 그대로 받는다.
2. **열림 및 접촉 마진 보정 핀치 상수 (단위: rad)**
   ```python
   DEX3_OPEN = np.zeros(7, dtype=np.float32)
   DEX3_LEFT_PINCH  = np.array([-0.379616,  0.516712,  0.121406, 0.0, 0.0, -1.278903, -0.419393], dtype=np.float32)
   DEX3_RIGHT_PINCH = np.array([-0.379617, -0.516714, -0.121407, 0.0, 0.0,  1.278907,  0.419395], dtype=np.float32)
   ```
   - 중지(`3:5`)는 항상 `0.0`을 유지하여 2지 평행 그리퍼와 동일한 접촉 기하를 형성하며, 완전 닫힘(`c = 1.0`)에서 약 `-0.52 mm`의 MuJoCo 원위 패드 접촉 마진을 확보한다.
   - **상수의 출처와 관리 방식**: 이 값은 본 저장소의 런타임 코드에 없다. 원본은 외부 XR 저장소의 `teleop/utils/dex3_controller_pinch.py`에 있고, `verify_xr_dex3_controller_pinch.py`가 그 파일을 읽어 검증한다. 본 저장소의 `gear_sonic/tests/test_xr_upperbody_bridge.py`에는 접촉 마진 적용 전 값(`index_0 = ∓1.273903`)만 남아 있다.
   - **결정 (작성자 제안)**: 어댑터는 외부 저장소에 의존하지 않도록 위 값을 `dex3_pinch_mapper.py`에 복사한다. `test_vla_adapter_dex3_pinch.py`는 복사한 값이 07-24 설계서의 접촉 마진 값과 같은지, 그리고 `DEPLOY_HAND_HARD_MIN/MAX` 안에 있는지 검사한다. XR 저장소 쪽 값이 바뀌면 이 상수도 함께 바꿔야 한다는 주석을 남긴다.
3. **그리퍼 스칼라 → 7D 손 관절 매핑**
   - 기본 모드(정규화 스칼라 `grip_closed` $c \in [0, 1]$):
     $$\mathbf{q}_{\text{hand}}(c) = \text{clip}(c, 0, 1) \cdot \mathbf{q}_{\text{pinch}}$$
   - 미터 폭 모드(RDT2 등 `aperture_m` $w$ 제공 시): `verify_xr_dex3_controller_pinch.py`의 MuJoCo 기하 트레이스로 미리 생성한 1D 단조 감소 거리 테이블 $d(\alpha)$를 역보간하여 물리적 손끝 간격 $d(\alpha) \approx w$가 되는 $\alpha \in [0, 1]$를 찾고, $w \le 0.005\text{ m}$에서는 파지력 확보를 위해 $\alpha = 1.0$까지 밀어 넣는다.
   - **시드 그립**: 기동 시 시드 그립은 측정 손 상태와 무관하게 0(열림)이다. 배포 코드의 기본 손 상태가 주먹이라서 측정값을 시드로 쓰면 첫 프레임에 완전 핀치가 명령되기 때문이다.
4. **변화율 및 하드 리밋 보호**
   - 브릿지의 `HandCommandLimiter`([bridge_planner_publisher.py](../../../gear_sonic/utils/teleop/bridge_planner_publisher.py#L12)) 및 C++ `Dex3Hands`(`MAX_DELTA_Q = 0.25`)와 동일하게 스텝당 `0.25 rad` 제한 및 배포 하드 리밋(`DEPLOY_HAND_HARD_MIN/MAX`) 클램프를 적용한다.

---

### 5.6 Module F — SONIC ZMQ 브릿지 연결 및 향후 `3PT` 확장 경계 (로컬 코드 정정 반영)

1. **`xr_upperbody_bridge` 재사용 방식**
   - 새로운 ZMQ 송신기를 바닥부터 작성하지 않고 [xr_upperbody_bridge.py](../../../gear_sonic/utils/teleop/xr_upperbody_bridge.py)의 검증된 런타임 구성요소(`UpperBodyFilter`, `BridgePlannerPublisher`, `FeedbackPrime`, `anchor_frame_planner_heading`, `StopReleaseSchedule`)를 라이브러리로 직접 호출하거나, 어댑터가 `UpperBodyFrame` 스트림을 생성해 브릿지 파이프라인에 주입한다.
   - 주요 안전 설정:
     - `max_joint_step = 0.05` rad/frame (50 Hz에서 최대 관절 속도 2.5 rad/s 제한). 브릿지 기본값 0.03은 텔레옵용으로 그대로 두고, 어댑터 실행 때만 `--max-joint-step 0.05`를 넘긴다. 어댑터 안의 필터와 브릿지 프로세스의 필터에 같은 값을 쓴다. 근거는 §7.1.1의 측정이다. 이 값은 기구학 계산으로 정했으므로, SONIC이 2.5 rad/s 목표를 균형을 잃지 않고 따라가는지는 Phase 0 ②와 Phase 1에서 확인한다.
     - 기동 시 `g1_debug` 피드백 시딩 완료 전에는 제어 시작(`start=True`) 거부(`--allow-unseeded-start-control` 실기 사용 금지).
     - **인계(handover)**: 어댑터 실행 때 브릿지는 `--seed-limiter-from reference`로 스텝 제한기를 측정 자세가 아니라 배포가 그때 따르던 기준(`g1_debug`의 `body_q_target` 상체 17)에서 첫 프레임과 1초 넘는 끊김 뒤마다 다시 시작하고, 그 값이 없으면 발행하지 않고 기다리므로 배포는 직전 기준에서 어댑터 명령까지 틱당 0.05 rad 이하로 옮겨 간다(어댑터 IK의 시작점은 측정 자세 그대로다).
     - 초기 기동 시 `anchor_frame_planner_heading`으로 로봇의 현재 측정 yaw를 기준 헤딩으로 고정하여 원치 않는 제자리 회전 방지.
     - 종료 또는 비상 정지 시 `stop_upper_body_preset="straight"` 및 `stop_hand_preset="tucked-thumb"`으로 2초간 부드럽게 복귀 후 2초간 홀드.
     - **명령-측정 감시(워치독)**: 어댑터는 보낸 17D 값과 측정한 17D 값을 매 틱 비교한다. 한 관절이라도 차이가 0.5 rad를 넘는 상태가 0.5초 동안 끊기지 않고 이어지면 `SAFE_STOP`으로 간다(`CMD_MEAS_MAX_RAD = 0.5`, `CMD_MEAS_MAX_S = 0.5`). 로그에 관절 이름, 측정값, 전송값을 한 번 남기고, 틱 로그의 `hold_reason`은 `cmd_meas_mismatch`가 된다. 루프의 종료 코드는 1이다.
     - **정지 프레임 반복과 종료 신호**: 어떤 정지 경로에서도(Ctrl+C, `SAFE_STOP`, 루프 예외) 정지 프레임(`stop: true`)을 10틱 연속으로 보낸 뒤 끝낸다. 브릿지는 반복된 정지 프레임을 무시한다. `SIGTERM`과 `SIGHUP`도 Ctrl+C와 같게 처리한다. `SIGKILL`은 처리할 수 없으므로 브릿지와 배포 쪽 타임아웃이 맡는다.
2. **ZMQ 패킷 인자 규약 주의**
   - [zmq_planner_sender.py](../../../gear_sonic/utils/teleop/zmq/zmq_planner_sender.py#L64-L77)의 `build_planner_message()` 호출 시 파이썬 인자명은 `left_hand_position`, `right_hand_position`이며, 이들이 직렬화될 때 C++ `zmq_manager.hpp`가 읽는 와이어 필드명 `left_hand_joints`, `right_hand_joints`로 패킹된다.
3. **향후 `3PT` 모드(A/B 테스트용) 확장 포인트**
   - 추후 `17D-IK`와 SONIC 하이브리드 인코더(`3PT`)를 비교할 때는 Module A~C를 그대로 두고 Module D(Pink IK)만 건너뛴 뒤:
     1. [g1_deploy_onnx_ref.cpp](../../../gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp#L1141-L1145)에 정의된 기준점 오프셋(`VR_3POINT_OFFSETS`: 왼손목 `{0.18, -0.025, 0.0}` m, 오른손목 `{0.18, +0.025, 0.0}` m, 몸통 대비 머리 `{0.0, 0.0, 0.35}` m)으로 손목 포즈를 변환하여 골반 프레임 기준 `vr_3pt_position`(9D)과 `vr_3pt_orientation`(12D `wxyz` 쿼터니언)을 계산한다.
     2. [bridge_planner_publisher.py](../../../gear_sonic/utils/teleop/bridge_planner_publisher.py)의 `PlannerCommand`에 현재 빠져 있는 `vr_3pt_position`, `vr_3pt_orientation` 필드를 패스스루로 추가한다.
     3. C++ [vr3pt_safety_filter.hpp](../../../gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/input_interface/vr3pt_safety_filter.hpp)의 프레임당 `0.03 m / 5°` 제한(10회 연속 위반 시 E-STOP)에 걸리지 않도록 50 Hz 보간기를 반드시 거친다.

---

## 6. 예상 코드 구조 (Proposed File Layout)

기존 `gear_sonic` 및 `decoupled_wbc` 코드를 건드리지 않고 어댑터 계층을 깔끔하게 격리한다. 본 설계서의 범위(§1.2)에서 만드는 디코더는 `xvla_ee6d.py`와 `r2si_primitives.py`뿐이다. `gr00t_xdof.py`, `openpi_aloha.py`, `vpp2_arx16d.py`와 `reverse_state_mapper.py`의 Source IK 부분은 후속 설계서에서 만든다. 아래 목록은 최종 모습이다.

```text
gear_sonic/
  utils/
    vla_adapter/
      __init__.py
      canonical_types.py         # CanonicalArmTarget, CanonicalBimanualChunk, AdapterState
      workspace_mapper.py        # Task anchor 강체 변환, 접근축 회전 상수, Dex3 TCP 오프셋
      pink_17d_ik.py             # BodyIKSolver 50Hz 래퍼 (dt=0.02, 시딩, FK 잔차 & 충돌 체크, 17D 추출)
      dex3_pinch_mapper.py       # 대칭 API 순서 보정 핀치 보간기 + 폭 역산 LUT
      reverse_state_mapper.py    # G1 FK → 역변환 → Source Pinocchio IK + 동적 카메라 외참(FK) 계산
      chunk_scheduler.py         # 비동기 지연 스킵(t-t0), Slerp 크로스페이드, Hold 상태 머신
      decoders/
        base.py
        xvla_ee6d.py             # X-VLA 20D 디코더
        gr00t_xdof.py            # GR00T N1.7 xdof 상대 EE 디코더
        openpi_aloha.py          # pi0 ALOHA 14D + Pinocchio ALOHA FK 디코더
        vpp2_arx16d.py           # VPP2 16D quat EE 디코더 + T자 카메라 합성 유틸
        r2si_primitives.py       # WorldScape-R²SI 6개 기본 동작(move_tcp 등) 궤적 생성기
  scripts/
    run_bimanual_vla_adapter.py  # 실시간 ZMQ 어댑터 실행 엔트리포인트 (xr_upperbody_bridge 연동)
    eval_adapter_reachability.py # Phase 0 오프라인 데이터셋 도달률 및 잔차 분석 스크립트
  tests/
    test_vla_adapter_kinematics.py   # 정/역방향 FK·IK 왕복 일관성, 17D 인덱스, 잔차 게이트 단위 테스트
    test_vla_adapter_dex3_pinch.py   # 좌/우 대칭 순서, 중지 0 유지, 접촉 마진 타겟 일치 테스트
    test_vla_adapter_hold_fsm.py     # 지연 스킵, 청크 고갈 시 HOLD 전환, 0.05 rad 스텝 제한 테스트
```

---

## 7. 단계별 구현·검증 계획 및 파인튜닝 전환 게이트

실기체 투입 전 **값싸고 결정적인 시뮬레이션·오프라인 측정 2가지(Phase 0)**를 통과해야 하며, 동결 테스트 결과가 기준에 미달할 때 명확한 규칙에 따라 파인튜닝 단계로 전환한다.

### 7.1 단계별 실행 로드맵

| 단계 | 목표 | 핵심 검증 내용 및 합격 기준 (Gate) |
|---|---|---|
| **Phase 0: 오프라인 도달률 & Sim 추종 정밀도 측정** | 로봇 구동 전 물리적 실현 가능성 수치 확보 | ① `eval_adapter_reachability.py`로 X-VLA(AgileX) 샘플 에피소드 포즈를 변환·IK 통과시킨다. 스케일 1.0, §5.3-1의 카메라 결합 제약 아래에서 카메라·테이블 배치 후보별로 잰다. **합격: 전송 값 기준 위치 잔차 < 1 cm 그리고 회전 잔차 < 5°인 프레임 비율 ≥ 90%.** 실패 시 조치는 §7.1.1을 따른다.<br/>② MuJoCo Sim2Sim(`run_sim_loop.py` + `gear_sonic_deploy sim`)에서 15~30 Hz 청크 보간 입력으로 SONIC 실제 손목 추종 오차를 잰다. **합격: 정지 구간 위치 오차 p95 ≤ 2.5 cm, 회전 오차 p95 ≤ 10°, Pink IK 프레임당 연산 시간 p99 < 5 ms.** 위치 오차만 초과하면 청크 시작점을 측정 손목 포즈에 재고정하는 폐루프 보정을 켜고 다시 잰다. 보정 후에도 초과하면 불합격이다. |
| **Phase 1: 어댑터 코어 + 결정론적 기본 동작 검증** | 모델 시각 격차와 무관하게 어댑터·제어·손 파지 자체를 완전 검증 | 정책 추론 없이 ① 녹화된 소스 데모 재생(Open-loop Replay)과 ② **R²SI 6개 기본 동작**으로 검증한다.<br/>**Sim 합격**: (a) 기본 동작으로 물체 집어 올리기 10회 중 8회 이상 성공(5 cm 이상 들어 3초 유지), (b) `TRACKING → HOLD` 전환 뒤 10초 동안 손목 위치 드리프트 ≤ 1 cm, 골반 수평 이동 ≤ 3 cm, 넘어짐 0회, (c) 전송 관절 스텝이 0.05 rad를 넘는 프레임 0개, (d) 어댑터 강제 종료 뒤 1초 타임아웃 복귀 동작에서 넘어짐 0회.<br/>**실기체 합격 (사용자 입회 필수)**: 무부하 동작에서 (b), (c) 충족 후 경량 스펀지 파지 10회 중 8회 이상 성공. |

**골반 측정에 대한 주의**: `g1_debug`의 `base_trans_measured`는 배포 코드의 고정 상수다(`output_interface.hpp:191`). 측정값이 아니므로 (b) 홀드, (d) 강제 종료, "서 있음" 판정에 쓰지 않는다. 넘어짐은 `base_quat_measured`(IMU, `wxyz` 순서)의 기울기로 판정한다. 골반의 수평 이동과 높이는 시뮬레이터의 베이스 참값 로그(`--base-truth`)가 있어야 판정할 수 있다. 이 로그가 없으면 "증거 없음" 불합격이다.

**증거 규칙**: 각 합격 판정에는 측정 로그 파일과 요약 수치가 있어야 한다. 로그가 없거나, 표본 수가 모자라거나, 측정 스크립트가 중간에 실패한 항목은 **불합격**으로 처리한다. "눈으로 보니 괜찮다"는 합격 근거가 아니다. 위 숫자는 시작값이다. 바꿀 때는 측정 전에 바꾸고 이유를 설계서에 적는다.

#### 7.1.1 Phase 0 ① 실패 시 조치 순서

실패하면 먼저 원인을 나눈다. IK 출력 기준 잔차와 전송 값 기준 잔차를 비교한다(§5.3-4).

- **속도 원인**: IK 출력 잔차는 합격인데 전송 값 잔차만 불합격이다. 관절 스텝 제한이 소스 동작 속도를 못 따라가는 경우다. 아래 "속도 원인 조치"를 따른다.
- **도달 원인**: IK 출력 잔차부터 불합격이다. 아래 번호 순서(1~4)를 따른다.

**사전 측정 (2026-12-10, Soft-FOLD)**: `lerobot/xvla-soft-fold` 첫 parquet 파일, 14 에피소드 75,178 프레임, 50 Hz, 스케일 1.0, 허리 피치 한계 `[-0.25, 0.45]`로 쟀다. 이 측정은 카메라 결합 제약 없이 앵커를 자유롭게 골랐고, 자기 충돌 검사가 없으며, 정식 게이트 스크립트가 아닌 임시 스크립트로 쟀다. 그래서 Phase 0 ①의 합격 증거로 쓰지 않는다. 스텝 제한값을 정하는 근거로만 쓴다.

| `max_joint_step` (rad/step) | 관절 속도 (rad/s) | 합격 비율 (1 cm, 5°) | 제한이 걸린 프레임 |
|---|---|---|---|
| 0.03 | 1.5 | 82.5% | 27.1% |
| **0.05 (채택)** | 2.5 | 93.6% | 8.4% |
| 0.08 | 4.0 | 97.0% | 2.4% |
| 제한 없음 | – | 98.3% | 0% |

정적 도달률(프레임마다 IK를 수렴시킨 값)은 98.5%였다. 즉 이 데이터에서는 도달 한계가 아니라 스텝 제한이 미달의 원인이었다. 속도를 가장 많이 요구하는 관절은 손목 roll과 yaw다(상위 1%가 2.5~3.5 rad/s).

**속도 원인 조치** (각 단계 뒤에 다시 잰다):

1. `max_joint_step`을 0.05에서 0.08로 올린다. 올린 값은 Phase 0 ②의 균형·추종 측정과 Phase 1 (c)를 다시 통과해야 한다. 0.08을 넘기지 않는다(위 표에서 얻는 것이 거의 없다).
2. 그래도 미달이면 청크 재생 속도를 낮춘다. 낮춘 배율을 기록하고, 과제 성공률에 주는 영향을 Phase 2에서 따로 본다.

**도달 원인 조치**: 테이블을 옮겨도 소스 데이터의 작업 범위 자체는 줄지 않는다. 그래서 아래 순서로 진행하고, 각 단계 뒤에 다시 잰다.

1. **과제 제한**: 소스 데이터에서 작업 범위가 좁은 과제(손 이동 범위가 G1 도달 영역 안에 드는 과제)만 고른다. 과제별 도달률을 보고하고, 90% 이상인 과제만 평가 대상으로 남긴다.
2. **배치 재탐색**: 카메라 결합 제약을 지키는 범위에서 카메라·테이블 배치를 다시 탐색한다(외부 카메라 사용 포함).
3. **허리 한계 확장**: `waist_pitch` 한계를 기본값 `[-0.52, 0.9]` 쪽으로 단계적으로 넓힌다. 넓힌 값은 Phase 0 ②의 균형 측정을 다시 통과해야 한다.
4. **제외**: 위 세 단계 뒤에도 90% 이상인 과제가 없으면, 그 소스 모델은 Stage 1(동결) 대상에서 뺀다. 이 결과는 Stage 2 전환의 근거로 기록한다. 절대 EE 모델에 축소 배율($S \ne I_3$)을 적용하는 것은 조치에 넣지 않는다(시각-동작 정합이 깨진다).

#### 7.1.2 후속 단계 (참고용, 본 설계서 범위 밖)

| 단계 | 목표 | 핵심 검증 내용 및 합격 기준 (Gate) |
|---|---|---|
| **Phase 2: Stage 1 동결(Frozen) VLA 실증** | 재학습 없는 크로스 임바디먼트 전이 한계 측정 | **순서**: ① EE 출력 모델(**X-VLA `ee6d`** 또는 **GR00T N1.7 `xdof`**) → ② 관절 출력 모델(**pi0 ALOHA**, 역방향 IK 상태 포함).<br/>소스 리그와 최대한 일치시킨 카메라 배치(헤드/외부 뷰 + 양 손목 카메라)에서 단순 탁상 Pick-and-Place 각 20회 평가 및 실패 원인 분류(시점/외형 OOD vs 도달 한계 vs 핀치 미끄러짐). *(선택: ARX X5 기반 VPP2 동결 스모크 테스트)* |
| **Phase 3: Stage 2 G1 파인튜닝 전환 (조건부)** | 동결 모델 한계 확인 시 실용적 작업 성공률 달성 | 아래 **§7.2 전환 기준** 충족 시 즉시 진입. 이미 구축한 `17D-IK` 브릿지와 `run_data_exporter.py`를 그대로 사용해 G1 데이터를 수집하고 파인튜닝 수행. |

---

### 7.2 Stage 1(동결) → Stage 2(G1 파인튜닝) 전환 판정 기준 및 실행 경로

#### 전환 트리거

전제: Phase 1을 통과했다(어댑터·제어·파지 자체는 정상).

1. **주 기준 — 실패 원인 분류**: Phase 2 평가의 모든 실패 시행을 로그와 영상으로 분류한다(시각/외형 OOD, 도달 한계, 추종 오차, 핀치 미끄러짐, 기타). 실패의 과반수가 **시각적 임바디먼트 격차**(G1의 검은 팔/Dex3 손이 시야에 들어올 때 정책이 멈추거나 엉뚱한 방향으로 발산)이면 Stage 2로 간다. 과반수가 도달 한계나 추종 오차이면 Stage 2로 가지 않고 어댑터(§7.1.1, 폐루프 보정)를 먼저 고친다.
2. **보조 기준 — 성공률**: 카메라 위치 조정과 역방향 상태 매핑을 적용한 뒤의 성공률을 본다. 20회 시행은 표본이 작다(20회 중 4회 성공일 때 95% 신뢰구간이 약 6~44%). 그래서 성공률만으로 판정하지 않는다. 20회에서 0~2회 성공이면 주 기준 분류 결과와 함께 바로 판정한다. 3~8회 성공이면 20회를 더 시행해 40회로 판정한다(40회 기준 20% 미만 = 7회 이하).
3. 실패 원인을 분류할 로그나 영상이 없는 시행은 평가에서 빼지 않고 "증거 없음"으로 센다. "증거 없음"이 시행의 20%를 넘으면 평가를 다시 한다.

#### Stage 2 파인튜닝 실행 경로 (자산 재사용 극대화)
동결 어댑터 코드는 버려지지 않고 **데이터 수집기 및 오프라인 리타겟팅 도구**로 그대로 전환된다:

1. **경로 2A — 어댑터 유지 + 소량 G1 파인튜닝 (가장 빠른 전환, ~10분 분량 / 30~50 에피소드)**
   - XR 원격조작(`xr_upperbody_bridge` 경로)으로 수집한 소량 G1 에피소드를 `run_data_exporter.py`로 기록하고, 필요 시 본 어댑터의 `workspace_mapper + pink_17d_ik + dex3_pinch_mapper`를 오프라인 배치로 돌려 기존 대규모 소스 데이터셋을 G1 관절/EE 데이터로 변환(TrajBooster 방식 재구현, 라이선스 문제 없음)해 보조 학습에 사용한다.
   - **대상 모델**: 단일/소수 GPU(H100 1~4장)로 학습 가능한 **GR00T N1.7**, **X-VLA**(신규 G1 soft prompt + LoRA), 또는 **R²SI의 Flash/Memory WAM**(4-GPU 학습 스크립트 활용).
2. **경로 2B — 네이티브 G1 SONIC 워크플로우 전환 (최고 성능 보장, 과제당 50~100 에피소드)**
   - 크로스 임바디먼트 어댑터 계층 없이 공식 검증된 GR00T N1.7 `UNITREE_G1_SONIC` 태그(64D 모션 토큰 + 14D 손 관절, [docs/source/tutorials/vla_workflow.md](../../source/tutorials/vla_workflow.md))로 파인튜닝한다.
   - **VPP2에 대한 방침**: VPP2는 G1 네이티브 이식 시 영상 모델 재학습을 포함해 기준 96 GPU(12노드×8장) 규모의 학습 자원이 필요하므로, 경로 2A/2B 대비 비용 대비 효용이 낮다. 대규모 멀티노드 할당과 G1 대량 데이터셋이 별도로 확보되기 전까지는 Stage 2 파인튜닝 대상에서 후순위로 둔다.

---

## 8. 미결 확인 항목 (구현 착수 시 체크리스트)

1. **X-VLA `SoftFold` 체크포인트 기준 좌표계 확인**: README에 절대/상대 여부와 팔 베이스 vs 로봇 중앙 기준 여부가 빠져 있으므로, Phase 1 디코더 작성 시 X-VLA 평가 스크립트와 샘플 데이터셋 통계를 먼저 열어 확정한다.
2. **상용/배포 라이선스 점검**: X-VLA(Apache-2.0), openpi(Apache-2.0), Isaac-GR00T 코드(Apache-2.0, 가중치 NVIDIA Open Model License), Pink(Apache-2.0)는 확인되었으나, VPP2 원본 저장소·R²SI 가중치·일부 소스 로봇 URDF(`ARX_Model`, Galaxea `robot_descriptions`)는 라이선스 미확인 상태이므로 외부 배포 전 확인한다.
3. **고하중 작업 제한**: 모든 평가 과제는 500 g 이하 경량 물체로 제한한다. 이 제한은 보수적 안전 규칙이다. 손목 모터가 4010 계열이고 토크 한계가 5 Nm인 것은 로컬 코드로 확인했다(`gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp`의 `EFFORT_LIMIT_4010 = 5.0`, `g1_29dof_with_hand.urdf`의 `left_wrist_pitch_joint` `effort="5"`). "약 2 kg 이상 지속 파지 시 과열"은 외부 문헌(FALCON, arXiv:2505.06776)의 보고로 전달받은 내용이며, 원문 대조는 아직 하지 않았다. 실기체에서 무거운 물체를 쓰기 전에 원문과 Unitree 공식 가반 하중을 확인한다.
4. **소스 카메라 외참 확보**: §5.3-1의 카메라 결합 제약에는 소스 리그의 카메라 외참 $T_{\text{src\_base}}^{\text{cam}}$이 필요하다. X-VLA 체크포인트별로 공개 여부를 확인한다. 없으면 데이터셋에서 추정한다.
5. **Phase 0에서 값을 채울 항목 목록**: 앵커/카메라 배치, `wrist_T_pinch_tcp`, 허리로 얻는 추가 도달 거리, 접근축 회전 상수의 부호. 이 값들이 채워지기 전에는 Phase 1 실기체 단계로 가지 않는다. `num_step_per_frame`은 **3으로 확정**했다(§5.4).
6. **손별 롤과 손가락 개폐축 확인**: `R_src_to_g1`의 롤과 Piper 손가락 개폐축을 왼손과 오른손 각각 뷰어에서 확인한 뒤에만 `calibrated: true`로 바꾼다. TCP의 좌우 오프셋이 8.6 cm이므로, 롤이 180° 틀리면 손목마다 약 17 cm 어긋난다.
7. **역방향 그리퍼 상태의 규약**: 역방향 매퍼는 `grip_closed`(0~1)를 쓴다. §5.1은 "열린 정도"라고 적었고, Soft-FOLD 상태는 폭을 미터로 저장한다. 어느 값을 넣을지는 동결 VLA 후속 작업에서 정한다.
8. **X-VLA 그리퍼 출력의 의미**: 그리퍼 출력을 로짓이 아니라 확률로 가정했다. 이 가정은 확인하지 않았다.
9. **손 충돌 검사의 한계**: 양손 거리 검사는 손바닥 링크(손 베이스)로 잰다. TCP가 옆으로 떨어져 있어서 이 검사는 약하다. §5.3-4의 손바닥-몸통 검사는 만들지 않았다.
10. **청크 주기와 도달 게이트**: 청크 주기는 `blend_s`보다 길어야 한다. 도달 게이트의 연속 카운트는 이제 청크를 새로 넣어도 유지된다.
