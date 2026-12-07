# 03_MuJoCo_Basic — MuJoCo 시뮬레이터 기초 학습 커리큘럼

물리 엔진 자체보다 **시뮬레이터 사용법**에 집중한 실습 모음입니다.
GLFW 윈도우 생성부터 커스텀 뷰어, 키보드/마우스 인터랙션, 센서 읽기, 실제 로봇 URDF → MJCF 변환까지 단계별로 학습합니다.

## 환경 준비

```bash
# Python 3.9 이상 권장
pip install mujoco glfw numpy matplotlib
```

- `mujoco.glfw`를 사용하므로 시스템 glfw 패키지(`pip install glfw`)만으로 충분합니다. 별도의 mujoco-py는 필요 없습니다.
- 각 예제는 **해당 폴더 안에서** 실행하세요 (모델 xml을 상대 경로로 찾습니다).

```bash
cd 103_mujoco_viewer
python 103_mujoco_viewer.py
```

## 폴더 구성

| 폴더 | 학습 내용 | 핵심 개념 |
|---|---|---|
| `101_mujoco_glfw_window` | GLFW 윈도우만 띄우기 | OpenGL 컨텍스트, 이벤트 루프 |
| `102_mujoco_mjcf_load` | MJCF 모델 로드 + 커스텀 뷰어 | `MjModel/MjData`, `mj_step`, 실시간 동기화 루프 |
| `103_mujoco_viewer` | 내장 뷰어(`launch_passive`) + 바퀴 제어 | `viewer.sync()`, `data.ctrl` |
| `104_glfw_mouse_move` | 마우스로 카메라 조작 | 콜백, `mjv_moveCamera` |
| `105_glfw_asdw_move` | WASD 키보드로 2륜 로봇 주행 | 키 상태 관리, velocity 액추에이터 |
| `106_mujoco_imu_sensor` | IMU(가속도+자이로)로 자세 추정 | `sensordata`, `sensor_adr`, 자이로 적분 |
| `107_jdcobot100_MUJOCO_load` | 로봇암 URDF → MJCF 변환 실습 | `urdf_to_mjcf`, fixed-base |
| `108_puppypi_mujoco_load` | 4족 로봇 URDF → MJCF 변환 실습 | free joint, 충돌 설정, 떨림 튜닝 |
| `109_so101_mujoco_load` | SO-101 로봇팔 URDF → MJCF 변환 실습 | mesh 경로, 관절 제한, position 액추에이터 |
| `110_position_actuator_tuning` | position actuator 튜닝 실습 | kp/kv/forcerange, 제어 오차 관찰 |
| `111_sensor_logging_matplotlib` | 센서 로깅 후 matplotlib 분석 | 물리 스텝 단위 로깅, 오프라인 플롯 |
| `112_complementary_filter` | 상보필터 자세 추정 | 가속도+자이로 융합, ground truth 검증 |

107~109는 먼저 `task.md`(연습문제)를 읽고 직접 해본 뒤, 같은 폴더의 정답 코드(`mjcf_load.py` 등)와 비교하세요.

## 학습 순서 (권장)

1. **101 → 103**: 렌더링 창 띄우기와 모델 로드의 3가지 방식(GLFW 수동 / mjCustom / 내장 뷰어) 익히기
2. **104 → 106**: 커스텀 뷰어에서 입력 처리와 센서 데이터 다루기
3. **107 → 109**: 자신이 가진 로봇의 URDF를 MuJoCo 모델로 변환하는 실전 과정
   - 이때 `108_puppypi_mujoco_load/readme.md`의 트러블슈팅 문서(free joint, 떨림, childclass, 충돌, 조명)가 핵심 참고자료입니다.
4. **110 → 112 (심화)**: 제어 튜닝과 센서 융합
   - 110: kp/kv/forcerange를 바꿔가며 position actuator 동작 관찰
   - 111: 센서 데이터를 기록해 matplotlib으로 분석
   - 112: 상보필터로 가속도계 한계를 보완하고 시뮬레이터 정답(ground truth)과 비교

## 실시간 동기화 패턴 (102, 104~106 공통)

MuJoCo의 `timestep`은 보통 0.001초(1ms)이고, 화면은 초당 60번 그려야 합니다.
따라서 **프레임마다 물리 스텝 1번만 돌리면 실제보다 약 16배 느린 슬로우 모션**이 됩니다.
모든 예제는 아래 패턴으로 실제 시간과 동기화합니다.

```python
while not glfw.window_should_close(window):
    time_prev = data.time
    while (data.time - time_prev) < (1.0/60.0):   # 1/60초 분량만큼만
        mj.mj_step(model, data)                    # 물리 스텝 반복
    # ... 여기서 1회 렌더링 ...
```

제어 입력(`data.ctrl`)은 프레임당 1회 설정해도 유지되므로, 렌더 루프 앞에서 1번만 계산합니다.
반면 자이로 적분처럼 누적되는 계산은 반드시 **물리 스텝 안에서** 수행해야 정확합니다(106 참고).

## 참고

- 공식 문서: https://mujoco.readthedocs.io/
- 105/106에서 사용하는 `2wheel_robot_enhanced.xml`의 액추에이터는 `forcerange="-0.2 0.2"`로 제한되어 있어 과속 시 바퀴가 미끄러지거나 토크가 부족할 수 있습니다. 의도된 학습 포인트이니 연습문제에서 다룹니다.
