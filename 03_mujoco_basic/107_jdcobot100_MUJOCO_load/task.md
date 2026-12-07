# 연습문제 — 107 jdcobot100 로봇암 로드 (URDF → MJCF)

## 목표
URDF로 된 로봇암을 MuJoCo용 MJCF로 변환하고, fixed-base 로봇암을 띄워 관절을 움직인다.

## 진행 순서
1. 이 폴더의 `jdcobot100.urdf`, `scene.xml`, `meshes/`를 보고, 아직 없는 `jdcobot100.xml`과 파이썬 코드를 직접 만들어 봅니다.
2. 정 답은 같은 폴더에 있습니다 (`mjcf_load.py`, `urdf_to_mjcf.py`, `robot_move.py`). 막히면 참고하세요.

## 과제
1. `urdf_to_mjcf.py`와 같은 방식으로 URDF를 MuJoCo로 로드해 `mj_saveLastXML`로 MJCF로 저장하세요.
   - 힌트: `mujoco.MjModel.from_xml_path("<urdf>")`는 URDF를 직접 읽을 수 있고, `mujoco.mj_saveLastXML("out.xml", model)`로 저장합니다.
2. 변환된 xml을 `scene.xml`에서 include 하고, 바닥/조명/카메라가 있는 씬에서 로봇암이 떠 있게 만드세요. 로봇암은 base가 고정되어야 하므로 **free joint를 넣지 않는다**는 점에 유의하세요.
3. `mjcf_load.py`처럼 커스텀 뷰어로 렌더링하세요. 이때 상대경로 문제로 실행 위치마다 오류가 나지 않게 `os.path.dirname(__file__)` 기반으로 경로를 만드세요.
4. `robot_move.py`처럼 4개 관절의 position 액추에이터에 목표 각도(pose_A/pose_B)를 번갈아 넣어 팔이 움직이게 하세요.
5. 심화: pose_A → pose_B 사이를 부드럽게 보간하세요. (힌트: `data.ctrl = data.ctrl + (target - data.ctrl) * 0.02` 또는 선형 보간)

## 검증
- 로봇암이 바닥에 가라앉지 않고 base가 고정된 채로 관절이 움직인다.
- 포즈 전환이 떨림 없이 부드럽게 이루어진다.

## 생각해볼 점
- URDF 변환 직후에는 joint damping/armature가 없어 관절이 떨릴 수 있습니다. 어떤 파라미터를 추가해야 할까요? (108의 readme 참고)
