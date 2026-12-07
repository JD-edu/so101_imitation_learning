# 연습문제 — 102 MJCF 로드 + 커스텀 뷰어

## 목표
MJCF 모델을 로드해 커스텀 GLFW 뷰어로 실시간 렌더링하는 기본 구조를 익힌다.

## 과제
1. `2wheel_robot.xml`에서 `<geom type="box" size="0.8 0.4 0.1" .../>`의 크기를 바꾸고 재실행하여 화면이 바뀌는지 확인하세요.
2. `cam.azimuth`와 `cam.elevation` 값을 바꿔가며 카메라 각도의 의미를 정리하세요.
3. 바퀴가 굴러가도록 루프 안에 제어를 추가하세요:
   ```python
   data.ctrl[0] = 5   # left-velocity-servo
   data.ctrl[1] = 5   # right-velocity-servo
   ```
4. 실시간 동기화 루프(`while (data.time - time_prev) < 1.0/60.0`)를 주석 처리하고 프레임당 `mj_step` 1회만 실행하면 어떻게 되는지 확인하고, 그 이유를 설명할 수 있어야 합니다.

## 검증
- 로봇이 바닥 위에서 넘어지지 않고 바퀴가 실제 시간과 비슷한 속도로 굴러간다.
- 4번에서 슬로우 모션이 되는 이유를 "timestep=1ms vs 프레임 1/60초"로 설명할 수 있다.

## 생각해볼 점
- `forcerange="-1.0 1.0"`을 `-0.1 0.1`로 줄이면 바퀴가 어떻게 되는가?
