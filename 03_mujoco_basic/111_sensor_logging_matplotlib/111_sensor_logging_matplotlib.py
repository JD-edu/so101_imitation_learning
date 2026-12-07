"""111_sensor_logging_matplotlib.py — 센서 데이터 로깅 후 matplotlib 플롯

학습 목표
- 시뮬레이션 중 센서 데이터를 리스트에 기록(로깅)하고,
  종료 후 matplotlib으로 그려 분석하는 기본 흐름을 익힌다.
- 로봇 시뮬레이션에서 쓰는 대표 관행: "먼저 기록하고, 나중에 그린다"
  (실시간 플롯은 느리고 코드가 복잡해지므로, 학습 단계에서는 이 방식이 기본)

실행 방법: 이 폴더에서  python 111_sensor_logging_matplotlib.py
- GLFW 창에서 로봇이 [직진 → 좌회전 → 직진 → 정지] 스크립트대로 주행하고,
  창을 닫으면(또는 ESC) matplotlib 창에 가속도/자이로/위치 그래프가 뜬다.

그래프를 읽는 법
- acc 그래프: 구간이 바뀌는 순간(가속/감속)에 스파이크가 생긴다.
- gyro 그래프: 좌회전 구간에서 z축 값이 살아난다(회전 각속도).
- pos 그래프: 좌회전 구간에서 x,y 궤적이 꺾인다.
"""
import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import matplotlib.pyplot as plt   # plt.show()는 창을 닫을 때까지 블록한다
import os

# --- 모델 로드 (105에서 쓴 2륜 로봇 재사용: IMU 센서 내장) ---
xml_path = os.path.join(os.path.dirname(__file__), "2wheel_robot_enhanced.xml")
model = mj.MjModel.from_xml_path(xml_path)
data = mj.MjData(model)

# 센서의 sensordata 내 시작 주소/크기는 불변이므로 루프 전에 1회 조회
acc_id = model.sensor("imu_acc").id
gyro_id = model.sensor("imu_gyro").id
pos_id = model.sensor("ballcast").id  # framepos: 바퀴 caster의 절대 위치
acc_adr = model.sensor_adr[acc_id]
gyro_adr = model.sensor_adr[gyro_id]
pos_adr = model.sensor_adr[pos_id]

# 액추에이터 ID도 1회만 조회
left_id = model.actuator("left-velocity-servo").id
right_id = model.actuator("right-velocity-servo").id

# --- 로그 저장 버퍼 ---
log = {"time": [], "acc": [], "gyro": [], "pos": []}

# --- GLFW 윈도우 ---
glfw.init()
window = glfw.create_window(800, 600, "Sensor Logging (close = plot)", None, None)
glfw.make_context_current(window)
glfw.swap_interval(1)

scene = mj.MjvScene(model, maxgeom=1000)
cam = mj.MjvCamera()
ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)
cam.lookat[:] = [0, 0, 0]
cam.distance = 2.0
cam.elevation = -25
cam.azimuth = 90

def script_ctrl(t):
    """시간 기반 간단 주행 스크립트: 직진 → 좌회전 → 직진 → 정지"""
    if t < 3:      return 5.0, 5.0    # 직진
    elif t < 5:    return 5.0, -5.0  # 좌회전
    elif t < 8:    return 5.0, 5.0   # 직진
    else:          return 0.0, 0.0   # 정지

# --- 루프: 물리 스텝마다 센서를 기록한다 ---
while not glfw.window_should_close(window):
    time_prev = data.time

    left_vel, right_vel = script_ctrl(data.time)
    data.ctrl[left_id] = left_vel
    data.ctrl[right_id] = right_vel

    while (data.time - time_prev) < (1.0 / 60.0):
        mj.mj_step(model, data)

        # ★ 물리 스텝마다 로깅 (프레임마다 하면 데이터가 1/16로 끊긴다)
        log["time"].append(data.time)
        log["acc"].append(data.sensordata[acc_adr:acc_adr + 3].copy())
        log["gyro"].append(data.sensordata[gyro_adr:gyro_adr + 3].copy())
        log["pos"].append(data.sensordata[pos_adr:pos_adr + 3].copy())

    mj.mjv_updateScene(model, data, mj.MjvOption(), None, cam,
                       mj.mjtCatBit.mjCAT_ALL, scene)
    mj.mjr_render(mj.MjrRect(0, 0, 800, 600), scene, ctx)
    glfw.swap_buffers(window)
    glfw.poll_events()

glfw.destroy_window(window)
glfw.terminate()

# --- 종료 후 플롯 (numpy 배열로 바꾸면 슬라이싱이 편하다) ---
t = np.array(log["time"])
acc = np.array(log["acc"])     # (N, 3)
gyro = np.array(log["gyro"])   # (N, 3)
pos = np.array(log["pos"])     # (N, 3)

fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

axes[0].plot(t, acc[:, 0], label="acc x", color="r")
axes[0].plot(t, acc[:, 1], label="acc y", color="g")
axes[0].plot(t, acc[:, 2], label="acc z", color="b")
axes[0].set_ylabel("accelerometer [m/s^2]")
axes[0].legend()

axes[1].plot(t, gyro[:, 0], label="gyro x", color="r")
axes[1].plot(t, gyro[:, 1], label="gyro y", color="g")
axes[1].plot(t, gyro[:, 2], label="gyro z", color="b")
axes[1].set_ylabel("gyro [rad/s]")
axes[1].legend()

axes[2].plot(t, pos[:, 0], label="x", color="r")
axes[2].plot(t, pos[:, 1], label="y", color="g")
axes[2].set_ylabel("position [m]")
axes[2].set_xlabel("time [s]")
axes[2].legend()

fig.suptitle("IMU sensor log (driving robot)")
fig.tight_layout()
plt.show()   # 그래프 창을 닫으면 프로그램 종료
