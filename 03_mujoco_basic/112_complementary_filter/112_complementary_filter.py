"""112_complementary_filter.py — 상보필터로 자세 추정 품질 올리기

학습 목표
- 가속도계만으로 구한 Roll/Pitch(106 예제 방식)의 한계를 확인한다:
  로봇이 가속하면 중력 방향이 아닌 "운동 가속"까지 측정되어 자세가 흔들린다.
- 자이로 적분은 단기간 정확하지만(가속에 흔들리지 않음) 장기간엔 드리프트(누적 오차)가
  생긴다. 두 센서의 장점을 섞는 기법이 상보필터(complementary filter)다.

  filtered = alpha * (이전추정 + 자이로적분) + (1 - alpha) * 가속도기반추정
  (alpha ≈ 0.98 : 빠른 변화는 자이로, 느린 평균은 가속도계가 담당)

- 검증 포인트: MuJoCo는 "진짜 자세"를 알려준다(data.xquat). 필터 값이
  진짜 자세에 더 가까워지는지 그래프로 확인한다.

실행 방법: 이 폴더에서  python 112_complementary_filter.py
- GLFW 창에서 로봇이 급가속/급감속을 반복하며 주행하고, 창을 닫으면
  matplotlib에 [가속도 기반 / 상보필터 / 진짜] Pitch 비교 그래프가 뜬다.
"""
import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 모델 로드 (105에서 쓴 2륜 로봇 재사용) ---
xml_path = os.path.join(os.path.dirname(__file__), "2wheel_robot_enhanced.xml")
model = mj.MjModel.from_xml_path(xml_path)
data = mj.MjData(model)

# 센서/바디/액추에이터 ID와 주소는 불변 → 루프 전 1회 조회
acc_adr = model.sensor_adr[model.sensor("imu_acc").id]
gyro_adr = model.sensor_adr[model.sensor("imu_gyro").id]
chassis_id = model.body("chassis").id
left_id = model.actuator("left-velocity-servo").id
right_id = model.actuator("right-velocity-servo").id

dt = model.opt.timestep

def quat_to_pitch(q):
    """쿼터니언(w,x,y,z)에서 진짜 pitch(rad)를 계산 (chassis의 앞뒤 기울기)"""
    w, x, y, z = q
    return np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))

# --- GLFW 윈도우 ---
glfw.init()
window = glfw.create_window(800, 600, "Complementary Filter (close = plot)", None, None)
glfw.make_context_current(window)
glfw.swap_interval(1)

scene = mj.MjvScene(model, maxgeom=1000)
cam = mj.MjvCamera()
ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)
cam.lookat[:] = [0, 0, 0]
cam.distance = 2.0
cam.elevation = -25
cam.azimuth = 90

# --- 상태 변수 ---
alpha = 0.98                       # 필터 계수 (0.9~0.99 사이에서 바꿔 보세요)
pitch_f = 0.0                      # 상보필터의 현재 추정치
log = {"time": [], "acc_pitch": [], "filter_pitch": [], "true_pitch": []}

def accel_pitch(acc):
    """가속도계만으로 pitch를 추정 (가속 중에는 틀어진다!)"""
    return np.arctan2(-acc[0], np.sqrt(acc[1] ** 2 + acc[2] ** 2))

def script_ctrl(t):
    """급가속/급감속을 반복하는 스크립트 (pitch가 흔들려야 관찰이 된다)"""
    cycle = t % 4.0
    if cycle < 1.5:   return 40.0     # 급가속
    elif cycle < 3.0: return 0.0      # 급감속
    else:             return 20.0     # 중간 속도

# --- 루프 ---
while not glfw.window_should_close(window):
    time_prev = data.time

    v = script_ctrl(data.time)
    data.ctrl[left_id] = v
    data.ctrl[right_id] = v

    while (data.time - time_prev) < (1.0 / 60.0):
        mj.mj_step(model, data)

        # 1) 가속도계 기반 pitch (즉답이지만 가속 중 오차가 큼)
        acc = data.sensordata[acc_adr:acc_adr + 3]
        gyro = data.sensordata[gyro_adr:gyro_adr + 3]
        pitch_acc = accel_pitch(acc)

        # 2) 자이로 적분: 직전 추정치에서 한 스텝 만큼 회전을 더한다
        pitch_gyro = pitch_f + gyro[1] * dt   # pitch 회전축 = y

        # 3) 상보필터: 자이로(98%)를 따르되 가속도계(2%)로 서서히 보정
        pitch_f = alpha * pitch_gyro + (1 - alpha) * pitch_acc

        # 4) 진짜 pitch (시뮬레이터가 알려주는 정답) — 검증용
        true_pitch = quat_to_pitch(data.xquat[chassis_id])

        log["time"].append(data.time)
        log["acc_pitch"].append(pitch_acc)
        log["filter_pitch"].append(pitch_f)
        log["true_pitch"].append(true_pitch)

    # 오버레이로도 비교 (deg 단위)
    overlay = (f"pitch  accel: {np.degrees(pitch_acc):6.1f} | "
               f"filter: {np.degrees(pitch_f):6.1f} | "
               f"true: {np.degrees(true_pitch):6.1f} deg")
    mj.mjr_overlay(mj.mjtFontScale.mjFONTSCALE_150.value,
                   mj.mjtGridPos.mjGRID_TOPLEFT,
                   mj.MjrRect(0, 0, 800, 600), overlay, "", ctx)

    mj.mjv_updateScene(model, data, mj.MjvOption(), None, cam,
                       mj.mjtCatBit.mjCAT_ALL, scene)
    mj.mjr_render(mj.MjrRect(0, 0, 800, 600), scene, ctx)
    glfw.swap_buffers(window)
    glfw.poll_events()

glfw.destroy_window(window)
glfw.terminate()

# --- 종료 후 비교 플롯 ---
t = np.array(log["time"])
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, np.degrees(log["acc_pitch"]), alpha=0.5, label="accelerometer only")
ax.plot(t, np.degrees(log["filter_pitch"]), label="complementary filter")
ax.plot(t, np.degrees(log["true_pitch"]), "k--", label="ground truth (sim)")
ax.set_xlabel("time [s]")
ax.set_ylabel("pitch [deg]")
ax.set_title("Accelerometer vs Complementary Filter vs Ground Truth")
ax.legend()
fig.tight_layout()
plt.show()
