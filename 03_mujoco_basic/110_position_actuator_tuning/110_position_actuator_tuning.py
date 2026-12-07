"""110_position_actuator_tuning.py — position actuator 튜닝 실습

학습 목표
- position actuator의 kp(비례강성), kv(속도 감쇠), forcerange(토크 제한)가
  실제 움직임(빠르기, 오버슈트, 떨림, 처짐)에 어떤 영향을 주는지 눈으로 익힌다.
- 목표값(ctrl)과 실제값(qpos)의 차이 = 제어 오차를 오버레이로 관찰한다.

실행 방법: 이 폴더에서  python 110_position_actuator_tuning.py
조작: 마우스 왼쪽 드래그 = 시점 회전, 휠 = 줌, ESC = 종료

실습 방법: pendulum_tuning.xml의 <actuator>에서 kp/kv/forcerange를 바꾸고
재실행하면서 아래를 관찰하세요.
  1) kp를 키우면 → 더 빠르게 따라옴. 너무 크면 오버슈트/떨림
  2) kv를 키우면 → 떨림이 잡힘. 너무 크면 반응이 둔함
  3) forcerange를 줄이면 → 무거운 팔을 못 들어 팔이 처짐 (토크 포화)
  4) 중력 때문에 팔이 수평 근처에서 목표보다 살짝 아래로 처져 있으면
     이것도 포화/정상상태 오차. kp를 키워 확인해 보세요.
"""
import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import os

# 마우스 조작용 전역 변수 (간단 버전: 왼쪽 버튼 드래그 회전 + 휠 줌만)
dragging = False
lastx = 0.0
lasty = 0.0

def mouse_button(window, button, act, mods):
    global dragging
    if button == glfw.MOUSE_BUTTON_LEFT:
        dragging = (act == glfw.PRESS)

def mouse_move(window, xpos, ypos):
    global lastx, lasty, dragging
    if dragging:
        dx = xpos - lastx
        dy = ypos - lasty
        mj.mjv_moveCamera(model, mj.mjtMouse.mjMOUSE_ROTATE_V,
                          dx / 480, dy / 480, scene, cam)
    lastx = xpos
    lasty = ypos

def scroll(window, xoff, yoff):
    mj.mjv_moveCamera(model, mj.mjtMouse.mjMOUSE_ZOOM,
                      0.0, -0.05 * yoff, scene, cam)

# --- 모델 로드 ---
xml_path = os.path.join(os.path.dirname(__file__), "pendulum_tuning.xml")
model = mj.MjModel.from_xml_path(xml_path)
data = mj.MjData(model)

# --- GLFW 윈도우 ---
glfw.init()
window = glfw.create_window(800, 480, "Position Actuator Tuning", None, None)
glfw.make_context_current(window)
glfw.swap_interval(1)

glfw.set_mouse_button_callback(window, mouse_button)
glfw.set_cursor_pos_callback(window, mouse_move)
glfw.set_scroll_callback(window, scroll)

scene = mj.MjvScene(model, maxgeom=1000)
cam = mj.MjvCamera()
ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)

cam.lookat[:] = [0.2, 0, 0.5]
cam.distance = 1.5
cam.elevation = -10
cam.azimuth = 90

# mocap(목표 표식)과 액추에이터 ID는 불변이므로 루프 전에 1회 조회
target_id = model.body("target").mocapid[0]
act_id = model.actuator("servo").id

# --- 루프: 사인파 목표 각도를 팔이 쫓아가게 만든다 ---
while not glfw.window_should_close(window):
    time_prev = data.time

    # 목표 각도: 주기 2초, 크기 60도(≈1.05rad)의 사인파
    target_angle = 1.05 * np.sin(2 * np.pi * 0.5 * data.time)
    data.ctrl[act_id] = target_angle

    # 목표 표식(빨간 구)을 힌지 중심에서 목표 각도 위치로 이동
    # 회전축이 y이므로: x = L*cos(θ), z = -L*sin(θ)
    L = 0.4
    data.mocap_pos[target_id] = [L * np.cos(target_angle), 0,
                                 0.5 - L * np.sin(target_angle)]

    # 실제 시간(60fps)에 맞춰 시뮬레이션 진행
    while (data.time - time_prev) < (1.0 / 60.0):
        mj.mj_step(model, data)

    # 오버레이: 목표 vs 실제 (제어 오차를 숫자로 확인)
    actual_deg = np.degrees(data.qpos[0])
    target_deg = np.degrees(target_angle)
    overlay = (f"target: {target_deg:6.1f} deg | actual: {actual_deg:6.1f} deg | "
               f"error: {target_deg - actual_deg:6.1f} deg   "
               f"(xml에서 kp/kv/forcerange를 바꿔 보세요)")
    mj.mjr_overlay(mj.mjtFontScale.mjFONTSCALE_150.value,
                   mj.mjtGridPos.mjGRID_TOPLEFT, viewport := mj.MjrRect(0, 0, 800, 480),
                   overlay, "", ctx)

    mj.mjv_updateScene(model, data, mj.MjvOption(), None, cam,
                       mj.mjtCatBit.mjCAT_ALL, scene)
    mj.mjr_render(viewport, scene, ctx)

    glfw.swap_buffers(window)
    glfw.poll_events()

glfw.destroy_window(window)
glfw.terminate()
