"""MuJoCo GLFW 화면에 시작점(청색)과 고정 목표점(적색)을 표시한다."""

import mujoco
import numpy as np


SITE_NAME = "graspframe"
MARKER_RADIUS = 0.012
START_COLOR = np.array([0.1, 0.35, 1.0, 1.0], dtype=np.float32)
GOAL_COLOR = np.array([1.0, 0.1, 0.1, 1.0], dtype=np.float32)
SPHERE_SIZE = np.array([MARKER_RADIUS, 0.0, 0.0], dtype=np.float64)
IDENTITY_ROTATION = np.eye(3, dtype=np.float64).ravel()


def site_position_for_pose(model, pose, site_name=SITE_NAME):
    """관절 자세를 순기구학으로 변환해 엔드이펙터의 세계 좌표를 구한다."""
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id < 0:
        raise ValueError(f"MuJoCo site를 찾을 수 없습니다: {site_name}")
    data = mujoco.MjData(model)
    data.qpos[:len(pose)] = pose
    mujoco.mj_forward(model, data)
    return data.site_xpos[site_id].copy()


def add_start_goal_markers(scene, start_xyz, goal_xyz):
    """mjv_updateScene 직후 호출해 두 마커를 장면에 추가한다."""
    if scene.ngeom + 2 > scene.maxgeom:
        raise RuntimeError("MuJoCo 장면에 시작점·목표점 마커를 넣을 공간이 없습니다.")
    for position, color in ((start_xyz, START_COLOR), (goal_xyz, GOAL_COLOR)):
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            SPHERE_SIZE,
            np.asarray(position, dtype=np.float64),
            IDENTITY_ROTATION,
            color,
        )
        scene.geoms[scene.ngeom].category = mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1
