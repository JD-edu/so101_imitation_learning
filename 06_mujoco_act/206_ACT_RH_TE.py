"""205와 같은 합성 데이터로 학습하고 RH/TE로 매 스텝 제어하는 206."""

from pathlib import Path
import math
import time
import glfw
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import mujoco
from endpoint_markers import add_start_goal_markers, site_position_for_pose

torch.manual_seed(42)

DOF = 6
NUM_EPISODES = 1000
STEPS_PER_EP = 300
CONTROL_SUBSTEPS = 1
HISTORY = 10         # 슬라이딩 윈도우 크기
CHUNK_SIZE = 30      # Action Chunk 크기 (미래 K=30스텝 일괄 예측)
BATCH_SIZE = 64
EPOCHS = 45
LR = 1e-3
MODEL_PATH = str(Path(__file__).resolve().with_name("action_chunking_rh_te_300steps.pt"))
XML_PATH = str(Path(__file__).resolve().with_name("scene.xml"))
PLOT_PATH = Path(__file__).resolve().with_name("206_multistart_trajectories.png")
START_POSE = torch.tensor([-0.6, -0.4, 0.5, -0.3, 0.2, 0.01], dtype=torch.float32)
GOAL_POSE = torch.tensor([0.7, 0.5, -0.4, 0.6, -0.5, 0.035], dtype=torch.float32)
START_SPREAD_RAD = math.radians(25.0)
GRIPPER_SPREAD = 0.02
END_EFFECTOR_SITE = "graspframe"
NUM_TRAJECTORIES_TO_PLOT = 10

# --- 마우스 인터랙션 콜백 변수 ---
button_left = False
button_middle = False
button_right = False
last_x = 0
last_y = 0

def mouse_button(window, button, action, mods):
    global button_left, button_middle, button_right
    button_left = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
    button_middle = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
    button_right = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS

def mouse_move(window, xpos, ypos):
    global last_x, last_y, button_left, button_middle, button_right, mj_model, scn, cam
    dx = xpos - last_x
    dy = ypos - last_y
    last_x = xpos
    last_y = ypos

    if not (button_left or button_middle or button_right):
        return

    width, height = glfw.get_window_size(window)
    mod_shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS or \
                glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS

    if button_right:
        action = mujoco.mjtMouse.mjMOUSE_MOVE_H if mod_shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
    elif button_left:
        action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if mod_shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
    else:
        action = mujoco.mjtMouse.mjMOUSE_ZOOM

    mujoco.mjv_moveCamera(mj_model, action, dx / height, dy / height, scn, cam)

def scroll(window, xoffset, yoffset):
    global mj_model, scn, cam
    mujoco.mjv_moveCamera(mj_model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * yoffset, scn, cam)

def sample_start_pose():
    offset = torch.empty(DOF).uniform_(-START_SPREAD_RAD, START_SPREAD_RAD)
    offset[-1] = torch.empty(1).uniform_(-GRIPPER_SPREAD, GRIPPER_SPREAD).item()
    return START_POSE + offset


# --- 1. 205와 같은 다양한 시작점·고정 목표 데모 수집 ---
def generate_random_p2p_episodes(model, data):
    print(f"[*] MuJoCo 환경에서 랜덤 시작점/고정 목표점 {NUM_EPISODES}세트 P2P 데모 수집 중...")

    all_states, all_actions = [], []
    for ep in range(NUM_EPISODES):
        start_pos = START_POSE.clone() if ep == 0 else sample_start_pose()

        # 로봇 상태 초기화
        mujoco.mj_resetData(model, data)
        data.qpos[:DOF] = start_pos.numpy()
        data.qvel[:DOF] = 0.0
        mujoco.mj_forward(model, data)

        ep_states, ep_actions = [], []
        for step in range(STEPS_PER_EP):
            tau = step / (STEPS_PER_EP - 1)
            smooth_s = 3.0 * (tau ** 2) - 2.0 * (tau ** 3)
            step_noise = (torch.rand(DOF) - 0.5) * 0.005 * (1.0 - smooth_s)
            target_ctrl = (1.0 - smooth_s) * start_pos + smooth_s * GOAL_POSE + step_noise

            current_state = data.qpos[:DOF].copy()
            data.ctrl[:DOF] = target_ctrl.numpy()
            for _ in range(CONTROL_SUBSTEPS):
                mujoco.mj_step(model, data)

            ep_states.append(current_state)
            ep_actions.append(target_ctrl.numpy())

        all_states.append(ep_states)
        all_actions.append(ep_actions)

    return (torch.from_numpy(np.asarray(all_states, dtype=np.float32)),
            torch.from_numpy(np.asarray(all_actions, dtype=np.float32)))


def plot_synthetic_trajectories(model, states):
    """205와 같은 방식으로 실제 시작·종점과 목표의 엔드이펙터 좌표를 표시한다."""
    import matplotlib.pyplot as plt

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITE)
    if site_id < 0:
        raise ValueError(f"엔드이펙터 site를 찾을 수 없습니다: {END_EFFECTOR_SITE}")
    fk_data = mujoco.MjData(model)

    def end_effector_xyz(joints):
        mujoco.mj_resetData(model, fk_data)
        fk_data.qpos[:DOF] = joints
        mujoco.mj_forward(model, fk_data)
        return fk_data.site_xpos[site_id].copy()

    states_np = states.numpy()
    starts_xyz = np.array([end_effector_xyz(ep[0]) for ep in states_np])
    ends_xyz = np.array([end_effector_xyz(ep[-1]) for ep in states_np])
    goal_xyz = end_effector_xyz(GOAL_POSE.numpy())
    indices = np.linspace(0, len(states_np) - 1,
                          min(NUM_TRAJECTORIES_TO_PLOT, len(states_np)), dtype=int)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(*starts_xyz.T, s=28, alpha=0.45, color="tab:blue",
               label=f"start poses ({len(starts_xyz)})")
    ax.scatter(*ends_xyz.T, s=18, alpha=0.65, color="tab:red",
               label=f"actual endpoints ({len(ends_xyz)})")
    for index in indices:
        xyz = np.array([end_effector_xyz(joints) for joints in states_np[index]])
        ax.plot(*xyz.T, linewidth=1.5, alpha=0.8)
    ax.scatter(*goal_xyz, marker="*", s=230, color="tab:red", label="fixed target")
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
           title="206: varied starts to one target (graspframe)")
    ax.set_box_aspect((1, 1, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=160)
    print(f"[*] 3D 합성 궤적 저장: {PLOT_PATH}")
    print("[*] Matplotlib 창을 닫으면 학습을 시작합니다.")
    plt.show(block=True)
    plt.close(fig)

# --- 2. Action Chunking Dataset ---
class ActionChunkDataset(Dataset):
    def __init__(self, states, actions, history=HISTORY, chunk_size=CHUNK_SIZE):
        if states.shape != actions.shape:
            raise ValueError("상태와 행동 데이터의 크기가 다릅니다.")
        self.samples_per_episode = states.shape[1] - history - chunk_size + 2
        if states.shape[0] == 0 or self.samples_per_episode <= 0:
            raise ValueError("에피소드 길이가 history/chunk_size보다 짧거나 데이터가 비어 있습니다.")
        self.states = states
        self.actions = actions
        self.history = history
        self.chunk_size = chunk_size

    def __len__(self):
        return self.states.shape[0] * self.samples_per_episode

    def __getitem__(self, idx):
        ep, offset = divmod(idx, self.samples_per_episode)
        t = self.history - 1 + offset
        return (self.states[ep, t - self.history + 1 : t + 1],
                self.actions[ep, t : t + self.chunk_size])

# --- 3. Action Chunking Transformer 모델 ---
class ActionChunkTransformer(nn.Module):
    def __init__(self, dof=DOF, history=HISTORY, chunk_size=CHUNK_SIZE, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.chunk_size = chunk_size
        self.dof = dof

        self.state_projector = nn.Linear(dof, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, history, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.action_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, chunk_size * dof)
        )

    def forward(self, state_seq):
        x = self.state_projector(state_seq) + self.pos_embedding
        x = self.transformer_encoder(x)
        
        context_last = x[:, -1]
        pred_flat = self.action_head(context_last)
        return pred_flat.view(-1, self.chunk_size, self.dof)

# --- 4. GLFW 실시간 시뮬레이션 평가 (학습 직후 기본 동작 확인) ---
def run_glfw_eval(mj_model, mj_data, model):
    global cam, scn

    if not glfw.init():
        raise RuntimeError("GLFW 초기화 실패")

    window = glfw.create_window(1200, 900, "SO101 Action Chunking Training Verification", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW 윈도우 생성 실패")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    glfw.set_mouse_button_callback(window, mouse_button)
    glfw.set_cursor_pos_callback(window, mouse_move)
    glfw.set_scroll_callback(window, scroll)

    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    scn = mujoco.MjvScene(mj_model, maxgeom=1000)
    con = mujoco.MjrContext(mj_model, mujoco.mjtFontScale.mjFONTSCALE_150)

    cam.azimuth = 90.0
    cam.elevation = -25.0
    cam.distance = 1.2
    cam.lookat = [0.0, 0.0, 0.2]

    goal_xyz = site_position_for_pose(mj_model, GOAL_POSE.numpy())
    start_xyz = None

    def reset_eval_robot():
        nonlocal start_xyz
        test_start = sample_start_pose()

        mujoco.mj_resetData(mj_model, mj_data)
        mj_data.qpos[:DOF] = test_start.numpy()
        mujoco.mj_forward(mj_model, mj_data)
        start_xyz = site_position_for_pose(mj_model, test_start.numpy())
        return [mj_data.qpos[:DOF].copy() for _ in range(HISTORY)]

    state_buffer = reset_eval_robot()
    all_time_actions = {}
    weights = np.exp(-0.05 * np.arange(CHUNK_SIZE))
    step_cnt = 0

    print("\n[*] 학습 완료 모델 실시간 시연 중 (창을 닫으면 종료)...")

    while not glfw.window_should_close(window):
        step_start = time.time()

        # 별도 추론 파일과 동일하게 매 스텝 재추론하고 같은 실행 시점끼리 평균.
        input_tensor = torch.tensor(np.asarray(state_buffer), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pred_chunk = model(input_tensor).squeeze(0).numpy()
        for i in range(CHUNK_SIZE):
            all_time_actions.setdefault(step_cnt + i, []).append((pred_chunk[i], weights[i]))
        candidates = all_time_actions.pop(step_cnt)
        next_action = sum(action * weight for action, weight in candidates) / sum(weight for _, weight in candidates)
        mj_data.ctrl[:DOF] = next_action
        for _ in range(CONTROL_SUBSTEPS):
            mujoco.mj_step(mj_model, mj_data)

        state_buffer.pop(0)
        state_buffer.append(mj_data.qpos[:DOF].copy())

        step_cnt += 1
        if step_cnt >= STEPS_PER_EP:
            state_buffer = reset_eval_robot()
            all_time_actions.clear()
            step_cnt = 0

        width, height = glfw.get_framebuffer_size(window)
        viewport = mujoco.MjrRect(0, 0, width, height)

        mujoco.mjv_updateScene(mj_model, mj_data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
        add_start_goal_markers(scn, start_xyz, goal_xyz)
        mujoco.mjr_render(viewport, scn, con)

        glfw.swap_buffers(window)
        glfw.poll_events()

        time_until_next = (mj_model.opt.timestep * CONTROL_SUBSTEPS
                           - (time.time() - step_start))
        if time_until_next > 0:
            time.sleep(time_until_next)

    glfw.terminate()

def main():
    global mj_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # scene.xml 파일 로드
    try:
        mj_model = mujoco.MjModel.from_xml_path(XML_PATH)
        mj_data = mujoco.MjData(mj_model)
        print(f"[*] MuJoCo XML 로드 성공: {XML_PATH}")
    except Exception as e:
        print(f"[!] XML 로드 실패: {e}")
        return

    states, actions = generate_random_p2p_episodes(mj_model, mj_data)
    plot_synthetic_trajectories(mj_model, states)

    split = int(NUM_EPISODES * 0.8)
    train_ds = ActionChunkDataset(states[:split], actions[:split])
    test_ds = ActionChunkDataset(states[split:], actions[split:])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"[*] 학습 데이터 샘플 수: {len(train_ds)} / 테스트 데이터 샘플 수: {len(test_ds)}")

    model = ActionChunkTransformer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    print("\n[*] Action Chunking Transformer 학습 시작...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for seq, chunk in train_loader:
            seq, chunk = seq.to(device), chunk.to(device)
            pred = model(seq)
            loss = criterion(pred, chunk)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * seq.size(0)

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:02d}/{EPOCHS} | Train MSE: {total_loss / len(train_ds):.6f}")

    # 정량 평가
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for seq, chunk in test_loader:
            seq, chunk = seq.to(device), chunk.to(device)
            pred = model(seq)
            test_loss += criterion(pred, chunk).item() * seq.size(0)
    print(f"\n[최종 Test Chunk MSE Loss]: {test_loss / len(test_ds):.7f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[*] 모델 가중치 저장 완료: {MODEL_PATH}")

    model.cpu()
    run_glfw_eval(mj_model, mj_data, model)

if __name__ == "__main__":
    main()
