"""
3_cvae_act_goal_conditioned_glfw.py
SO101 6-DoF Goal-Conditioned CVAE-based ACT (Full Pipeline)
- Goal Concatenation: Input = [Current State (6) + Target Goal (6)] -> 12-DoF
- CVAE Latent Modeling (z) + Transformer Encoder-Decoder (Action Queries)
- Real-time Closed-Loop GLFW Simulation with Temporal Ensembling & Red Goal Marker
"""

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
np.random.seed(42)

# --- 하이퍼파라미터 정의 ---
DOF = 6
INPUT_DIM = DOF * 2  # State(6) + Goal(6) = 12
NUM_EPISODES = 1000
STEPS_PER_EP = 300
CONTROL_SUBSTEPS = 1
HISTORY = 10         # 슬라이딩 윈도우 크기
CHUNK_SIZE = 30      # 미래 K=30스텝 일괄 예측
LATENT_DIM = 16      # CVAE 잠재 변수 z 차원
D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 2
BATCH_SIZE = 64
EPOCHS = 80
LR = 1e-3
KL_WEIGHT = 0.01     # 안정적 복원을 위한 낮은 KL 가중치
MODEL_PATH = str(Path(__file__).resolve().with_name("cvae_act_goal_transformer_300steps.pt"))
XML_PATH = str(Path(__file__).resolve().with_name("scene.xml"))
PLOT_PATH = Path(__file__).resolve().with_name("207_goal_conditioned_trajectories.png")
START_POSE = torch.tensor([-0.6, -0.4, 0.5, -0.3, 0.2, 0.01], dtype=torch.float32)
BASE_GOAL_POSE = torch.tensor([0.7, 0.5, -0.4, 0.6, -0.5, 0.035], dtype=torch.float32)
START_SPREAD_RAD = math.radians(25.0)
START_GRIPPER_SPREAD = 0.02
GOAL_SPREAD_RAD = math.radians(10.0)
GOAL_GRIPPER_SPREAD = 0.005
NUM_TRAJECTORIES_TO_PLOT = 10

# GLFW 마우스 인터랙션 콜백 변수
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
    offset[-1] = torch.empty(1).uniform_(-START_GRIPPER_SPREAD, START_GRIPPER_SPREAD).item()
    return START_POSE + offset


def sample_goal_pose():
    offset = torch.empty(DOF).uniform_(-GOAL_SPREAD_RAD, GOAL_SPREAD_RAD)
    offset[-1] = torch.empty(1).uniform_(-GOAL_GRIPPER_SPREAD, GOAL_GRIPPER_SPREAD).item()
    return BASE_GOAL_POSE + offset


# --- 1. 206과 같은 시작 범위에서 여러 목표로 향하는 데모 수집 ---
def generate_random_p2p_episodes(model, data):
    print(f"[*] MuJoCo 환경에서 랜덤 P2P 데모 {NUM_EPISODES}세트 수집 중...")

    all_inputs, all_actions = [], []
    for ep in range(NUM_EPISODES):
        start_pos = START_POSE.clone() if ep == 0 else sample_start_pose()
        target_pos = sample_goal_pose()

        mujoco.mj_resetData(model, data)
        data.qpos[:DOF] = start_pos.numpy()
        data.qvel[:DOF] = 0.0
        mujoco.mj_forward(model, data)

        ep_inputs, ep_actions = [], []
        for step in range(STEPS_PER_EP):
            tau = step / (STEPS_PER_EP - 1)
            smooth_s = 3.0 * (tau ** 2) - 2.0 * (tau ** 3)
            step_noise = (torch.rand(DOF) - 0.5) * 0.005 * (1.0 - smooth_s)
            target_ctrl = (1.0 - smooth_s) * start_pos + smooth_s * target_pos + step_noise

            current_state = data.qpos[:DOF].copy()
            
            # [State(6) + Goal(6)] = 12차원 입력 벡터 결합
            state_goal_vec = np.concatenate([current_state, target_pos.numpy()], axis=0)

            data.ctrl[:DOF] = target_ctrl.numpy()
            for _ in range(CONTROL_SUBSTEPS):
                mujoco.mj_step(model, data)

            ep_inputs.append(state_goal_vec)
            ep_actions.append(target_ctrl.numpy())

        all_inputs.append(ep_inputs)
        all_actions.append(ep_actions)

    return (torch.from_numpy(np.asarray(all_inputs, dtype=np.float32)),
            torch.from_numpy(np.asarray(all_actions, dtype=np.float32)))


def plot_synthetic_trajectories(model, inputs):
    """시작점, 실제 종점, 각 에피소드의 목표와 샘플 궤적을 3D로 표시한다."""
    import matplotlib.pyplot as plt

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "graspframe")
    if site_id < 0:
        raise ValueError("MuJoCo site를 찾을 수 없습니다: graspframe")
    fk_data = mujoco.MjData(model)

    def end_effector_xyz(joints):
        mujoco.mj_resetData(model, fk_data)
        fk_data.qpos[:DOF] = joints
        mujoco.mj_forward(model, fk_data)
        return fk_data.site_xpos[site_id].copy()

    inputs_np = inputs.numpy()
    starts = np.array([end_effector_xyz(ep[0, :DOF]) for ep in inputs_np])
    ends = np.array([end_effector_xyz(ep[-1, :DOF]) for ep in inputs_np])
    goals = np.array([end_effector_xyz(ep[0, DOF:]) for ep in inputs_np])
    indices = np.linspace(0, len(inputs_np) - 1,
                          min(NUM_TRAJECTORIES_TO_PLOT, len(inputs_np)), dtype=int)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(*starts.T, s=28, alpha=0.45, color="tab:blue",
               label=f"start poses ({len(starts)})")
    ax.scatter(*ends.T, s=18, alpha=0.6, color="tab:red",
               label=f"actual endpoints ({len(ends)})")
    ax.scatter(*goals.T, marker="*", s=35, alpha=0.6, color="darkred",
               label=f"target poses ({len(goals)})")
    for index in indices:
        xyz = np.array([end_effector_xyz(row[:DOF]) for row in inputs_np[index]])
        ax.plot(*xyz.T, linewidth=1.5, alpha=0.8)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
           title="207: varied starts and goals (graspframe)")
    ax.set_box_aspect((1, 1, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=160)
    print(f"[*] 3D 합성 궤적 저장: {PLOT_PATH}")
    print("[*] Matplotlib 창을 닫으면 학습을 시작합니다.")
    plt.show(block=True)
    plt.close(fig)

# --- 2. Action Chunk Dataset ---
class GoalActionChunkDataset(Dataset):
    def __init__(self, inputs, actions, history=HISTORY, chunk_size=CHUNK_SIZE):
        if inputs.shape[:2] != actions.shape[:2]:
            raise ValueError("입력과 행동 데이터의 에피소드·스텝 수가 다릅니다.")
        self.samples_per_episode = inputs.shape[1] - history - chunk_size + 2
        if inputs.shape[0] == 0 or self.samples_per_episode <= 0:
            raise ValueError("에피소드 길이가 history/chunk_size보다 짧거나 데이터가 비어 있습니다.")
        self.inputs = inputs
        self.actions = actions
        self.history = history
        self.chunk_size = chunk_size

    def __len__(self):
        return self.inputs.shape[0] * self.samples_per_episode

    def __getitem__(self, idx):
        ep, offset = divmod(idx, self.samples_per_episode)
        t = self.history - 1 + offset
        return (self.inputs[ep, t - self.history + 1 : t + 1],
                self.actions[ep, t : t + self.chunk_size])

# --- 3. CVAE Encoder ---
class GoalCVAEEncoder(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, dof=DOF, history=HISTORY, chunk_size=CHUNK_SIZE, latent_dim=LATENT_DIM):
        super().__init__()
        in_dim = (history * input_dim) + (chunk_size * dof)
        self.encoder_net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

    def forward(self, input_seq, action_chunk):
        x = torch.cat([input_seq.flatten(start_dim=1), action_chunk.flatten(start_dim=1)], dim=1)
        feat = self.encoder_net(x)
        mu = self.fc_mu(feat)
        logvar = torch.clamp(self.fc_logvar(feat), min=-10.0, max=10.0)
        return mu, logvar

# --- 4. Goal-Conditioned CVAE ACT 모델 ---
class GoalCVAE_ACT(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, dof=DOF, history=HISTORY, chunk_size=CHUNK_SIZE, 
                 latent_dim=LATENT_DIM, d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS):
        super().__init__()
        self.dof = dof
        self.chunk_size = chunk_size
        self.latent_dim = latent_dim

        self.cvae_encoder = GoalCVAEEncoder(input_dim, dof, history, chunk_size, latent_dim)

        # 12차원 입력(State + Goal)을 d_model로 투영
        self.input_projector = nn.Linear(input_dim, d_model)
        self.latent_projector = nn.Linear(latent_dim, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, history + 1, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.1, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # Action Decoder
        self.action_queries = nn.Parameter(torch.zeros(1, chunk_size, d_model))
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.1, batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.action_head = nn.Linear(d_model, dof)

        nn.init.normal_(self.action_queries, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, input_seq, action_chunk=None):
        batch_size = input_seq.size(0)

        if self.training and action_chunk is not None:
            mu, logvar = self.cvae_encoder(input_seq, action_chunk)
            z = self.reparameterize(mu, logvar)
        else:
            mu, logvar = None, None
            z = torch.zeros(batch_size, self.latent_dim, device=input_seq.device)

        z_token = self.latent_projector(z).unsqueeze(1)
        state_tokens = self.input_projector(input_seq)
        enc_input = torch.cat([z_token, state_tokens], dim=1) + self.pos_embedding

        memory = self.transformer_encoder(enc_input)

        query = self.action_queries.expand(batch_size, -1, -1)
        dec_out = self.transformer_decoder(tgt=query, memory=memory)
        pred_actions = self.action_head(dec_out)

        return pred_actions, mu, logvar

# --- 5. 손실 함수 ---
def compute_loss(pred_actions, target_actions, mu, logvar, kl_weight=KL_WEIGHT):
    recon_loss = nn.functional.l1_loss(pred_actions, target_actions)
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    total_loss = recon_loss + kl_weight * kl_loss
    return total_loss, recon_loss, kl_loss

# --- 6. GLFW 실시간 시뮬레이션 평가 ---
def run_glfw_eval(mj_model, mj_data, model):
    global cam, scn

    if not glfw.init():
        raise RuntimeError("GLFW 초기화 실패")

    window = glfw.create_window(1200, 900, "SO101 Goal-Conditioned ACT Evaluation", None, None)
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

    EXP_WEIGHT_M = 0.05
    weights = np.exp(-EXP_WEIGHT_M * np.arange(CHUNK_SIZE))

    def reset_eval_robot():
        start_pos = sample_start_pose()
        target_pos = sample_goal_pose()

        mujoco.mj_resetData(mj_model, mj_data)
        mj_data.qpos[:DOF] = start_pos.numpy()
        mujoco.mj_forward(mj_model, mj_data)

        init_input = np.concatenate([mj_data.qpos[:DOF].copy(), target_pos.numpy()], axis=0)
        state_buffer = [init_input.copy() for _ in range(HISTORY)]
        
        start_marker_pos = site_position_for_pose(mj_model, start_pos.numpy())
        target_marker_pos = site_position_for_pose(mj_model, target_pos.numpy())
        return state_buffer, target_pos.numpy(), start_marker_pos, target_marker_pos, {}

    state_buffer, curr_target_goal, start_marker_pos, target_marker_pos, all_time_actions = reset_eval_robot()
    current_time_step = 0

    print("\n[*] Goal-Conditioned ACT 실시간 시연 중 (청색: 시작점, 적색: 목표 지점)...")

    while not glfw.window_should_close(window):
        step_start = time.time()

        # 1) 추론: [History, 12] 입력을 전달 (z=0)
        input_tensor = torch.tensor(state_buffer, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pred_chunk, _, _ = model(input_tensor)
            pred_chunk = pred_chunk.squeeze(0).numpy()

        # 2) Temporal Ensembling 버퍼 누적
        for i in range(CHUNK_SIZE):
            future_t = current_time_step + i
            if future_t not in all_time_actions:
                all_time_actions[future_t] = []
            all_time_actions[future_t].append((pred_chunk[i], weights[i]))

        # 3) 현재 스텝 가중 평균 제어값 계산
        target_t = current_time_step
        actions_at_t = all_time_actions[target_t]
        weighted_sum = np.zeros(DOF)
        total_weight = 0.0
        for act, w in actions_at_t:
            weighted_sum += act * w
            total_weight += w
        final_action = weighted_sum / total_weight
        del all_time_actions[target_t]

        # 4) 물리 시뮬레이션 제어 및 버퍼 갱신
        mj_data.ctrl[:DOF] = final_action
        for _ in range(CONTROL_SUBSTEPS):
            mujoco.mj_step(mj_model, mj_data)

        new_input = np.concatenate([mj_data.qpos[:DOF].copy(), curr_target_goal], axis=0)
        state_buffer.pop(0)
        state_buffer.append(new_input)
        current_time_step += 1

        if current_time_step >= STEPS_PER_EP:
            state_buffer, curr_target_goal, start_marker_pos, target_marker_pos, all_time_actions = reset_eval_robot()
            current_time_step = 0

        # 5) GLFW 렌더링 & 적색 목표 마커 표시
        width, height = glfw.get_framebuffer_size(window)
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(mj_model, mj_data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)

        add_start_goal_markers(scn, start_marker_pos, target_marker_pos)

        mujoco.mjr_render(viewport, scn, con)
        glfw.swap_buffers(window)
        glfw.poll_events()

        time_until_next = (mj_model.opt.timestep * CONTROL_SUBSTEPS
                           - (time.time() - step_start))
        if time_until_next > 0:
            time.sleep(time_until_next)

    glfw.terminate()

# --- 7. 메인 실행 루프 ---
def main():
    global mj_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] 사용 장치: {device}")

    try:
        mj_model = mujoco.MjModel.from_xml_path(XML_PATH)
        mj_data = mujoco.MjData(mj_model)
        print(f"[*] MuJoCo XML 로드 성공: {XML_PATH}")
    except Exception as e:
        print(f"[!] XML 로드 실패: {e}")
        return

    inputs, actions = generate_random_p2p_episodes(mj_model, mj_data)
    plot_synthetic_trajectories(mj_model, inputs)

    split = int(NUM_EPISODES * 0.8)
    train_ds = GoalActionChunkDataset(inputs[:split], actions[:split])
    test_ds = GoalActionChunkDataset(inputs[split:], actions[split:])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"[*] 학습 데이터 샘플 수: {len(train_ds)} / 테스트 데이터 샘플 수: {len(test_ds)}")

    model = GoalCVAE_ACT().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    print("\n[*] Goal-Conditioned ACT 학습 시작...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_recon, total_kl = 0.0, 0.0, 0.0

        for seq, chunk in train_loader:
            seq, chunk = seq.to(device), chunk.to(device)
            pred_chunk, mu, logvar = model(seq, chunk)
            loss, recon_l, kl_l = compute_loss(pred_chunk, chunk, mu, logvar, kl_weight=KL_WEIGHT)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * seq.size(0)
            total_recon += recon_l.item() * seq.size(0)
            total_kl += kl_l.item() * seq.size(0)

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:02d}/{EPOCHS} | Total Loss: {total_loss / len(train_ds):.6f} "
                  f"(Recon L1: {total_recon / len(train_ds):.6f}, KL: {total_kl / len(train_ds):.6f})")

    model.eval()
    test_recon = 0.0
    with torch.no_grad():
        for seq, chunk in test_loader:
            seq, chunk = seq.to(device), chunk.to(device)
            pred_chunk, _, _ = model(seq)
            recon_l = nn.functional.l1_loss(pred_chunk, chunk)
            test_recon += recon_l.item() * seq.size(0)

    print(f"\n[최종 Test L1 Reconstruction Loss (z=0)]: {test_recon / len(test_ds):.7f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[*] 모델 가중치 저장 완료: {MODEL_PATH}")

    model.cpu()
    run_glfw_eval(mj_model, mj_data, model)

if __name__ == "__main__":
    main()
