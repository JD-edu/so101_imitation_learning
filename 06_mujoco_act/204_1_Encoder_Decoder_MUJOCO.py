"""MuJoCo SO-101: 관측 -> Transformer 인코더 -> 동작 쿼리 디코더 -> 미래 동작.

실행: python 204_1_Encoder_Decoder_MUJOCO.py
빠른 확인: python 204_1_Encoder_Decoder_MUJOCO.py --episodes 8 --epochs 1
화면 표시: python 204_1_Encoder_Decoder_MUJOCO.py --render

204 인코더 전용 예제와 207 CVAE-ACT 사이의 교육용 예제다. CVAE는 사용하지 않는다.
각 행동은 SO-101 위치 액추에이터의 6개 목표 관절각이다.
"""

import argparse
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


XML_PATH = Path(__file__).with_name("scene.xml")
DOF = 6
HISTORY = 5
CHUNK = 10
STEPS = 60
CONTROL_SUBSTEPS = 10  # 한 위치 명령을 여러 물리 스텝 유지
START = np.array([-0.6, -0.4, 0.5, -0.3, 0.2, 0.01], dtype=np.float32)
GOAL = np.array([0.7, 0.5, -0.4, 0.6, -0.5, 0.035], dtype=np.float32)


def reset_robot(model, data, start):
    mujoco.mj_resetData(model, data)
    data.qpos[:DOF] = start
    data.qvel[:DOF] = 0.0
    mujoco.mj_forward(model, data)


def collect_episodes(model, count, seed):
    """MuJoCo를 스텝하며 (실제 관절 관측, 전문가 위치 명령)을 수집한다."""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    states = np.empty((count, STEPS, DOF), dtype=np.float32)
    actions = np.empty_like(states)
    for episode in range(count):
        start = START + rng.uniform(-0.1, 0.1, DOF).astype(np.float32)
        reset_robot(model, data, start)
        for step in range(STEPS):
            tau = step / (STEPS - 1)
            smooth = 3 * tau**2 - 2 * tau**3
            command = (1 - smooth) * start + smooth * GOAL
            states[episode, step] = data.qpos[:DOF]
            actions[episode, step] = command
            data.ctrl[:DOF] = command
            for _ in range(CONTROL_SUBSTEPS):
                mujoco.mj_step(model, data)
    return states, actions


def make_dataset(states, actions):
    observations, chunks = [], []
    for state_ep, action_ep in zip(states, actions):
        for t in range(HISTORY - 1, STEPS - CHUNK + 1):
            observations.append(state_ep[t - HISTORY + 1:t + 1])
            chunks.append(action_ep[t:t + CHUNK])
    return TensorDataset(torch.from_numpy(np.stack(observations)),
                         torch.from_numpy(np.stack(chunks)))


class EncoderDecoderPolicy(nn.Module):
    def __init__(self, d_model=64, nhead=4):
        super().__init__()
        self.state_projection = nn.Linear(DOF, d_model)
        self.state_position = nn.Parameter(torch.randn(1, HISTORY, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=128, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # 쿼리 하나가 미래의 한 시점에 대응한다. 정답 동작을 입력하지 않는다.
        self.action_queries = nn.Parameter(torch.randn(1, CHUNK, d_model) * 0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward=128, dropout=0.0, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=1)
        self.action_head = nn.Linear(d_model, DOF)

    def forward(self, observations):
        # observations [B, HISTORY, 6] -> memory [B, HISTORY, 64]
        src = self.state_projection(observations) + self.state_position
        memory = self.encoder(src)
        # queries [B, CHUNK, 64]가 memory를 참조해 동작별 벡터를 만든다.
        queries = self.action_queries.expand(observations.size(0), -1, -1)
        decoded = self.decoder(tgt=queries, memory=memory)
        return self.action_head(decoded)  # [B, CHUNK, 6]


def train(model, train_set, test_set, epochs, batch_size, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for observations, target in train_loader:
            observations, target = observations.to(device), target.to(device)
            loss = nn.functional.mse_loss(model(observations), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(observations)
        model.eval()
        test_total = 0.0
        with torch.no_grad():
            for observations, target in test_loader:
                loss = nn.functional.mse_loss(model(observations.to(device)), target.to(device))
                test_total += loss.item() * len(observations)
        print(f"Epoch {epoch:02d}: train MSE={total / len(train_set):.5f}, "
              f"test MSE={test_total / len(test_set):.5f}")


def rollout(model, mj_model, device, render=False):
    """한 묶음의 예측 명령을 순서대로 MuJoCo에 적용하고 다시 예측한다."""
    data = mujoco.MjData(mj_model)
    reset_robot(mj_model, data, START)
    history = deque([data.qpos[:DOF].copy() for _ in range(HISTORY)], maxlen=HISTORY)
    commands = deque()
    model.eval()

    viewer = None
    if render:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(mj_model, data)
    try:
        for _ in range(STEPS):
            if not commands:
                observation = torch.tensor(np.array(history), dtype=torch.float32,
                                           device=device).unsqueeze(0)
                with torch.no_grad():
                    chunk = model(observation)[0].cpu().numpy()
                commands.extend(chunk)
            command = commands.popleft()
            data.ctrl[:DOF] = np.clip(command, mj_model.actuator_ctrlrange[:DOF, 0],
                                     mj_model.actuator_ctrlrange[:DOF, 1])
            for _ in range(CONTROL_SUBSTEPS):
                mujoco.mj_step(mj_model, data)
            history.append(data.qpos[:DOF].copy())
            if viewer is not None:
                viewer.sync()
                time.sleep(0.04)
    finally:
        if viewer is not None:
            viewer.close()
    error = np.linalg.norm(data.qpos[:DOF] - GOAL)
    print(f"MuJoCo 롤아웃: 최종 관절 오차 L2={error:.4f} rad")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--render", action="store_true", help="롤아웃을 MuJoCo 뷰어로 표시")
    args = parser.parse_args()
    if args.episodes < 5 or args.epochs < 1 or args.batch_size < 1:
        parser.error("episodes는 5 이상, epochs와 batch-size는 1 이상이어야 합니다.")

    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mj_model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    states, actions = collect_episodes(mj_model, args.episodes, seed=42)
    split = max(1, int(args.episodes * 0.8))
    train_set = make_dataset(states[:split], actions[:split])
    test_set = make_dataset(states[split:], actions[split:])
    print(f"학습 {len(train_set)}개, 평가 {len(test_set)}개, 장치 {device}")
    policy = EncoderDecoderPolicy().to(device)
    train(policy, train_set, test_set, args.epochs, args.batch_size, device)
    rollout(policy, mj_model, device, render=args.render)


if __name__ == "__main__":
    main()
