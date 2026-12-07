"""
Project 1: 로봇 조인트 제어를 모사하는 커스텀 Tensor 회귀 파이프라인 (Behavioral Cloning 기초)
- 입력: 2관절 로봇 상태 [q1, q2, dq1, dq2]
- 출력: 목표 자세 이동을 위한 액션 토크 [a1, a2]
- 손실 함수: MSELoss
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# -------------------------------------------------------------
# 1. 시뮬레이션 전문가 시연 데이터 생성 (PD 제어 기반)
# -------------------------------------------------------------
def make_dataset(n_samples=2000, seed=42):
    torch.manual_seed(seed)
    
    # 2관절 각도 [-pi, pi], 관절 속도 [-2.0, 2.0]
    q = (torch.rand(n_samples, 2) - 0.5) * 2 * torch.pi
    dq = (torch.rand(n_samples, 2) - 0.5) * 4.0
    state = torch.cat([q, dq], dim=1)  # shape: [N, 4]
    
    # 전문가 PD 제어기: target = [0.5, -0.3], Kp = 1.5, Kd = 0.2
    target_q = torch.tensor([0.5, -0.3])
    kp, kd = 1.5, 0.2
    action = kp * (target_q - q) - kd * dq  # shape: [N, 2]
    
    return state.float(), action.float()

# -------------------------------------------------------------
# 2. 커스텀 Dataset 정의
# -------------------------------------------------------------
class JointTrajectoryDataset(Dataset):
    def __init__(self, states, actions):
        self.states = states
        self.actions = actions
        
    def __len__(self):
        return len(self.states)
        
    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]

# -------------------------------------------------------------
# 3. MLP 제어 정책 모델 정의
# -------------------------------------------------------------
class JointPolicyMLP(nn.Module):
    def __init__(self, in_features=4, out_features=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, out_features)
        )
        
    def forward(self, x):
        return self.net(x)

# -------------------------------------------------------------
# 4. 학습 및 평가 파이프라인
# -------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Project 1] 사용 장치: {device}")
    
    # 데이터 생성 및 DataLoader 구성
    states, actions = make_dataset(n_samples=2000)
    print(f"생성된 데이터: states shape={states.shape}, actions shape={actions.shape}")
    
    dataset = JointTrajectoryDataset(states, actions)
    n_train = int(len(dataset) * 0.8)
    n_val = len(dataset) - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)
    
    # 모델, 손실함수, 옵티마이저
    model = JointPolicyMLP(in_features=4, out_features=2).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 20
    best_loss = float('inf')
    
    print("\n--- 학습 시작 ---")
    for epoch in range(1, epochs + 1):
        # 학습 루프
        model.train()
        train_loss = 0.0
        for batch_s, batch_a in train_loader:
            batch_s, batch_a = batch_s.to(device), batch_a.to(device)
            
            optimizer.zero_grad()
            pred_a = model(batch_s)
            loss = criterion(pred_a, batch_a)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_s.size(0)
            
        train_loss /= len(train_set)
        
        # 검증 루프
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_s, batch_a in val_loader:
                batch_s, batch_a = batch_s.to(device), batch_a.to(device)
                pred_a = model(batch_s)
                val_loss += criterion(pred_a, batch_a).item() * batch_s.size(0)
        val_loss /= len(val_set)
        
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")
        
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), "joint_policy_mlp.pth")
            
    print(f"\n최적 모델 저장 완료 (Val MSE: {best_loss:.6f}) -> joint_policy_mlp.pth")
    
    # -------------------------------------------------------------
    # 5. 단일 샘플 1-Step 추론 검증 (실시간 제어 루프 모사)
    # -------------------------------------------------------------
    print("\n--- 1-Step 추론 테스트 ---")
    infer_model = JointPolicyMLP(in_features=4, out_features=2).to(device)
    infer_model.load_state_dict(torch.load("joint_policy_mlp.pth", map_location=device))
    infer_model.eval()
    
    # 테스트 상태: [q1=0.0, q2=0.0, dq1=0.1, dq2=-0.1]
    test_state = torch.tensor([0.0, 0.0, 0.1, -0.1], dtype=torch.float32)
    # 전문가 공식 정답: kp*(target - q) - kd*dq
    target_q = torch.tensor([0.5, -0.3])
    expert_action = 1.5 * (target_q - test_state[:2]) - 0.2 * test_state[2:]
    
    with torch.no_grad():
        input_tensor = test_state.unsqueeze(0).to(device)  # shape: [1, 4]
        pred_action = infer_model(input_tensor).squeeze(0).cpu()
        
    print(f"입력 상태: {test_state.tolist()}")
    print(f"전문가 액션: {expert_action.tolist()}")
    print(f"모델 예측값: {pred_action.tolist()}")
    print(f"절대 오차(MAE): {torch.abs(pred_action - expert_action).mean().item():.6f}")

if __name__ == "__main__":
    main()
