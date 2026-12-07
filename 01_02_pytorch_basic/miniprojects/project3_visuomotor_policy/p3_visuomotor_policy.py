"""
Project 3: [이미테이션 러닝 브릿지] ResNet18 시각 특징 기반 연속 End-Effector 오프셋 회귀
- 입력: 물체 이미지 (224x224x3)
- 백본: ResNet18 Feature Extractor (동결, 512차원)
- 헤드: MLP Action Head (512 -> 128 -> 2, Tanh)
- 출력: 목표 엔드이펙터 상대 제어 변위 [dx, dy] in [-1.0, 1.0]
- 손실 함수: MSELoss (Behavioral Cloning 회귀)
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms, models
from PIL import Image
import cv2

# 물체 클래스별 분류 목적지 분리 투하 슬롯 오프셋 [dx, dy] (정규화 단위: -1.0 ~ +1.0)
# - cans (캔): 좌측 상단 재활용 바구니 [-0.80, 0.60] (화살표: 10시 방향)
# - cups (컵): 정면 상단 세척대 [0.00, 0.85] (화살표: 12시 방향)
# - pets (페트병): 우측 하단 압축 분쇄기 [0.75, -0.70] (화살표: 4시 방향)
TARGET_OFFSET_MAP = {
    "cans": [-0.80,  0.60],
    "cups": [ 0.00,  0.85],
    "pets": [ 0.75, -0.70]
}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class VisionActionDataset(Dataset):
    """이미지와 전문가 엔드이펙터 목표 오프셋 [dx, dy]를 반환하는 모방학습 데이터셋"""
    def __init__(self, root, tf=None):
        self.base = datasets.ImageFolder(root=root, transform=tf)
        self.idx_to_class = {v: k for k, v in self.base.class_to_idx.items()}
        
    def __len__(self):
        return len(self.base)
        
    def __getitem__(self, idx):
        img, cls_idx = self.base[idx]
        cls_name = self.idx_to_class[cls_idx]
        offset = TARGET_OFFSET_MAP.get(cls_name, [0.0, 0.0])
        action_target = torch.tensor(offset, dtype=torch.float32)
        return img, action_target

class VisuomotorPolicy(nn.Module):
    """ResNet18 Visual Encoder + MLP Continuous Action Head"""
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for param in base.parameters():
            param.requires_grad = False  # 시각 인코더 동결
            
        base.fc = nn.Identity()         # [B, 512] 시각 특징 추출
        self.encoder = base
        
        # Action Head: [512] -> [128] -> [2] (dx, dy)
        self.action_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Tanh()                   # 출력을 [-1, 1] 범위로 정규화
        )
        
    def forward(self, x):
        feat = self.encoder(x)          # [B, 512]
        action = self.action_head(feat) # [B, 2]
        return action

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Project 3 - Visuomotor Policy 학습] 사용 장치: {device}")
    
    data_root = "../../images"
    if not os.path.exists(data_root):
        data_root = "./images"
        
    dataset = VisionActionDataset(data_root, tf=transform)
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    model = VisuomotorPolicy().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.action_head.parameters(), lr=0.001)
    
    epochs = 5
    print("\n--- Visuomotor Policy 학습 시작 ---")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, target_actions in train_loader:
            imgs, target_actions = imgs.to(device), target_actions.to(device)
            
            optimizer.zero_grad()
            pred_actions = model(imgs)
            loss = criterion(pred_actions, target_actions)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * imgs.size(0)
            
        print(f"Epoch {epoch:02d}/{epochs:02d} | Action MSE Loss: {running_loss / len(dataset):.6f}")
        
    torch.save(model.state_dict(), "visuomotor_policy.pth")
    print("\n✅ Visuomotor Policy 모델 저장 완료 -> visuomotor_policy.pth")

def infer():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = "visuomotor_policy.pth"
    if not os.path.exists(weights_path):
        print(f"오류: {weights_path} 파일이 없습니다. train()을 먼저 수행하세요.")
        return
        
    infer_model = VisuomotorPolicy().to(device)
    infer_model.load_state_dict(torch.load(weights_path, map_location=device))
    infer_model.eval()
    
    # 단일 이미지 테스트
    sample_img_path = "../sample_images/cups/cup_sample_0.jpg"
    if os.path.exists(sample_img_path):
        img = Image.open(sample_img_path).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            action = infer_model(tensor)[0].cpu().numpy()
        print(f"\n[이미지 테스트] {sample_img_path} -> 예측 액션 [dx, dy]: [{action[0]:.3f}, {action[1]:.3f}]")
        print(f"전문가 정답: {TARGET_OFFSET_MAP['cups']}")
        
    # 웹캠 비전 서보잉 실시간 제어 벡터 화살표 시각화
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("\n[알림] 웹캠을 열 수 없습니다. 이미지 추론 결과 확인으로 대체합니다.")
        return
        
    print("\n[웹캠 비전 서보잉 시작] 화면 중심에 제어 벡터 화살표가 렌더링됩니다. 'q'로 종료.")
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok: break
        
        h, w, _ = frame.shape
        cx, cy, r = w // 2, h // 2, 160
        roi = frame[max(0, cy-r):min(h, cy+r), max(0, cx-r):min(w, cx+r)]
        
        if roi.size > 0:
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            inp = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
            with torch.no_grad():
                act = infer_model(inp)[0].cpu().numpy()
                
            dx, dy = float(act[0]), float(act[1])
            target_px = int(cx + dx * 140)
            target_py = int(cy - dy * 140)  # y축 반전
            
            if dx < -0.4: slot_hint = "-> Slot: CAN (Left-Up)"
            elif dy > 0.6: slot_hint = "-> Slot: CUP (Center-Up)"
            elif dx > 0.4: slot_hint = "-> Slot: PET (Right-Down)"
            else: slot_hint = "-> Slot: UNKNOWN"
            
            cv2.rectangle(frame, (cx-r, cy-r), (cx+r, cy+r), (255, 255, 0), 2)
            cv2.arrowedLine(frame, (cx, cy), (target_px, target_py), (0, 0, 255), 4, tipLength=0.3)
            cv2.putText(frame, f"Action [dx, dy]: [{dx:.2f}, {dy:.2f}]", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
            cv2.putText(frame, f"Target Action: {slot_hint}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
                        
        cv2.imshow("Visuomotor Policy Real-time Visual Servoing", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    train()
    infer()