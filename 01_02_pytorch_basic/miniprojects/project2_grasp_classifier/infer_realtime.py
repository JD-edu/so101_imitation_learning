"""
Project 2: 저장된 ResNet18 분류기를 로드하여 웹캠 또는 이미지에서 실시간 추론
- 중앙 ROI 추출 및 BGR -> RGB 변환
- eval transform 통계 일치 (ImageNet Normalize)
- 라벨명 및 Softmax 신뢰도(Confidence) 오버레이
"""

import sys
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Project 2 - 추론] 사용 장치: {device}")
    
    class_names = ["cans", "cups", "pets"]
    weights_path = "resnet18_head_best.pth"
    
    if not os.path.exists(weights_path):
        print(f"오류: {weights_path} 가중치 파일이 없습니다. train_classifier.py를 먼저 실행하세요.")
        return
        
    # 모델 복원
    infer_model = models.resnet18(weights=None)
    infer_model.fc = nn.Linear(infer_model.fc.in_features, len(class_names))
    infer_model.load_state_dict(torch.load(weights_path, map_location=device))
    infer_model = infer_model.to(device).eval()
    
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    @torch.no_grad()
    def predict(pil_img):
        x = eval_tf(pil_img).unsqueeze(0).to(device)
        logits = infer_model(x)
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(probs.argmax())
        return class_names[idx], float(probs[idx])
        
    # 1. 단일 이미지 파일 추론 테스트
    sample_img_path = "../sample_images/cans/can_sample_0.jpg"
    if os.path.exists(sample_img_path):
        img = Image.open(sample_img_path).convert("RGB")
        lbl, conf = predict(img)
        print(f"[이미지 추론 테스트] 샘플: {sample_img_path} -> 예측: {lbl} (신뢰도: {conf*100:.1f}%)")
        
    # 2. 웹캠 실시간 추론 시도
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("\n[알림] 웹캠을 열 수 없습니다 (카메라가 없거나 권한 제한). 이미지 추론 모드로 종료합니다.")
        return
        
    print("\n[웹캠 추론 시작] 화면 중앙 사각 영역에 물체를 비추세요. 'q'를 누르면 종료합니다.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
            
        h, w, _ = frame.shape
        cx, cy, r = w // 2, h // 2, 160
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(w, cx + r), min(h, cy + r)
        roi = frame[y1:y2, x1:x2]
        
        if roi.size > 0:
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            label, conf = predict(Image.fromarray(rgb))
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Grasp Target: {label} ({conf*100:.1f}%)", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
        cv2.imshow("Robot Grasping Vision Classifier", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
