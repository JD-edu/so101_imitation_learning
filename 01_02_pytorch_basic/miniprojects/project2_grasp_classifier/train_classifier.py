"""
Project 2: 사전학습 ResNet18 기반 로봇 물체 파지 대상 분류기 (Feature Extraction)
- 데이터: images/ 아래 cans, cups, pets
- 백본 동결: conv1~layer4 requires_grad=False
- 헤드 교체: fc = nn.Linear(512, num_classes)
- 손실 함수: CrossEntropyLoss
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Project 2 - 학습] 사용 장치: {device}")
    
    data_root = "../../images"
    if not os.path.exists(data_root):
        data_root = "./images"
        
    print(f"데이터셋 경로: {data_root}")
    
    # 전처리 정의 (ImageNet 통계)
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # ImageFolder 로드
    full_dataset = datasets.ImageFolder(root=data_root, transform=train_tf)
    class_names = list(full_dataset.class_to_idx.keys())
    print(f"클래스 인덱스 매핑: {full_dataset.class_to_idx}")
    print(f"클래스 목록: {class_names}, 총 샘플 수: {len(full_dataset)}")
    
    # 분할 (80/20)
    n_val = max(1, int(len(full_dataset) * 0.2))
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(
        full_dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False)
    
    # ResNet18 로드 및 백본 동결
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
        
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"학습 가능 파라미터 수 (fc 레이어만): {trainable_params}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=0.001)
    
    epochs = 5
    best_acc = 0.0
    
    print("\n--- Feature Extraction 학습 시작 ---")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * imgs.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += imgs.size(0)
            
        train_loss /= train_total
        train_acc = train_correct / train_total
        
        # 검증
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_total += imgs.size(0)
                
        val_acc = val_correct / max(1, val_total)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")
        
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "resnet18_head_best.pth")
            
    print(f"\n최적 분류기 가중치 저장 완료 (Val Acc: {best_acc:.3f}) -> resnet18_head_best.pth")

if __name__ == "__main__":
    main()
