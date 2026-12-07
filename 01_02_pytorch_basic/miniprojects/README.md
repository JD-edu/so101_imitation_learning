# PyTorch Robot AI Mini Projects (1, 2, 3)

이 디렉터리는 **PyTorch 기본기부터 Imitation Learning(모방학습) 브릿지**까지 학습할 수 있는 1시간 분량 미니 프로젝트 3종의 실행 가능한 소스코드 모음입니다.

---

## 📁 디렉터리 구성

```text
pytorch_robot_mini_projects/
├── project1_joint_policy/
│   └── p1_joint_policy.py             # [P1] 로봇 2관절 각도/속도 -> 토크 액션 회귀 MLP
├── project2_grasp_classifier/
│   ├── train_classifier.py            # [P2] ResNet18 Feature-Ex 기반 물체 3종 분류 학습
│   └── infer_realtime.py              # [P2] 실시간 웹캠 ROI / 이미지 분류 추론
├── project3_visuomotor_policy/
│   └── p3_visuomotor_policy.py        # [P3] ResNet18 시각특징 -> 엔드이펙터 [dx, dy] 회귀 (BC)
└── sample_images/                     # P2, P3 실습용 샘플 데이터 (cans, cups, pets)
    ├── cans/
    ├── cups/
    └── pets/
```

---

## 🚀 프로젝트별 실행 방법

### 1. Project 1: 로봇 조인트 제어 회귀 MLP
```bash
cd project1_joint_policy
python p1_joint_policy.py
```
- **내용**: 2관절 로봇 상태 `[q1, q2, dq1, dq2]` $\rightarrow$ 액션 토크 `[a1, a2]` 매핑
- **출력**: `joint_policy_mlp.pth` 저장 및 1-Step 단일 추론 오차(MAE) 검증

---

### 2. Project 2: ResNet18 물체 파지 분류기
```bash
cd project2_grasp_classifier
python train_classifier.py
python infer_realtime.py
```
- **내용**: ImageNet 사전학습 ResNet18 백본 동결 후 `cans/cups/pets` 분류 헤드 전이학습
- **출력**: `resnet18_head_best.pth` 저장 및 웹캠 ROI / 샘플 이미지 실시간 분류

---

### 3. Project 3: Visuomotor End-Effector 제어 회귀 (모방학습 기초)
```bash
cd project3_visuomotor_policy
python p3_visuomotor_policy.py
```
- **내용**: 물체 이미지를 입력받아 로봇 팔이 접근해야 할 상대 좌표 `[dx, dy]`를 직접 예측
- **출력**: `visuomotor_policy.pth` 저장 및 웹캠 화면에 실시간 제어 벡터 화살표 오버레이
