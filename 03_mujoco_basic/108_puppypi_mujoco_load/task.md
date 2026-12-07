# 연습문제 — 108 PuppyPi 4족 로봇 로드 (URDF → MJCF)

## 목표
4족 로봇(12자유도, floating-base)을 MuJoCo에서 안정적으로 세우고 움직이게 한다.
이 실습의 핵심 참고자료는 `readme.md`(떨림/free joint/childclass/충돌/조명 트러블슈팅)입니다.

## 진행 순서
1. `puppy2.urdf`, `scene.xml`, `meshes/`를 보고 먼저 시도합니다. 정 답은 같은 폴더에 있습니다.
2. 막히면 `readme.md`의 증상별 해결 순서(구조 → 충돌 → actuator → joint 물성 → childclass)를 따라가세요.

## 과제
1. `puppy2.urdf`를 MJCF로 변환하고 scene에서 include 하세요.
2. 로봇이 허공에 고정되어 있다면 `freejoint`를 추가하고, 바닥 plane과 발 충돌(`contype/conaffinity`)이 살아 있는지 확인하세요. (readme 3.1, 3.3)
3. 다리가 덜덜 떨리면 아래를 조정하며 원인을 파악하세요. (readme 3.2)
   - position 액추에이터의 `kp`, `kv`, `forcerange`
   - joint의 `damping`, `frictionloss`, `armature`
4. 12개 관절 모두에 같은 물성을 줄 때 `childclass` 또는 `<default class=...>`를 사용해 보세요. 이때 발 geom 충돌까지 꺼지지 않도록 readme 7.3의 주의사항을 지키세요.
5. 서 있는 자세(스탠스)의 목표 각도를 만들어 `robot_move.py`처럼 position 액추에이터에 넣으세요. 로봇이 무너지지 않고 서 있으면 성공입니다.
6. 심화: 4개 다리의 힙 관절을 사인파로 움직여 제자리에서 몸통이 좌우로 흔들리게 해 보세요.

## 검증
- 로봇이 바닥에 착지해 서 있고, 다리에 잔진동이 없다.
- `childclass`를 적용한 뒤에도 발이 바닥을 뚫고 가라앉지 않는다.

## 생각해볼 점
- 로봇암(107)과 달리 4족 로봇에 free joint가 필요한 이유를 readme 6절과 연관 지어 설명하세요.
