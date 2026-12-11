"""205 학습 모델을 다양한 시작 자세에서 MuJoCo로 평가한다.

실행: python 205_Action_Various_start_infer.py
205 학습 코드의 모델 정의, 시작 범위, 제어 주기를 그대로 사용한다.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import math

import mujoco
import torch


TRAIN_PATH = Path(__file__).resolve().with_name("205_Action_Various_start.py")


def load_training_module():
    spec = spec_from_file_location("action_various_start_train", TRAIN_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"205 학습 코드를 불러올 수 없습니다: {TRAIN_PATH}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    train = load_training_module()
    model_path = Path(train.MODEL_PATH)
    if not model_path.is_file():
        raise SystemExit(f"학습 모델이 없습니다: {model_path}\n205 학습 코드를 먼저 실행하세요.")

    policy = train.ActionChunkTransformer()
    policy.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    policy.eval()
    print(f"[*] 205 모델 로드: {model_path}")
    print(f"[*] 시작 범위: 관절 ±{math.degrees(train.START_SPREAD_RAD):.0f}도")
    print(f"[*] 명령당 MuJoCo 스텝: {train.CONTROL_SUBSTEPS}")

    mj_model = mujoco.MjModel.from_xml_path(train.XML_PATH)
    mj_data = mujoco.MjData(mj_model)
    train.mj_model = mj_model  # 학습 파일의 GLFW 마우스 콜백에서 사용
    train.run_glfw_eval(mj_model, mj_data, policy)


if __name__ == "__main__":
    main()
