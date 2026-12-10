"""111_transformer_spam.py에서 학습한 Transformer로 SMS 스팸 분류.

대화형 실행: python 112_transformer_spam_inference.py
한 문장 예측: python 112_transformer_spam_inference.py --predict "Free prize! Claim now"
모델 지정: python 112_transformer_spam_inference.py --model transformer_spam_model.pth

학습 데이터와 전처리가 영어 SMS 기준이므로 영어 문장을 입력하세요.
"""

import argparse
import importlib.util
from pathlib import Path

import torch


BASE_DIR = Path(__file__).resolve().parent


def load_model(model_path, device):
    # 숫자로 시작하는 파일명은 일반 import문으로 가져올 수 없으므로
    # 파일 경로로 불러와 학습 코드의 모델과 전처리를 그대로 재사용한다.
    # 학습 코드의 __main__ 블록은 실행되지 않는다.
    spec = importlib.util.spec_from_file_location(
        "transformer_spam_training", BASE_DIR / "111_transformer_spam.py"
    )
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    word2idx = checkpoint["word2idx"]
    model = training.TransformerSpamClassifier(len(word2idx)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()  # Dropout을 비활성화하여 추론 결과를 일정하게 유지한다.
    return model, word2idx, training.encode


def predict_spam(text, model, word2idx, encode, device):
    # 학습 때와 동일하게 소문자 변환, 단어 인덱싱, 길이 50 패딩을 적용한다.
    inputs = torch.tensor(
        [encode(text, word2idx)], dtype=torch.long, device=device
    )
    with torch.inference_mode():
        probability = torch.sigmoid(model(inputs)).item()
    label = "SPAM" if probability >= 0.5 else "HAM"
    return f"결과: {label} (스팸 확률: {probability:.2%})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=BASE_DIR / "transformer_spam_model.pth",
        help="학습된 모델 경로 (기본: 이 스크립트와 같은 폴더)",
    )
    parser.add_argument("--predict", help="한 번만 분류할 영어 SMS 문장")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(
            f"모델 파일을 찾을 수 없습니다: {args.model}\n"
            "먼저 111_transformer_spam.py를 실행하여 학습하거나 --model로 경로를 지정하세요."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, word2idx, encode = load_model(args.model, device)

    if args.predict is not None:
        print(predict_spam(args.predict, model, word2idx, encode, device))
        return

    print(f"Transformer 스팸 분류기 준비 완료 (장치: {device})")
    print("영어 SMS를 입력하세요. HAM은 정상 메시지, SPAM은 스팸입니다.")
    while True:
        try:
            text = input("메시지 입력 (종료: q): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() == "q":
            break
        if not text:
            continue
        print(predict_spam(text, model, word2idx, encode, device))


if __name__ == "__main__":
    main()
