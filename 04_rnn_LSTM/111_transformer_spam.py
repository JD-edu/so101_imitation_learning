"""SMS 스팸 분류: LSTM 예제와 같은 데이터에 Transformer 인코더 적용.

학습: python 111_transformer_spam.py
예측: python 111_transformer_spam.py --predict "Free prize! Claim now"
로컬 CSV: python 111_transformer_spam.py --csv spam.csv
"""

import argparse
import re
from collections import Counter

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset


DATA_URL = "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
PAD, UNK = 0, 1
MAX_LEN = 50


def tokenize(text):
    return re.sub(r"[^a-z0-9]", " ", text.lower()).split()


def encode(text, word2idx, max_len=MAX_LEN):
    ids = [word2idx.get(word, UNK) for word in tokenize(text)[:max_len]]
    if not ids:
        ids = [UNK]  # 모든 위치가 패딩이면 attention 계산이 불안정하다.
    return ids + [PAD] * (max_len - len(ids))


class SpamDataset(Dataset):
    def __init__(self, texts, labels, word2idx):
        self.inputs = torch.tensor([encode(text, word2idx) for text in texts], dtype=torch.long)
        self.labels = torch.tensor(list(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.inputs[index], self.labels[index]


class TransformerSpamClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.word_embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.position_embedding = nn.Embedding(MAX_LEN, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=0.1, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, token_ids):
        # token_ids: (배치, 50). True 위치는 패딩이므로 attention에서 무시한다.
        padding_mask = token_ids.eq(PAD)
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        x = self.word_embedding(token_ids) + self.position_embedding(positions)
        x = self.encoder(x, src_key_padding_mask=padding_mask)

        # 실제 단어의 출력만 평균 내어 문장 하나를 벡터 하나로 만든다.
        valid = (~padding_mask).unsqueeze(-1)
        sentence = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
        return self.classifier(sentence).squeeze(-1)  # (배치,) 스팸 점수(logit)


def load_data(csv_path):
    df = pd.read_csv(csv_path or DATA_URL, encoding="latin-1")
    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    else:
        df = df[["label", "text"]]
    df = df.dropna(subset=["label", "text"])
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    if df["label"].isna().any():
        raise ValueError("label 열에는 ham 또는 spam만 있어야 합니다.")
    return df


def train(args):
    torch.manual_seed(42)
    df = load_data(args.csv)
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )
    # 평가용 메시지는 단어 사전에 넣지 않는다.
    counts = Counter(word for text in train_df["text"] for word in tokenize(text))
    word2idx = {"<pad>": PAD, "<unk>": UNK}
    word2idx.update({word: i + 2 for i, (word, _) in enumerate(counts.most_common(4998))})

    train_loader = DataLoader(
        SpamDataset(train_df["text"], train_df["label"], word2idx),
        batch_size=args.batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        SpamDataset(test_df["text"], test_df["label"], word2idx),
        batch_size=args.batch_size,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerSpamClassifier(len(word2idx)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                logits = model(inputs.to(device))
                correct += ((logits > 0).cpu() == labels.bool()).sum().item()
                total += len(labels)
        print(f"Epoch {epoch + 1}: loss={total_loss / len(train_df):.4f}, "
              f"test accuracy={correct / total:.3f}")

    torch.save({"model_state": model.state_dict(), "word2idx": word2idx}, args.model)
    print(f"모델 저장: {args.model}")


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    word2idx = checkpoint["word2idx"]
    model = TransformerSpamClassifier(len(word2idx)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    inputs = torch.tensor([encode(args.predict, word2idx)], device=device)
    with torch.no_grad():
        probability = torch.sigmoid(model(inputs)).item()
    print(f"{'SPAM' if probability >= 0.5 else 'HAM'} (스팸 확률: {probability:.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="로컬 CSV 파일 (v1/v2 또는 label/text 열)")
    parser.add_argument("--model", default="transformer_spam_model.pth")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--predict", help="학습된 모델로 분류할 SMS 문장")
    args = parser.parse_args()
    if args.predict is None:
        train(args)
    else:
        predict(args)
