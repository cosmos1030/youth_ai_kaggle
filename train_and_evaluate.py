"""
간단한 CNN을 학습시키고 submission.csv를 생성한 뒤 채점까지 수행하는 테스트 스크립트
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

# ── 설정 ─────────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")
TRAIN_DIR   = DATA_DIR / "train"
TEST_DIR    = DATA_DIR / "test"
ANSWER_CSV  = DATA_DIR / "answer.csv"

IMG_SIZE    = 64
NUM_CLASSES = 6
BATCH_SIZE  = 32
EPOCHS      = 10
SEED        = 42

DEVICE = ("cuda"  if torch.cuda.is_available() else
          "mps"   if torch.backends.mps.is_available() else "cpu")

torch.manual_seed(SEED)
print(f"장치: {DEVICE}")

# ── 데이터 로드 ───────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

full_ds = datasets.ImageFolder(TRAIN_DIR, transform=transform)
val_n   = int(0.2 * len(full_ds))
train_ds, val_ds = random_split(full_ds, [len(full_ds) - val_n, val_n],
                                 generator=torch.Generator().manual_seed(SEED))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"학습: {len(train_ds)}장 / 검증: {len(val_ds)}장")

# ── 모델 정의 ─────────────────────────────────────────────────────────────────
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256), nn.ReLU(),
            nn.Linear(256, NUM_CLASSES)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

model     = CNN().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# ── 학습 ─────────────────────────────────────────────────────────────────────
best_val_acc = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    train_correct = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        train_correct += (out.argmax(1) == labels).sum().item()

    model.eval()
    val_correct = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            val_correct += (model(imgs).argmax(1) == labels).sum().item()

    tr_acc  = train_correct / len(train_ds)
    val_acc = val_correct   / len(val_ds)
    best_val_acc = max(best_val_acc, val_acc)
    print(f"Epoch {epoch:2d}/{EPOCHS}  Train Acc: {tr_acc:.4f}  Val Acc: {val_acc:.4f}")

print(f"\n최고 검증 정확도: {best_val_acc:.4f}")

# ── 예측 및 submission.csv 생성 ───────────────────────────────────────────────
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

test_images = sorted(TEST_DIR.glob("*.jpg"))
model.eval()
image_ids, predictions = [], []

with torch.no_grad():
    for img_path in tqdm(test_images, desc="Predicting"):
        img = test_transform(Image.open(img_path).convert("RGB"))
        pred = model(img.unsqueeze(0).to(DEVICE)).argmax(1).item()
        image_ids.append(img_path.name)
        predictions.append(pred)

sub_df = pd.DataFrame({"ImageId": image_ids, "Label": predictions})
sub_df.to_csv("submission.csv", index=False)
print(f"\nsubmission.csv 저장 완료 ({len(sub_df)}개 예측)")

# ── 채점 (answer.csv와 비교) ──────────────────────────────────────────────────
answer_df = pd.read_csv(ANSWER_CSV)
merged    = sub_df.merge(answer_df, on="ImageId", suffixes=("_pred", "_true"))
accuracy  = (merged["Label_pred"] == merged["Label_true"]).mean()

print("\n" + "="*40)
print(f"  최종 테스트 Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print("="*40)

# 클래스별 정확도
print("\n클래스별 정확도:")
for cls in range(NUM_CLASSES):
    mask    = merged["Label_true"] == cls
    cls_acc = (merged.loc[mask, "Label_pred"] == cls).mean()
    print(f"  클래스 {cls}: {cls_acc:.4f}  ({mask.sum()}개)")
