"""
Intel Image Classification 데이터를 Kaggle InClass 대회 형식으로 가공하는 스크립트

사전 준비:
    1. Kaggle API 키 설정:
       - kaggle.com → 우측 상단 프로필 → Settings → API → Create New Token
       - 다운로드된 kaggle.json을 ~/.kaggle/kaggle.json 으로 이동
       - chmod 600 ~/.kaggle/kaggle.json
    2. 패키지 설치:
       pip install kaggle pillow pandas tqdm

사용법:
    python prepare_data.py

생성 파일:
    data/train/          - 학습 이미지 (0~5 숫자 폴더)
    data/test/           - 테스트 이미지 (번호로만, 정답 없음)
    data/sample_submission.csv
    data/answer.csv      - 정답 파일 (호스트 전용 → Kaggle Solution File로 업로드)

Kaggle 업로드:
    - train/, test/, sample_submission.csv → zip으로 묶어 Dataset 등록
    - answer.csv → 대회 설정 시 Solution File로 업로드 (학생 비공개)
"""

import os
import shutil
import random
import pandas as pd
from pathlib import Path
from tqdm import tqdm

SEED = 42
random.seed(SEED)

LABEL_MAP = {
    "buildings": 0,
    "forest":    1,
    "glacier":   2,
    "mountain":  3,
    "sea":       4,
    "street":    5,
}

# ── 1. 데이터 다운로드 ────────────────────────────────────────────────────────
print("Intel Image Classification 데이터 다운로드 중...")
os.system("kaggle datasets download -d puneet6060/intel-image-classification --unzip -p raw_data")
print("다운로드 완료\n")

# ── 2. 경로 설정 ─────────────────────────────────────────────────────────────
RAW_TRAIN = Path("raw_data/seg_train/seg_train")
RAW_TEST  = Path("raw_data/seg_test/seg_test")

OUT_TRAIN = Path("data/train")
OUT_TEST  = Path("data/test")
OUT_TRAIN.mkdir(parents=True, exist_ok=True)
OUT_TEST.mkdir(parents=True, exist_ok=True)

# ── 3. train 폴더 구성 (클래스 이름 → 숫자 폴더) ─────────────────────────────
print("train/ 폴더 구성 중...")
for cls, label in LABEL_MAP.items():
    src = RAW_TRAIN / cls
    dst = OUT_TRAIN / str(label)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    count = len(list(dst.glob("*.jpg")))
    print(f"  {label}/ ({cls}): {count}장")

# ── 4. test 폴더 구성 (정답 숨김, 섞인 순서) ─────────────────────────────────
print("\ntest/ 폴더 구성 중...")
test_records = []
image_id = 1

for cls, label in LABEL_MAP.items():
    src_dir = RAW_TEST / cls
    images = sorted(src_dir.glob("*.jpg"))
    for img_path in tqdm(images, desc=f"  {cls}"):
        new_name = f"{image_id:05d}.jpg"
        shutil.copy(img_path, OUT_TEST / new_name)
        test_records.append({"ImageId": new_name, "Label": label})
        image_id += 1

# 클래스 순서가 드러나지 않도록 섞기
random.shuffle(test_records)

# 두 단계 rename으로 파일명 충돌 방지
# 1단계: 모든 파일을 tmp_ 접두사로 임시 이름 변경
for rec in test_records:
    os.rename(OUT_TEST / rec["ImageId"], OUT_TEST / f"tmp_{rec['ImageId']}")

# 2단계: 섞인 순서로 최종 이름 부여
renamed = []
for i, rec in enumerate(test_records, 1):
    tmp_name = f"tmp_{rec['ImageId']}"
    new_name = f"{i:05d}.jpg"
    os.rename(OUT_TEST / tmp_name, OUT_TEST / new_name)
    renamed.append({"ImageId": new_name, "Label": rec["Label"]})

print(f"\n  총 테스트 이미지: {len(renamed)}장")

# ── 5. answer.csv 생성 (호스트 전용) ─────────────────────────────────────────
answer_df = pd.DataFrame(renamed)
answer_df.to_csv("data/answer.csv", index=False)
print("data/answer.csv 저장 완료 (Kaggle Solution File로 업로드)")

# ── 6. sample_submission.csv 생성 ────────────────────────────────────────────
sample_df = pd.DataFrame({
    "ImageId": answer_df["ImageId"],
    "Label":   [0] * len(answer_df)
})
sample_df.to_csv("data/sample_submission.csv", index=False)
print("data/sample_submission.csv 저장 완료")

print("\n=== 완료 ===")
print("Kaggle에 업로드할 파일:")
print("  [Dataset]       data/train/, data/test/, data/sample_submission.csv")
print("  [Solution File] data/answer.csv  ← 절대 학생 공유 금지")
print("\nraw_data/ 폴더는 삭제해도 됩니다.")
