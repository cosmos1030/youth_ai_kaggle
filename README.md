# Youth AI Camp - Scene Classification Challenge

비전공자 딥러닝/머신러닝 수강생을 위한 3시간 이미지 분류 경진대회입니다.

---

## 목차

- [대회 개요](#대회-개요) — 참가자용
- [참가 방법](#참가-방법) — 참가자용
- [대회 개설 가이드](#대회-개설-가이드) — 호스트 전용

---

## 대회 개요

- **목표**: 6가지 장면 이미지를 올바르게 분류하는 모델 만들기
- **평가 지표**: Accuracy (정확도)
- **팀 구성**: 3인 1팀
- **시간 제한**: 3시간

### 클래스 목록

| Label | 설명 |
|-------|------|
| 0 | 장면 0 |
| 1 | 장면 1 |
| 2 | 장면 2 |
| 3 | 장면 3 |
| 4 | 장면 4 |
| 5 | 장면 5 |

> 학습 데이터의 이미지를 직접 확인하며 각 클래스가 무엇인지 파악해보세요!

---

## 참가 방법

1. [Kaggle](https://www.kaggle.com) 계정을 만드세요 (없는 경우)
2. 대회 링크에 접속하여 팀에 참가하세요
3. **Data** 탭에서 데이터를 다운로드하세요
4. `notebooks/starter_notebook.ipynb`을 열어 기본 코드를 실행하세요
5. 모델을 개선한 후 `submission.csv`를 생성하여 제출하세요

### 데이터 구조

```
train/
├── 0/        ← 클래스 0 이미지
├── 1/        ← 클래스 1 이미지
├── 2/
├── 3/
├── 4/
└── 5/

test/
├── 00001.jpg
├── 00002.jpg
└── ...       ← 정답 없음, 예측 대상
```

### 제출 형식

`submission.csv`를 아래 형식으로 만들어 **Submit Predictions**에 업로드하세요.

```
ImageId,Label
00001.jpg,0
00002.jpg,3
00003.jpg,5
...
```

### 성능 개선 아이디어

- **Data Augmentation**: `RandomHorizontalFlip`, `RandomRotation` 등으로 학습 데이터 다양화
- **더 깊은 CNN**: Conv 레이어 추가, 필터 수 증가
- **BatchNorm / Dropout**: 학습 안정화 및 과적합 방지
- **이미지 크기 키우기**: `IMG_SIZE`를 96, 128로 높이면 정보 손실 감소
- **Transfer Learning**: `torchvision.models`의 사전 학습 모델 활용

---

## 대회 개설 가이드

> **호스트 전용** — 대회를 처음 열 때 한 번만 수행합니다.

### Step 0. 환경 준비

```bash
conda create -n youth_ai python=3.10 -y
conda activate youth_ai
pip install kaggle torch torchvision pillow pandas tqdm
```

### Step 1. 데이터 준비

Kaggle API 키를 설정한 뒤 `prepare_data.py`를 실행합니다.

**API 키 설정**
1. [kaggle.com](https://www.kaggle.com) → 프로필 → **Settings** → **API** → **Create New Token**
2. 발급된 토큰을 환경 변수로 설정:
   ```bash
   export KAGGLE_USERNAME=<your_username>
   export KAGGLE_KEY=<your_api_key>
   ```

**스크립트 실행**
```bash
python prepare_data.py
```

생성 파일:

| 파일 | 설명 |
|------|------|
| `data/train/` | 클래스 폴더(0~5)별 학습 이미지 |
| `data/test/` | 번호 파일명의 테스트 이미지 (정답 없음) |
| `data/sample_submission.csv` | 제출 양식 예시 |
| `data/answer.csv` | **정답 파일 — 절대 공개 금지** |

### Step 2. Kaggle InClass 대회 생성

1. [kaggle.com/competitions/hosting](https://www.kaggle.com/competitions/hosting) 접속
2. **Host a Competition** → **InClass Competition** 선택
3. 아래 항목 입력:

| 항목 | 값 |
|------|-----|
| Title | `Youth AI Camp - Scene Classification Challenge` |
| Evaluation Metric | `Categorization Accuracy` |
| Submission format | CSV (columns: `ImageId`, `Label`) |
| Team size | 최대 3명 |
| Deadline | 대회 당일 종료 시각 |
| Daily submission limit | 15 |

### Step 3. 데이터셋 업로드

**학습/테스트 데이터 (참가자 공개)**

1. `data/train/`, `data/test/`, `data/sample_submission.csv`를 하나의 zip으로 압축
   ```bash
   cd data && zip -r ../competition_data.zip train/ test/ sample_submission.csv
   ```
2. Kaggle 대회 페이지 → **Data** 탭 → **Add Dataset** → zip 업로드

**정답 파일 (채점용, 비공개)**

1. 대회 설정 페이지 → **Evaluation** 탭 → **Solution File** 항목에 `data/answer.csv` 업로드

### Step 4. 대회 공개 및 공유

1. 설정 완료 후 **Publish** 클릭
2. 생성된 대회 URL을 학생들에게 공유
3. 학생들은 URL 접속 → **Join Competition** → 팀 생성

> InClass 대회는 Kaggle 승인 없이 즉시 개설할 수 있습니다.

---

## 파일 구조

```
youth_ai_kaggle/
├── README.md
├── prepare_data.py             # 호스트 전용: 데이터 가공 스크립트
├── train_and_evaluate.py       # 호스트 전용: 파이프라인 테스트 스크립트
└── notebooks/
    └── starter_notebook.ipynb  # 참가자용: 시작 코드
```

> `data/` 폴더와 `raw_data/` 폴더는 `.gitignore`에 포함되어 있습니다.
> 데이터는 Kaggle 대회 페이지에서 직접 다운로드하세요.
