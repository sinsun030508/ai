# 기말고사 대비 정리

시험에 출제되는 코드와 개념을 정리한 문서입니다.

## 배점

| 항목 | 배점 |
| --- | --- |
| 딥러닝 기본 코드 | 50% |
| 3개 최적화 방법 | 25% |
| 피지컬 AI 개념 | 25% |

## 목차

1. [PyTorch 딥러닝 회귀 구현](#1-pytorch-딥러닝-회귀-구현)
2. [PyTorch 딥러닝 분류 구현](#2-pytorch-딥러닝-분류-구현)
3. [K-Fold 교차검증](#3-k-fold-교차검증)
4. [Grid Search](#4-grid-search)
5. [실루엣 계수](#5-실루엣-계수)
6. [피지컬 AI 기본 개념](#6-피지컬-ai-기본-개념)

---

## 1. PyTorch 딥러닝 회귀 구현

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_run, y_power, test_size=0.2, random_state=42
)

sx = StandardScaler().fit(X_train)
sy = StandardScaler().fit(y_train.reshape(-1, 1))

X_t = torch.tensor(sx.transform(X_train), dtype=torch.float32)
y_t = torch.tensor(sy.transform(y_train.reshape(-1, 1)), dtype=torch.float32)

torch.manual_seed(0)
model   = nn.Sequential(nn.Linear(4, 1))
loss_fn = nn.MSELoss()
opt     = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(200):
    opt.zero_grad()
    pred = model(X_t)
    loss = loss_fn(pred, y_t)
    loss.backward()
    opt.step()

w = model[0].weight.detach().numpy().flatten()
print("계수:", (w * sy.scale_ / sx.scale_).round(2))

with torch.no_grad():
    X_e = torch.tensor(sx.transform(X_test), dtype=torch.float32)
    pred_test = sy.inverse_transform(model(X_e).numpy())

print("R2:", round(r2_score(y_test, pred_test), 4))
```

**포인트**

- 회귀는 `y`도 스케일링하므로 `reshape(-1, 1)`이 필요합니다.
- 손실 함수는 `MSELoss`, 출력 노드는 1개입니다.
- 원래 단위 계수는 `w * sy.scale_ / sx.scale_`로 복원합니다.

---

## 2. PyTorch 딥러닝 분류 구현

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_fault, y_fault, test_size=0.2, random_state=42
)

sx  = StandardScaler().fit(X_train)
X_t = torch.tensor(sx.transform(X_train), dtype=torch.float32)
X_e = torch.tensor(sx.transform(X_test),  dtype=torch.float32)
y_t = torch.tensor(y_train, dtype=torch.long)   # (160,) — reshape 안 함

print("y_t:", y_t.shape, y_t.dtype)

torch.manual_seed(0)
model   = nn.Sequential(nn.Linear(2, 2))        # 출력 = 클래스 수
loss_fn = nn.CrossEntropyLoss()
opt     = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(200):
    opt.zero_grad()
    pred = model(X_t)
    loss = loss_fn(pred, y_t)
    loss.backward()
    opt.step()

with torch.no_grad():
    pred = model(X_e).argmax(dim=1).numpy()

print("정확도:", accuracy_score(y_test, pred))
print(confusion_matrix(y_test, pred))
```

**포인트**

- 분류의 `y`는 `long` 타입이며 **reshape하지 않습니다.**
- 손실 함수는 `CrossEntropyLoss`, 출력 노드 수는 **클래스 수**와 같습니다.
- 예측 라벨은 `argmax(dim=1)`로 꺼냅니다.

### 회귀 vs 분류 비교

| 구분 | 회귀 | 분류 |
| --- | --- | --- |
| y 타입 | `float32` | `long` |
| y 형태 | `(n, 1)` | `(n,)` |
| 출력 노드 | 1 | 클래스 수 |
| 손실 함수 | `MSELoss` | `CrossEntropyLoss` |
| 평가 지표 | `r2_score` | `accuracy_score` |

---

## 3. K-Fold 교차검증

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_score

# 1. 샘플 데이터 로드
X, y = load_iris(return_X_y=True)

# 2. 모델 및 K-Fold 설정 (셔플 후 5등분)
model = RandomForestClassifier(random_state=42)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# 3. 교차 검증 점수 계산
scores = cross_val_score(model, X, y, cv=kf, scoring="accuracy")

print("폴드별 점수:", scores)
print("평균 점수:", scores.mean())
```

**포인트**

- 데이터를 `n_splits`개로 나눠 번갈아 검증하므로 평가가 안정적입니다.
- `shuffle=True`로 데이터 순서에 따른 편향을 방지합니다.

---

## 4. Grid Search

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# 1. 샘플 데이터 로드
X, y = load_iris(return_X_y=True)

# 2. 탐색할 하이퍼파라미터 후보 정의
param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [None, 3, 5],
}

# 3. GridSearchCV 실행 (5-Fold 기준)
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X, y)

print("최적 파라미터:", grid_search.best_params_)
print("최고 교차검증 점수:", grid_search.best_score_)

# 최적 파라미터로 재학습된 모델 바로 꺼내기
best_model = grid_search.best_estimator_
```

**포인트**

- 모든 조합을 전부 탐색합니다(위 예시는 2 × 3 = 6조합 × 5폴드 = 30회 학습).
- `n_jobs=-1`은 CPU 전체 코어를 사용한다는 의미입니다.

| 속성 | 의미 |
| --- | --- |
| `best_params_` | 최적 하이퍼파라미터 조합 |
| `best_score_` | 최고 교차검증 평균 점수 |
| `best_estimator_` | 최적 조합으로 재학습된 모델 |

---

## 5. 실루엣 계수

```python
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

# 1. 군집 테스트용 샘플 데이터 생성
X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=42)

# 2. k=2부터 6까지 실루엣 계수 확인
for k in range(2, 7):
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X)
    score = silhouette_score(X, labels)
    print(f"k={k} -> 실루엣 계수: {score:.4f}")
```

**포인트**

- 값의 범위는 **-1 ~ 1**이며 **1에 가까울수록** 군집이 잘 나뉜 것입니다.
- 계수가 가장 높은 `k`가 최적 군집 수입니다.
- 비지도 학습이므로 정답 라벨(`y`) 없이 평가합니다.

---

## 6. 피지컬 AI 기본 개념

### 정의

AI가 센서로 현실을 **인지**하고, 스스로 **판단**해서, 로봇이나 기계로 물리 세계에 직접 **행동**하는 기술입니다.

### 핵심 구조: 인지 → 판단 → 행동

| 단계 | 역할 | 대표 기술 |
| --- | --- | --- |
| 인지 (Perception) | 주변 환경 파악 | 카메라, LiDAR, 레이더, 컴퓨터 비전 |
| 판단 (Planning) | 상황 이해와 행동 결정 | 강화학습, VLA 모델, 월드 모델 |
| 행동 (Action) | 물리적 동작 수행 | 액추에이터, 모터 제어, 로봇 팔 |

### 생성형 AI와의 차이

| 구분 | 생성형 AI | 피지컬 AI |
| --- | --- | --- |
| 결과물 | 텍스트, 이미지 | 물리적 행동 |
| 동작 공간 | 디지털 | 현실 세계 |
| 실패 비용 | 낮음 (재생성 가능) | 높음 (물리적 피해) |

### 주요 응용 분야

| 분야 | 응용 사례 |
| --- | --- |
| 자율주행 | 로보택시, 자율주행 트럭 |
| 휴머노이드 로봇 | Tesla Optimus, Figure, Boston Dynamics Atlas |
| 스마트 팩토리 | 협동로봇(코봇), 불량 검사, 조립 자동화 |
| 물류 | 창고 피킹 로봇, AMR, 배송 로봇 |
| 의료 | 수술 로봇, 재활 로봇 |
| 드론·국방 | 자율비행 드론, 정찰 |
| 농업 | 수확 로봇, 자율 트랙터 |

### 기반 기술

- **디지털 트윈 / 시뮬레이션** — 가상 공간에서 학습 후 현실에 적용(Sim-to-Real)
- **파운데이션 모델** — 로봇의 범용 두뇌 역할
- **엣지 컴퓨팅** — 기기 내부에서 즉시 추론하여 실시간성 확보
- **센서 퓨전** — 여러 센서 데이터를 결합해 인지 정확도 향상

### 한계와 과제

| 과제 | 내용 |
| --- | --- |
| 데이터 부족 | 물리 행동 데이터는 수집 비용이 큼 |
| Sim-to-Real Gap | 시뮬레이션과 실제 환경의 차이 |
| 안전성·책임 | 오작동 시 물리적 피해, 사고 책임 소재 |
| 비용 | 하드웨어 단가가 높음 |
| 실시간성 | 짧은 지연도 사고로 이어질 수 있음 |

---

## 핵심 요약

- **회귀**는 `MSELoss` + 출력 1개, **분류**는 `CrossEntropyLoss` + 출력 = 클래스 수입니다.
- 학습 루프 순서는 `zero_grad → forward → loss → backward → step` 입니다.
- **K-Fold**는 평가 안정화, **Grid Search**는 하이퍼파라미터 탐색, **실루엣 계수**는 군집 품질 평가용입니다.
- **피지컬 AI**는 인지·판단·행동 루프를 현실에서 실시간으로 안전하게 돌리는 것이 핵심입니다.
