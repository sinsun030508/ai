(기말고사) 시험 외울 내용 안내
시험 내용 외울 부분과 공부할 부분 안내해드립니다. :)

점수배점은 딥러닝 기본코드(50%, 3개 최적화 방법 25%, 피지컬AI 개념 25%) 입니다.

 

1. Pytorch를 이용한 딥러닝 회귀 구현

X_train, X_test, y_train, y_test = train_test_split(X_run, y_power, test_size=0.2, random_state=42)
sx = StandardScaler().fit(X_train);  sy = StandardScaler().fit(y_train.reshape(-1, 1))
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
    pred_test = sy.inverse_transform(model(torch.tensor(sx.transform(X_test), dtype=torch.float32)).numpy())
print("R2:", round(r2_score(y_test, pred_test), 4))
.
2. Pytorch를 이용한 딥러닝 분류 구현
X_train, X_test, y_train, y_test = train_test_split(X_fault, y_fault, test_size=0.2, random_state=42)
sx = StandardScaler().fit(X_train)
X_t = torch.tensor(sx.transform(X_train), dtype=torch.float32)
X_e = torch.tensor(sx.transform(X_test),  dtype=torch.float32)
y_t = torch.tensor(y_train, dtype=torch.long)          # (160,) — reshape 안 함
print("y_t:", y_t.shape, y_t.dtype)

torch.manual_seed(0)
model   = nn.Sequential(nn.Linear(2, 2))              # 출력 = 클래스 수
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
.
3. K-Fold 교차검증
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

  .

4. Grid Search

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

.

5. 실루엣 계수 구하기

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

.

6. 피지컬 AI의 기본 개념들 (어렵지 않은 내용들만 나옵니다.)
