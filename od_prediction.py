import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

# =========================
# Load Embedding
# =========================

z = np.load(
    "./checkpoints_balanced_fusion/z_fused_balanced.npy"
)

# =========================
# Load OD Data
# =========================

od = pd.read_csv(
    "./stationsOD_cleaned.csv"
)

# =========================
# Load Node Mapping
# =========================

node2id = {}

with open(
    "./processed_data_2/node_mapping.txt",
    encoding="utf-8"
) as f:

    for line in f:

        idx, name = line.strip().split("\t")

        node2id[name] = int(idx)

# =========================
# Build Dataset
# =========================

X = []

y = []

for _, row in od.iterrows():

    s = row["出发站"]

    t = row["到达站"]

    if s not in node2id:
        continue

    if t not in node2id:
        continue

    i = node2id[s]

    j = node2id[t]

    zi = z[i]

    zj = z[j]

    feat = np.concatenate([
        zi,
        zj,
        np.abs(zi - zj),
        zi * zj
    ])

    X.append(feat)

    y.append(row["人数"])

X = np.array(X)

y = np.log1p(np.array(y))

print("Dataset Shape:", X.shape)

# =========================
# Train/Test
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Model
# =========================

model = XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

rmse = np.sqrt(
    mean_squared_error(y_test, pred)
)
r2 = r2_score(y_test, pred)
print("\n======================")
print("OD Flow Prediction")
print("======================")
print(f"R2: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")