import numpy as np
import torch
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# =========================
# Load Embedding
# =========================

z = np.load(
    "./checkpoints_balanced_fusion/z_fused_balanced.npy"
)

data = torch.load(
    "./processed_data_2/graph_data_enhanced.pt",
    weights_only=False
)

# =========================
# Build Graph
# =========================

edge_index = data.edge_index_adj.cpu().numpy()

G = nx.Graph()

edges = list(zip(edge_index[0], edge_index[1]))

G.add_edges_from(edges)

num_nodes = z.shape[0]

# =========================
# Centrality Labels
# =========================

degree_dict = dict(G.degree())

betweenness_dict = nx.betweenness_centrality(
    G,
    normalized=True
)

degree_y = np.array([
    degree_dict[i]
    for i in range(num_nodes)
])

between_y = np.array([
    betweenness_dict[i]
    for i in range(num_nodes)
])

# =========================
# Regression Function
# =========================

def evaluate_regression(X, y, name):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    reg = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=42
    )

    reg.fit(X_train, y_train)

    pred = reg.predict(X_test)

    rmse = np.sqrt(
        mean_squared_error(y_test, pred)
    )

    r2 = r2_score(y_test, pred)

    print("\n======================")
    print(name)
    print("======================")

    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

# =========================
# Evaluate
# =========================

evaluate_regression(
    z,
    degree_y,
    "Degree Prediction"
)

evaluate_regression(
    z,
    between_y,
    "Betweenness Prediction"
)