"""
evaluate_baselines.py
对基线模型生成的嵌入进行全面的下游任务评估：
- 链路预测 (AUC, AP)
- 等级分类 (SVM, XGBoost, 及 SMOTE 版本)
- 中心性预测 (度中心性、介数中心性，随机森林回归)
- 客流 OD 预测 (XGBoost 回归)
"""

import torch
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, classification_report, mean_squared_error, r2_score
from imblearn.over_sampling import SMOTE
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')
# ==================== 配置 ====================
class Config:
    # 嵌入路径（根据你保存的模型嵌入修改）
    embed_paths = {
        "MLP": "./baseline_embeddings/mlp_emb.npy",
        "GCN": "./baseline_embeddings/gcn_emb.npy",
        "GAT": "./baseline_embeddings/gat_emb.npy",
        "GPRGNN": "./baseline_embeddings/gprgnn_emb.npy",
        "DeepWalk": "./baseline_embeddings/deepwalk_emb.npy"
    }
    graph_path = "./processed_data_2/graph_data_enhanced.pt"
    od_path = "stationsOD_cleaned.csv"
    info_path = "station_info.xlsx"
    node_mapping_path = "./processed_data_2/node_mapping.txt"
    random_seed = 42
    test_ratio = 0.2          # 等级分类、中心性预测的测试比例
    link_pred_neg_ratio = 1.0  # 负边数量 = 正边数量 * 该值
    od_sample_ratio = 0.1      # OD预测采样比例（边数较多时可采样）

# ==================== 数据加载 ====================
def load_embeddings(embed_path):
    emb = np.load(embed_path)
    print(f"Loaded {embed_path}, shape: {emb.shape}")
    return emb

def load_graph_data():
    data = torch.load(Config.graph_path, weights_only=False)
    edge_index = data.edge_index_adj.numpy()           # [2, E]
    labels = data.y_grade.numpy()                      # [N]
    # 节点数
    num_nodes = data.x.shape[0]
    return edge_index, labels, num_nodes

def load_od_data(node_mapping):
    # node_mapping: dict {station_name: node_id}
    od_df = pd.read_csv(Config.od_path, low_memory=False)
    # 构建客流矩阵（稀疏表示）
    flow_dict = defaultdict(float)
    for _, row in od_df.iterrows():
        dep, arr = row['出发站'], row['到达站']
        if dep in node_mapping and arr in node_mapping:
            u, v = node_mapping[dep], node_mapping[arr]
            if u > v:
                u, v = v, u
            flow_dict[(u, v)] += row['人数']
    return flow_dict

def load_node_mapping():
    node2id = {}
    with open(Config.node_mapping_path, 'r', encoding='utf-8') as f:
        for line in f:
            idx, name = line.strip().split('\t')
            node2id[name] = int(idx)
    return node2id

# ==================== 链路预测 ====================
def evaluate_link_prediction(emb, edge_index, num_nodes, neg_ratio=1.0):
    """
    emb: [N, D] 节点嵌入
    edge_index: [2, E] 原始边（无向，每条边只出现一次）
    """
    # 构建正样本边集
    pos_edges = set()
    for i in range(edge_index.shape[1]):
        u, v = edge_index[0, i], edge_index[1, i]
        if u > v:
            u, v = v, u
        pos_edges.add((u, v))
    pos_edges = list(pos_edges)
    n_pos = len(pos_edges)

    # 生成负样本边（随机采样不存在的边）
    neg_edges = set()
    all_pos = set(pos_edges)
    while len(neg_edges) < int(n_pos * neg_ratio):
        u = np.random.randint(num_nodes)
        v = np.random.randint(num_nodes)
        if u != v:
            if u > v:
                u, v = v, u
            if (u, v) not in all_pos:
                neg_edges.add((u, v))
    neg_edges = list(neg_edges)

    # 计算余弦相似度
    emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    pos_scores = []
    for u, v in pos_edges:
        pos_scores.append(np.dot(emb_norm[u], emb_norm[v]))
    neg_scores = []
    for u, v in neg_edges:
        neg_scores.append(np.dot(emb_norm[u], emb_norm[v]))

    y_true = [1] * len(pos_scores) + [0] * len(neg_scores)
    y_score = pos_scores + neg_scores
    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    return auc, ap

# ==================== 等级分类（合并为4类）====================
def merge_labels_4class(y):
    """将原始等级1-6合并为4类: 1->1(特等+一等), 2->2(二等), 3->3(三等), 4,5,6->4(四等+五等)"""
    y_new = np.zeros_like(y)
    y_new[y == 1] = 1
    y_new[y == 2] = 1
    y_new[y == 3] = 2
    y_new[y == 4] = 3
    y_new[y == 5] = 4
    y_new[y == 6] = 4
    # 去除未知标签(0)的节点
    mask = y > 0
    return y_new[mask], mask


def evaluate_classification(emb, labels):
    y_4, mask = merge_labels_4class(labels)
    X = emb[mask]
    # 将标签映射为 0..C-1 连续整数
    unique_labels = np.unique(y_4)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    y_4_mapped = np.array([label_map[val] for val in y_4])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_4_mapped, test_size=Config.test_ratio,
        random_state=Config.random_seed, stratify=y_4_mapped
    )

    results = {}

    # SVM (RBF)
    svm = SVC(kernel='rbf', class_weight='balanced', random_state=Config.random_seed)
    param_grid = {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.01, 0.1]}
    grid = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    y_pred = grid.predict(X_test)
    results['SVM'] = accuracy_score(y_test, y_pred)

    # XGBoost
    num_class = len(unique_labels)
    xgb = XGBClassifier(objective='multi:softmax', num_class=num_class,
                        eval_metric='mlogloss', use_label_encoder=False,
                        random_state=Config.random_seed)
    param_grid = {'n_estimators': [100, 200], 'max_depth': [3, 5, 7],
                  'learning_rate': [0.01, 0.1]}
    grid = GridSearchCV(xgb, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    y_pred = grid.predict(X_test)
    results['XGBoost'] = accuracy_score(y_test, y_pred)

    # SVM + SMOTE
    smote = SMOTE(random_state=Config.random_seed)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    svm_smote = SVC(kernel='rbf', class_weight='balanced', random_state=Config.random_seed)
    svm_smote.fit(X_train_res, y_train_res)
    y_pred = svm_smote.predict(X_test)
    results['SVM+SMOTE'] = accuracy_score(y_test, y_pred)

    # XGBoost + SMOTE
    xgb_smote = XGBClassifier(objective='multi:softmax', num_class=num_class,
                              eval_metric='mlogloss', use_label_encoder=False,
                              random_state=Config.random_seed)
    xgb_smote.fit(X_train_res, y_train_res)
    y_pred = xgb_smote.predict(X_test)
    results['XGBoost+SMOTE'] = accuracy_score(y_test, y_pred)

    return results

# ==================== 中心性预测 ====================
def compute_centralities(edge_index, num_nodes):
    """计算度中心性和介数中心性（使用 networkx 或自定义）"""
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    for i in range(edge_index.shape[1]):
        u, v = edge_index[0, i], edge_index[1, i]
        G.add_edge(u, v)
    degree = np.array([d for _, d in G.degree()])
    # 介数中心性可能较慢，可采样或使用近似
    betweenness = nx.betweenness_centrality(G, normalized=True)
    betweenness = np.array([betweenness[i] for i in range(num_nodes)])
    return degree, betweenness

def evaluate_centrality(emb, degree, betweenness):
    # 移除孤立的0度节点？不需要，保留
    # 划分训练/测试集（随机，非分层）
    X_train, X_test, y_deg_train, y_deg_test = train_test_split(
        emb, degree, test_size=Config.test_ratio, random_state=Config.random_seed
    )
    _, _, y_bet_train, y_bet_test = train_test_split(
        emb, betweenness, test_size=Config.test_ratio, random_state=Config.random_seed
    )
    results = {}
    # 度中心性回归
    rf_deg = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=42
    )
    rf_deg.fit(X_train, y_deg_train)
    y_pred = rf_deg.predict(X_test)
    rmse_deg = np.sqrt(mean_squared_error(y_deg_test, y_pred))
    r2_deg = r2_score(y_deg_test, y_pred)
    results['Degree_RMSE'] = rmse_deg
    results['Degree_R2'] = r2_deg

    # 介数中心性回归
    rf_bet = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=42
    )
    rf_bet.fit(X_train, y_bet_train)
    y_pred = rf_bet.predict(X_test)
    rmse_bet = np.sqrt(mean_squared_error(y_bet_test, y_pred))
    r2_bet = r2_score(y_bet_test, y_pred)
    results['Betweenness_RMSE'] = rmse_bet
    results['Betweenness_R2'] = r2_bet
    return results

# ==================== 客流 OD 预测 ====================
def build_od_features(emb, flow_dict, sample_ratio=0.1):
    """
    构建站点对特征向量，采样部分正样本（有流量的边），并生成等量负样本。
    flow_dict: dict with keys as tuple (u, v) (u < v) and values as flow.
    """
    # 确保 flow_dict 的键是元组
    items = list(flow_dict.items())
    if len(items) == 0:
        return np.array([]), np.array([])

    # 随机打乱
    np.random.shuffle(items)
    n_pos = int(len(items) * sample_ratio)
    pos_items = items[:n_pos]

    X_list = []
    y_list = []

    for key, flow in pos_items:
        # key 可能是 (u, v) 元组，也可能是整数（错误情况）
        if isinstance(key, tuple) and len(key) == 2:
            u, v = key
        elif isinstance(key, int):
            # 错误的键格式，跳过或尝试修复（但通常不会出现）
            print(f"Warning: unexpected key type {type(key)} value {key}, skipping")
            continue
        else:
            continue
        feats = build_pair_features(emb[u], emb[v])
        X_list.append(feats)
        y_list.append(np.log1p(flow))

    # 负样本：随机采样不存在的边
    all_nodes = set(range(emb.shape[0]))
    existing_pairs = set(flow_dict.keys())  # 注意：这里必须是元组集合
    neg_pairs = []
    n_neg = len(pos_items)
    while len(neg_pairs) < n_neg:
        u = np.random.randint(emb.shape[0])
        v = np.random.randint(emb.shape[0])
        if u == v:
            continue
        if u > v:
            u, v = v, u
        if (u, v) not in existing_pairs:
            neg_pairs.append((u, v))
    for u, v in neg_pairs:
        feats = build_pair_features(emb[u], emb[v])
        X_list.append(feats)
        y_list.append(0.0)

    return np.array(X_list), np.array(y_list)

def build_pair_features(h_i, h_j):
    """式(5-2): 拼接 h_i, h_j, |h_i - h_j|, h_i * h_j"""
    diff = np.abs(h_i - h_j)
    prod = h_i * h_j
    return np.concatenate([h_i, h_j, diff, prod])

def evaluate_od_prediction(emb, flow_dict, sample_ratio=0.1):
    X, y = build_od_features(emb, flow_dict, sample_ratio)
    # 划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=Config.random_seed
    )
    xgb = XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
    )

    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    return rmse, r2

# ==================== 主评估函数 ====================
def evaluate_all_baselines():
    # 加载全局数据
    edge_index, labels, num_nodes = load_graph_data()
    node_mapping = load_node_mapping()
    flow_dict = load_od_data(node_mapping)
    degree, betweenness = compute_centralities(edge_index, num_nodes)

    all_results = {}
    for name, emb_path in Config.embed_paths.items():
        if not os.path.exists(emb_path):
            print(f"Skip {name}: embedding file not found at {emb_path}")
            continue
        print(f"\n{'='*50}")
        print(f"Evaluating {name}...")
        emb = load_embeddings(emb_path)
        # 确保嵌入维度与节点数一致
        assert emb.shape[0] == num_nodes, f"Embedding shape mismatch for {name}"

        # 1. 链路预测
        auc, ap = evaluate_link_prediction(emb, edge_index, num_nodes, neg_ratio=Config.link_pred_neg_ratio)
        print(f"Link Prediction: AUC={auc:.4f}, AP={ap:.4f}")

        # 2. 等级分类
        cls_metrics = evaluate_classification(emb, labels)
        print(f"Classification: {cls_metrics}")

        # 3. 中心性预测
        cent_metrics = evaluate_centrality(emb, degree, betweenness)
        print(f"Centrality: RMSE_deg={cent_metrics['Degree_RMSE']:.4f}, R2_deg={cent_metrics['Degree_R2']:.4f}; RMSE_bet={cent_metrics['Betweenness_RMSE']:.4f}, R2_bet={cent_metrics['Betweenness_R2']:.4f}")

        # 4. OD 预测
        od_rmse, od_r2 = evaluate_od_prediction(emb, flow_dict, sample_ratio=Config.od_sample_ratio)
        print(f"OD Prediction: RMSE={od_rmse:.4f}, R2={od_r2:.4f}")

        all_results[name] = {
            'Link_AUC': auc,
            'Link_AP': ap,
            'Classification': cls_metrics,
            'Centrality': cent_metrics,
            'OD_RMSE': od_rmse,
            'OD_R2': od_r2
        }

    return all_results

if __name__ == "__main__":
    results = evaluate_all_baselines()
    print("\n\n========== FINAL RESULTS ==========")
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  Link AUC/AP: {metrics['Link_AUC']:.4f}/{metrics['Link_AP']:.4f}")
        print(f"  Class Acc (SVM/XGB/SMOTE-SVM/SMOTE-XGB): {metrics['Classification']['SVM']:.4f}/{metrics['Classification']['XGBoost']:.4f}/{metrics['Classification']['SVM+SMOTE']:.4f}/{metrics['Classification']['XGBoost+SMOTE']:.4f}")
        print(f"  Centrality R2 (Degree/Betweenness): {metrics['Centrality']['Degree_R2']:.4f}/{metrics['Centrality']['Betweenness_R2']:.4f}")
        print(f"  OD Prediction R2: {metrics['OD_R2']:.4f}")