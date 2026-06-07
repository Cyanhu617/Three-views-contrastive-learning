"""
train_contrastive_balanced_sampling.py
三视图对比学习 + 可训练自适应融合 + 类别平衡采样 + 标签合并为4类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置 ====================
class Config:
    data_path = "./processed_data_2/graph_data_enhanced.pt"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    embed_dim = 64
    gcn_hidden = 128
    mlp_hidden = 128
    temperature = 0.1
    fusion_weight = 0.1          # 视图一致性损失的权重
    lr = 1e-3
    weight_decay = 1e-5
    epochs = 5000
    grad_clip = 1.0
    warmup_epochs = 50
    lp_test_ratio = 0.1
    batch_size_per_class = 32    # 每个类别在每个batch中采样的节点数
    save_dir = "./checkpoints_balanced_fusion"
    os.makedirs(save_dir, exist_ok=True)

cfg = Config()

# ==================== 编码器 ====================
class TopoEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x, edge_index):
        x = self.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x

class FlowEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class ProjectionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class AdaptiveFusion(nn.Module):
    """
    基于同配偏好（与 静态+客流 融合特征的相似度）的自适应融合
    输入：
        z1, z2, z3: 三个视图的嵌入 [N, D]
        base_feat: 基准特征，即静态+客流特征 [N, base_dim]
    """
    def __init__(self, embed_dim, base_dim):
        super().__init__()
        self.base_proj = nn.Linear(base_dim, embed_dim)   # 将基准特征映射到与嵌入相同的空间
        self.temperature = nn.Parameter(torch.ones(1) * 0.5)   # 可学习的温度

    def forward(self, z1, z2, z3, base_feat):
        base_emb = self.base_proj(base_feat)              # [N, D]
        # 计算每个视图与基准特征的余弦相似度
        sim1 = F.cosine_similarity(z1, base_emb, dim=1).unsqueeze(1)
        sim2 = F.cosine_similarity(z2, base_emb, dim=1).unsqueeze(1)
        sim3 = F.cosine_similarity(z3, base_emb, dim=1).unsqueeze(1)
        logits = torch.cat([sim1, sim2, sim3], dim=1) / self.temperature
        weights = F.softmax(logits, dim=1)
        z_fused = weights[:, 0:1] * z1 + weights[:, 1:2] * z2 + weights[:, 2:3] * z3
        return z_fused, weights

# ==================== 损失函数 ====================
def contrastive_loss(z1, z2, temperature):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = torch.mm(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    loss = F.cross_entropy(logits, labels)
    return loss

def consistency_loss(z_fused, z_views, temperature=0.5):
    z_fused_norm = F.normalize(z_fused, dim=1)
    loss = 0
    for z_view in z_views:
        z_view_norm = F.normalize(z_view, dim=1)
        sim = (z_fused_norm * z_view_norm).sum(dim=1).mean()
        loss += -torch.log(sim + 1e-8)
    return loss / len(z_views)

# ==================== 类别平衡采样器 ====================
def get_balanced_indices(class_indices, batch_per_class, num_classes):
    """
    class_indices: dict {class_label: list of node indices}
    batch_per_class: 每个类别采样的节点数
    num_classes: 类别总数
    返回: 一个包含 batch_size = num_classes * batch_per_class 的索引列表
    """
    indices = []
    for c in range(1, num_classes + 1):
        lst = class_indices[c]
        if len(lst) < batch_per_class:
            # 如果该类样本不足，则重复采样（带替换）
            chosen = np.random.choice(lst, batch_per_class, replace=True).tolist()
        else:
            chosen = np.random.choice(lst, batch_per_class, replace=False).tolist()
        indices.extend(chosen)
    return indices

# ==================== 链路预测评估 ====================
def evaluate_link_prediction(z, test_edges, neg_edges):
    z = F.normalize(torch.from_numpy(z).float(), dim=1).to(cfg.device)
    pos_sim = (z[test_edges[0]] * z[test_edges[1]]).sum(dim=1).cpu().numpy()
    neg_sim = (z[neg_edges[0]] * z[neg_edges[1]]).sum(dim=1).cpu().numpy()
    y_true = np.concatenate([np.ones_like(pos_sim), np.zeros_like(neg_sim)])
    y_score = np.concatenate([pos_sim, neg_sim])
    return roc_auc_score(y_true, y_score), average_precision_score(y_true, y_score)

# ==================== 下游分类器 ====================
def evaluate_with_svm(X_train, X_test, y_train, y_test):
    print("\n========== SVM (RBF) 分类 ==========")
    svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
    param_grid = {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.01, 0.1]}
    grid = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"最佳参数: {grid.best_params_}")
    y_pred = grid.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))
    return grid.best_estimator_

def evaluate_with_xgboost(X_train, X_test, y_train, y_test):
    print("\n========== XGBoost 分类 ==========")
    unique_labels = np.unique(np.concatenate([y_train, y_test]))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    y_train_mapped = np.array([label_map[old] for old in y_train])
    y_test_mapped = np.array([label_map[old] for old in y_test])
    num_class = len(unique_labels)
    xgb = XGBClassifier(
        objective='multi:softmax',
        num_class=num_class,
        eval_metric='mlogloss',
        use_label_encoder=False,
        random_state=42
    )
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0]
    }
    grid = GridSearchCV(xgb, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train_mapped)
    print(f"最佳参数: {grid.best_params_}")
    y_pred_mapped = grid.predict(X_test)
    inv_map = {v: k for k, v in label_map.items()}
    y_pred = np.array([inv_map[p] for p in y_pred_mapped])
    acc = accuracy_score(y_test, y_pred)
    print(f"准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))
    return grid.best_estimator_

# ==================== 主训练函数 ====================
def train():
    print("=" * 50)
    print("加载增强视图数据...")
    data = torch.load(cfg.data_path, weights_only=False)
    data = data.to(cfg.device)

    static_feat = data.x                     # [N, 3]
    flow_feat = data.flow_feat               # [N, 8]
    unified_feat = torch.cat([static_feat, flow_feat], dim=1)  # [N, 11]
    num_nodes = static_feat.shape[0]
    print(f"节点数: {num_nodes}")
    print(f"静态特征维度: {static_feat.shape[1]}")
    print(f"统一流量输入维度: {unified_feat.shape[1]}")

    # 链路预测划分（保持不变）
    edge_index_adj = data.edge_index_adj
    num_edges = edge_index_adj.shape[1]
    perm = torch.randperm(num_edges, device=cfg.device)
    test_edge_mask = perm[:int(cfg.lp_test_ratio * num_edges)]
    train_edge_mask = perm[int(cfg.lp_test_ratio * num_edges):]
    train_edge_index = edge_index_adj[:, train_edge_mask]
    test_edge_index = edge_index_adj[:, test_edge_mask]

    existing_edges = set((u, v) for u, v in edge_index_adj.t().tolist())
    neg_edges = []
    while len(neg_edges) < test_edge_index.shape[1]:
        u = torch.randint(0, num_nodes, (1,)).item()
        v = torch.randint(0, num_nodes, (1,)).item()
        if u != v and (u, v) not in existing_edges and (v, u) not in existing_edges:
            neg_edges.append([u, v])
    neg_edges = torch.tensor(neg_edges, dtype=torch.long).t().to(cfg.device)

    data.edge_index_adj = train_edge_index
    edge_index_diff = data.edge_index_diff

    print(f"训练边数: {train_edge_index.shape[1]}, 测试边数: {test_edge_index.shape[1]}")

    # ========== 构建类别平衡采样索引 ==========
    # 原始标签 1~6，未知为0
    y_all = data.y_grade.cpu().numpy()
    # 合并标签：1,2->新1；3->新2；4->新3；5,6->新4
    def merge_labels_four(y):
        y_new = np.zeros_like(y)
        y_new[y == 1] = 1
        y_new[y == 2] = 1
        y_new[y == 3] = 2
        y_new[y == 4] = 3
        y_new[y == 5] = 4
        y_new[y == 6] = 4
        return y_new
    y_merged = merge_labels_four(y_all)
    # 获取每个新类别的节点索引（排除标签0的节点）
    class_indices = defaultdict(list)
    for idx, label in enumerate(y_merged):
        if label > 0:
            class_indices[label].append(idx)
    num_classes = 4
    print(f"类别平衡采样：每个类别每批次采样 {cfg.batch_size_per_class} 个节点")
    for c in range(1, num_classes+1):
        print(f"类别 {c} 节点数: {len(class_indices[c])}")

    # ========== 初始化模型 ==========
    enc_adj = TopoEncoder(static_feat.shape[1], cfg.gcn_hidden, cfg.embed_dim).to(cfg.device)
    enc_diff = TopoEncoder(static_feat.shape[1], cfg.gcn_hidden, cfg.embed_dim).to(cfg.device)
    enc_flow = FlowEncoder(unified_feat.shape[1], cfg.mlp_hidden, cfg.embed_dim).to(cfg.device)
    proj_head = ProjectionHead(cfg.embed_dim, cfg.embed_dim, cfg.embed_dim).to(cfg.device)
    fusion = AdaptiveFusion(cfg.embed_dim, unified_feat.shape[1]).to(cfg.device)

    optimizer = optim.AdamW(
        list(enc_adj.parameters()) + list(enc_diff.parameters()) +
        list(enc_flow.parameters()) + list(proj_head.parameters()) +
        list(fusion.parameters()),
        lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        else:
            return 0.5 * (1 + np.cos(np.pi * (epoch - cfg.warmup_epochs) / (cfg.epochs - cfg.warmup_epochs)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = float('inf')
    print("\n开始训练（类别平衡采样 + 可训练融合）...")
    for epoch in range(1, cfg.epochs + 1):
        enc_adj.train(); enc_diff.train(); enc_flow.train(); proj_head.train(); fusion.train()
        optimizer.zero_grad()

        # 类别平衡采样
        sampled_indices = get_balanced_indices(class_indices, cfg.batch_size_per_class, num_classes)
        batch_indices = torch.tensor(sampled_indices, device=cfg.device)

        # 全图编码（仍然需要全图计算，因为GCN依赖全局结构）
        z_adj_full = enc_adj(static_feat, data.edge_index_adj)
        z_diff_full = enc_diff(static_feat, edge_index_diff)
        z_flow_full = enc_flow(unified_feat)

        # 采样batch
        z_adj = z_adj_full[batch_indices]
        z_diff = z_diff_full[batch_indices]
        z_flow = z_flow_full[batch_indices]

        # 投影
        h_adj = proj_head(z_adj)
        h_diff = proj_head(z_diff)
        h_flow = proj_head(z_flow)

        # 三视图对比损失
        loss_adj_diff = contrastive_loss(h_adj, h_diff, cfg.temperature)
        loss_adj_flow = contrastive_loss(h_adj, h_flow, cfg.temperature)
        loss_diff_flow = contrastive_loss(h_diff, h_flow, cfg.temperature)
        contrast_loss = loss_adj_diff + loss_adj_flow + loss_diff_flow

        # 融合嵌入（使用采样后的嵌入计算融合，但融合模块也可以在全图上运行，这里使用采样后的）
        z_fused, _ = fusion(z_adj, z_diff, z_flow, unified_feat[batch_indices])
        # 一致性损失
        consist_loss = consistency_loss(z_fused, [z_adj, z_diff, z_flow], temperature=cfg.temperature)

        loss = contrast_loss + cfg.fusion_weight * consist_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(enc_adj.parameters()) + list(enc_diff.parameters()) +
            list(enc_flow.parameters()) + list(proj_head.parameters()) +
            list(fusion.parameters()),
            cfg.grad_clip
        )
        optimizer.step()
        scheduler.step()

        if epoch % 50 == 0:
            with torch.no_grad():
                h_adj_norm = F.normalize(h_adj, dim=1)
                h_flow_norm = F.normalize(h_flow, dim=1)
                sim = torch.mm(h_adj_norm, h_flow_norm.t())
                pos_sim = sim.diag().mean().item()
                neg_sim = (sim.sum() - sim.diag().sum()) / (sim.numel() - sim.size(0))
            print(f"Epoch {epoch:03d}, Loss: {loss.item():.4f} (contrast: {contrast_loss.item():.3f}, consist: {consist_loss.item():.3f}), PosSim: {pos_sim:.4f}, NegSim: {neg_sim:.4f}")

        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save({
                'epoch': epoch,
                'enc_adj': enc_adj.state_dict(),
                'enc_diff': enc_diff.state_dict(),
                'enc_flow': enc_flow.state_dict(),
                'proj_head': proj_head.state_dict(),
                'fusion': fusion.state_dict(),
                'loss': best_loss,
            }, os.path.join(cfg.save_dir, 'best_model.pth'))

    print(f"\n训练完成，最佳损失: {best_loss:.4f}")

    # 加载最佳模型，生成全图嵌入（用于下游任务）
    checkpoint = torch.load(os.path.join(cfg.save_dir, 'best_model.pth'))
    enc_adj.load_state_dict(checkpoint['enc_adj'])
    enc_diff.load_state_dict(checkpoint['enc_diff'])
    enc_flow.load_state_dict(checkpoint['enc_flow'])
    fusion.load_state_dict(checkpoint['fusion'])
    enc_adj.eval(); enc_diff.eval(); enc_flow.eval(); fusion.eval()

    with torch.no_grad():
        z_adj_full = enc_adj(static_feat, data.edge_index_adj)
        z_diff_full = enc_diff(static_feat, edge_index_diff)
        z_flow_full = enc_flow(unified_feat)
        z_fused_full, _ = fusion(z_adj_full, z_diff_full, z_flow_full, unified_feat)
        z_fused_np = z_fused_full.cpu().numpy()

    np.save(os.path.join(cfg.save_dir, 'z_fused_balanced.npy'), z_fused_np)
    print(f"嵌入已保存至 {cfg.save_dir}/")

    # 链路预测评估
    auc, ap = evaluate_link_prediction(z_fused_np, test_edge_index.cpu().numpy(), neg_edges.cpu().numpy())
    print(f"链路预测 (平衡采样融合) - AUC: {auc:.4f}, AP: {ap:.4f}")

    return data, z_fused_np

# ==================== 等级分类评估（合并为4类）====================
def evaluate_classification(data, z_comb):
    y_orig = data.y_grade.cpu().numpy()
    mask = y_orig > 0

    # 合并为4类：1,2->1；3->2；4->3；5,6->4
    def merge_to_four(y):
        y_new = np.zeros_like(y)
        y_new[y == 1] = 1
        y_new[y == 2] = 1
        y_new[y == 3] = 2
        y_new[y == 4] = 3
        y_new[y == 5] = 4
        y_new[y == 6] = 4
        return y_new

    y = merge_to_four(y_orig[mask])
    X = z_comb[mask]

    print(f"\n========== 站点等级分类（合并为4类：1=特等+一等，2=二等，3=三等，4=四等+五等）==========")
    print(f"有效样本数: {len(X)}")
    print(f"新等级分布: {np.unique(y, return_counts=True)}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # SVM
    evaluate_with_svm(X_train, X_test, y_train, y_test)
    # XGBoost
    evaluate_with_xgboost(X_train, X_test, y_train, y_test)

    # t-SNE可视化
    print("\n生成 t-SNE 可视化...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    z_2d = tsne.fit_transform(X)
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(z_2d[:, 0], z_2d[:, 1], c=y, cmap='tab10', alpha=0.7)
    plt.colorbar(scatter, label='车站等级（合并4类）')
    plt.title('t-SNE of Station Embeddings (Balanced Sampling + Adaptive Fusion)')
    plt.savefig(os.path.join(cfg.save_dir, 'tsne_grade_4classes.png'), dpi=150)
    plt.close()
    print("t-SNE 图已保存。")

    # 聚类（k=4）
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    ari = adjusted_rand_score(y, cluster_labels)
    nmi = normalized_mutual_info_score(y, cluster_labels)
    print(f"\n聚类 (k=4) vs 合并后等级: ARI={ari:.4f}, NMI={nmi:.4f}")

if __name__ == "__main__":
    data, z_comb = train()
    evaluate_classification(data, z_comb)
    print("\n所有任务完成！")