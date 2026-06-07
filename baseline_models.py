"""
baseline_models_fixed.py
训练并保存基线模型的节点嵌入，用于后续下游任务评估。
支持 MLP, GCN, GAT, GPRGNN, DeepWalk。
输入特征：静态特征（经度+纬度+度）与客流特征（8维时段客流）拼接后的统一特征。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.utils import add_remaining_self_loops, to_networkx
import numpy as np
import os
import random
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from gensim.models import Word2Vec

# ==================== 配置 ====================
class Config:
    data_path = "./processed_data_2/graph_data_enhanced.pt"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hidden_dim = 128
    output_dim = 64           # 最终嵌入维度（节点嵌入的维度）
    num_classes = 6           # 原始等级1-6（分类时用）
    lr = 1e-3
    weight_decay = 5e-4
    epochs = 500
    patience = 50
    random_seed = 42
    # GPRGNN 参数
    gpr_alpha = 0.1
    gpr_K = 10
    gpr_init = 'PPR'
    # 保存路径
    save_dir = "./baseline_embeddings"
    os.makedirs(save_dir, exist_ok=True)

cfg = Config()
torch.manual_seed(cfg.random_seed)
np.random.seed(cfg.random_seed)
random.seed(cfg.random_seed)

# ==================== 数据加载与划分 ====================
def load_data():
    data = torch.load(cfg.data_path, weights_only=False)
    static_feat = data.x                # [N, 3] 经度、纬度、度
    flow_feat = data.flow_feat          # [N, 8] 时段客流特征
    # 拼接静态特征和客流特征
    unified_feat = torch.cat([static_feat, flow_feat], dim=1)  # [N, 11]
    labels = data.y_grade.numpy()
    edge_index = data.edge_index_adj
    print(f"Static feature dimension: {static_feat.shape[1]}, Flow feature dimension: {flow_feat.shape[1]}")
    print(f"Unified feature dimension: {unified_feat.shape[1]}, Nodes: {unified_feat.shape[0]}")
    return unified_feat, labels, edge_index

def split_nodes(labels, train_ratio=0.48, val_ratio=0.32):
    mask = labels > 0
    indices = np.arange(len(labels))
    labeled_indices = indices[mask]
    y = labels[mask]
    n = len(labeled_indices)
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        labeled_indices, y, test_size=(val_size + n - train_size - val_size),
        stratify=y, random_state=cfg.random_seed
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=n - train_size - val_size, stratify=y_temp,
        random_state=cfg.random_seed
    )
    return train_idx, val_idx, test_idx

# ==================== 模型定义 ====================
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index)
        return x

class GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=4):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, concat=True)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# ==================== GPR_prop 层与 GPRGNN ====================
class GPR_prop(torch.nn.Module):
    def __init__(self, K, alpha, Init, **kwargs):
        super().__init__()
        self.K = K
        self.alpha = alpha
        self.Init = Init
        self.temp = nn.Parameter(torch.ones(self.K+1), requires_grad=True)

    def reset_parameters(self):
        for k in range(self.K+1):
            if self.Init == 'SGC':
                self.temp.data[k] = 1.0 / (self.K+1)
            elif self.Init == 'PPR':
                self.temp.data[k] = self.alpha * (1-self.alpha)**k
            elif self.Init == 'NPPR':
                self.temp.data[k] = self.alpha * (1-self.alpha)**k
            elif self.Init == 'Random':
                self.temp.data[k] = torch.rand(1, requires_grad=False).item()
            else:
                raise ValueError
        self.temp = nn.Parameter(F.softmax(self.temp, dim=0), requires_grad=True)

    def forward(self, x, edge_index):
        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.size(0))
        hidden = [x]
        for k in range(self.K):
            x = self.propagate(edge_index, x=x)
            hidden.append(x)
        out = torch.stack([self.temp[k]*hidden[k] for k in range(self.K+1)], dim=0).sum(dim=0)
        return out

    def propagate(self, edge_index, x):
        row, col = edge_index
        deg = torch.bincount(row, minlength=x.size(0))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        out = torch.zeros_like(x)
        out = out.index_add(0, row, x[col] * norm.view(-1, 1))
        return out

class GPRGNN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, K=10, alpha=0.1, Init='PPR'):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.prop = GPR_prop(K, alpha, Init)

    def forward(self, x, edge_index):
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.lin2(x)
        x = self.prop(x, edge_index)
        return x

# ==================== DeepWalk 实现 ====================
def deepwalk_embedding(edge_index, walk_length=80, num_walks=10, embed_dim=128):
    num_nodes = edge_index.max().item() + 1
    # 构建图
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    for i in range(edge_index.shape[1]):
        u, v = edge_index[0, i].item(), edge_index[1, i].item()
        G.add_edge(u, v)
    nodes = list(G.nodes())
    walks = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walk = [node]
            for _ in range(walk_length - 1):
                neighbors = list(G.neighbors(walk[-1]))
                if not neighbors:
                    break
                walk.append(random.choice(neighbors))
            walks.append([str(w) for w in walk])
    model = Word2Vec(sentences=walks, vector_size=embed_dim, window=10, min_count=0, sg=1, workers=4)
    emb = np.zeros((num_nodes, embed_dim))
    for i, node in enumerate(nodes):
        emb[i] = model.wv[str(node)]
    return emb

# ==================== 通用训练和评估函数（返回最佳模型及嵌入）====================
def train_model(model, x, edge_index, train_idx, val_idx, y):
    model = model.to(cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_val_acc = 0
    best_state = None
    wait = 0
    for epoch in range(1, cfg.epochs+1):
        model.train()
        optimizer.zero_grad()
        if isinstance(model, (GCN, GAT, GPRGNN)):
            out = model(x, edge_index)
        else:
            out = model(x)
        loss = F.cross_entropy(out[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            if isinstance(model, (GCN, GAT, GPRGNN)):
                out = model(x, edge_index)
            else:
                out = model(x)
            pred = out.argmax(dim=1)
            val_acc = (pred[val_idx] == y[val_idx]).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    # 生成节点嵌入（模型输出的特征，即分类前的最后一层）
    model.eval()
    with torch.no_grad():
        if isinstance(model, (GCN, GAT, GPRGNN)):
            emb = model(x, edge_index).cpu().numpy()
        else:
            emb = model(x).cpu().numpy()
    return model, best_val_acc, emb

# ==================== 主流程 ====================
def main():
    print("=" * 50)
    print("Loading data...")
    x, y, edge_index = load_data()   # x 已经是拼接后的 unified_feat
    in_dim = x.shape[1]
    num_nodes = x.shape[0]
    print(f"Nodes: {num_nodes}, Features: {in_dim}")
    train_idx, val_idx, test_idx = split_nodes(y)
    x_tensor = x.to(cfg.device)
    edge_index_tensor = edge_index.to(cfg.device)
    y_tensor = torch.tensor(y, dtype=torch.long).to(cfg.device)
    y_mapped = y_tensor.clone()
    y_mapped[y_mapped > 0] = y_mapped[y_mapped > 0] - 1  # 1->0, ..., 6->5

    # 模型列表
    models = {
        "MLP": MLP(in_dim, cfg.hidden_dim, cfg.num_classes),
        "GCN": GCN(in_dim, cfg.hidden_dim, cfg.num_classes),
        "GAT": GAT(in_dim, cfg.hidden_dim, cfg.num_classes),
        "GPRGNN": GPRGNN(in_dim, cfg.hidden_dim, cfg.num_classes, K=cfg.gpr_K, alpha=cfg.gpr_alpha, Init=cfg.gpr_init)
    }

    for name, model in models.items():
        print("=" * 50)
        print(f"Training {name}...")
        trained_model, best_val, emb = train_model(model, x_tensor, edge_index_tensor, train_idx, val_idx, y_mapped)
        print(f"Best validation accuracy: {best_val:.4f}")
        # 保存嵌入
        save_path = os.path.join(cfg.save_dir, f"{name.lower()}_emb.npy")
        np.save(save_path, emb)
        print(f"Saved embedding to {save_path}, shape: {emb.shape}")

    # DeepWalk 单独处理
    print("=" * 50)
    print("Generating DeepWalk embeddings...")
    dw_emb = deepwalk_embedding(edge_index, walk_length=80, num_walks=10, embed_dim=cfg.output_dim)
    # DeepWalk 嵌入的节点顺序与原始索引一致（0..N-1）
    # 如果节点数一致，直接保存
    if dw_emb.shape[0] == num_nodes:
        save_path = os.path.join(cfg.save_dir, "deepwalk_emb.npy")
        np.save(save_path, dw_emb)
        print(f"Saved DeepWalk embedding to {save_path}, shape: {dw_emb.shape}")
    else:
        print(f"DeepWalk embedding shape mismatch: {dw_emb.shape[0]} vs {num_nodes}, not saved.")

    print("\nAll embeddings saved successfully.")

if __name__ == "__main__":
    main()