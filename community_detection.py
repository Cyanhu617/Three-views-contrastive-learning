import numpy as np
import pandas as pd
import torch
import networkx as nx
import os
import community as community_louvain
import matplotlib.pyplot as plt
from sklearn.neighbors import kneighbors_graph
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import seaborn as sns
# ==============================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'SimHei' # 选择一个支持中文的字体
sns.set_palette("Set2")
COLORS = sns.color_palette("Set2", 8)
# 配置
# ==============================
EMBED_PATH = "./checkpoints_balanced_fusion/z_fused_balanced.npy"
GRAPH_PATH = "./processed_data_2/graph_data_enhanced.pt"
INFO_PATH = "station_info.xlsx"
K = 30   # kNN邻居数

# ==============================
# 读取数据
# ==============================
print("=" * 50)
print("Loading embeddings...")
z = np.load(EMBED_PATH)
data = torch.load(GRAPH_PATH, weights_only=False)
info = pd.read_excel(INFO_PATH)
print(f"Embedding Shape: {z.shape}")

# ==============================
# 构建 kNN 图
# ==============================
print("=" * 50)
print("Building kNN graph...")
A = kneighbors_graph(z, n_neighbors=K, mode='connectivity', include_self=False)
G = nx.from_scipy_sparse_array(A)
print(f"Nodes: {G.number_of_nodes()}")
print(f"Edges: {G.number_of_edges()}")

# ==============================
# Louvain 社区发现
# ==============================
print("=" * 50)
print("Running Louvain community detection...")
partition = community_louvain.best_partition(G, resolution=1.0, random_state=42)
communities = np.array([partition[i] for i in range(len(partition))])
num_communities = len(np.unique(communities))
print(f"Detected Communities: {num_communities}")

# 模块度
modularity = community_louvain.modularity(partition, G)
print(f"Modularity: {modularity:.4f}")

# 社区规模
print("=" * 50)
print("Community Sizes")
for c in np.unique(communities):
    size = np.sum(communities == c)
    print(f"Community {c}: {size} stations")

# Silhouette Score
sil_score = silhouette_score(z, communities)
print("=" * 50)
print(f"Silhouette Score: {sil_score:.4f}")

# ==============================
# t-SNE 可视化（可选，不修改）
# ==============================
print("=" * 50)
print("Running t-SNE visualization...")
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
z_2d = tsne.fit_transform(z)
plt.figure(figsize=(12, 10))
scatter = plt.scatter(z_2d[:, 0], z_2d[:, 1], c=communities, cmap='tab20', s=15)
plt.colorbar(scatter)
plt.title("HSR Community Detection (t-SNE + Louvain)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.show()

# ==============================
# 地理空间可视化（突出特等站）
# ==============================
print("=" * 50)
print("Plotting geographic communities with special stations highlighted...")

# 清洗站名
info['站点'] = info['站点'].astype(str).str.strip().str.replace('站$', '', regex=True)
# 判断是否为特等站（等级列可能叫“等级”，值为“特等站”）
# 如果列名不同，请修改此处
if '等级' in info.columns:
    info['is_special'] = info['等级'].astype(str).str.strip() == '特等站'
else:
    # 如果没有等级列，则无法标记特等站，这里统一设为 False
    print("Warning: '等级' column not found, cannot mark special stations.")
    info['is_special'] = False

# 构建节点映射（从站名到索引）
# 注意：这里假设 embeddings 的顺序与 info 中站名的顺序一致。
# 更稳妥的方式是从图数据中读取 node_mapping.txt，但这里保持与原代码一致。
nodes = sorted(set(info['站点']))
node2id = {node: i for i, node in enumerate(nodes)}

# 收集地理信息及社区标签
geo_data = []
for station in nodes:
    row = info[info['站点'] == station]
    if len(row) == 0:
        continue
    idx = node2id[station]
    if idx >= len(communities):
        continue
    lon = row['经度'].iloc[0]
    lat = row['纬度'].iloc[0]
    comm = communities[idx]
    is_special = row['is_special'].iloc[0] if 'is_special' in row else False
    geo_data.append([station, lon, lat, comm, is_special])

geo_df = pd.DataFrame(geo_data, columns=['station', 'lon', 'lat', 'community', 'is_special'])

# 保存结果（包含等级标记）
geo_df.to_csv("community_results_with_special.csv", index=False, encoding='utf-8-sig')

# 绘制地图，普通站用圆点，特等站用更大的点 + 黑色边框
plt.figure(figsize=(14, 10))

# 普通站
normal = geo_df[~geo_df['is_special']]
plt.scatter(normal['lon'], normal['lat'],
            c=normal['community'], cmap='tab20',
            s=20, alpha=0.7, edgecolors='none')

# 特等站
special = geo_df[geo_df['is_special']]
sc = plt.scatter(special['lon'], special['lat'],
                 c=special['community'], cmap='tab20',
                 s=100, edgecolors='black', linewidth=1.5,
                 label='特等站')

# 颜色条（代表社区）
cbar = plt.colorbar(sc, ax=plt.gca())
cbar.set_label('Community ID')

plt.title("Geographic Community Structure of HSR Network\n(Special stations: larger black circles)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.grid(True, alpha=0.3)

# 添加图例（手动构造）
from matplotlib.lines import Line2D
legend_elements = [Line2D([0], [0], marker='o', color='w', label='普通站',
                          markerfacecolor='gray', markersize=8),
                   Line2D([0], [0], marker='o', color='w', label='特等站',
                          markerfacecolor='gray', markersize=12, markeredgecolor='black')]
plt.legend(handles=legend_elements, loc='best')

plt.show()

print("=" * 50)
print("Community detection completed.")
print("Saved: community_results_with_special.csv")

# ==============================
# 社区与站点等级交叉统计
# ==============================

print("=" * 50)
print("Community vs. Station Grade Cross Analysis")

# 等级映射
grade_map = {
    '特等站': 1,
    '一等站': 2,
    '二等站': 3,
    '三等站': 4,
    '四等站': 5,
    '五等站': 6
}

# 获取每个站点的等级
info['grade_code'] = info['等级'].map(grade_map).fillna(0).astype(int)

# 构建站名->等级字典（注意站名清洗）
info['站点_clean'] = info['站点'].astype(str).str.strip().str.replace('站$', '', regex=True)
station_to_grade = dict(zip(info['站点_clean'], info['grade_code']))

# 将等级信息加入到 geo_df 中
geo_df['grade'] = geo_df['station'].map(station_to_grade).fillna(0).astype(int)

# 只保留有等级的站点（等级 > 0）
grade_df = geo_df[geo_df['grade'] > 0]

# 交叉表：社区 vs 等级
cross_tab = pd.crosstab(grade_df['community'], grade_df['grade'])
print("\nCross-tabulation (Community vs Grade):")
print(cross_tab)

# 每个社区的主要等级（众数）
major_grade = grade_df.groupby('community')['grade'].agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else 0)
print("\nMajor grade in each community:")
for comm, g in major_grade.items():
    grade_name = [k for k, v in grade_map.items() if v == g][0] if g != 0 else 'Unknown'
    print(f"Community {comm}: Grade {g} ({grade_name})")

# 每个社区内各等级的比例（归一化）
cross_tab_norm = cross_tab.div(cross_tab.sum(axis=1), axis=0)
print("\nNormalized cross-tab (proportion within community):")
print(cross_tab_norm)

# 可视化1：热力图
plt.figure(figsize=(10, 6))
sns.heatmap(cross_tab, annot=True, fmt='d', cmap='YlOrRd', linewidths=0.5)
plt.title('Community vs Station Grade (Counts)')
plt.xlabel('Grade')
plt.ylabel('Community ID')
plt.tight_layout()
plt.show()

# 可视化2：堆叠柱状图（每个社区的等级构成）
cross_tab_norm.plot(kind='bar', stacked=True, figsize=(12, 6), colormap='viridis')
plt.title('Community Grade Composition (Proportion)')
plt.xlabel('Community ID')
plt.ylabel('Proportion')
plt.legend(title='Grade', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# 可选：列出每个社区包含的站点及等级（便于详细查看）
for comm in sorted(grade_df['community'].unique()):
    comm_stations = grade_df[grade_df['community'] == comm][['station', 'grade']]
    print(f"\nCommunity {comm} stations (with grades):")
    print(comm_stations.to_string(index=False))

# ==============================
# 社区特征分析：度、客流、接近中心性
# ==============================

print("\n" + "=" * 50)
print("Community Feature Analysis")

# 1. 加载必要的原始数据
if 'data_full' not in dir():
    data_full = torch.load(GRAPH_PATH, weights_only=False)

# 原始全量邻接边（未划分训练/测试）
edge_full = data_full.edge_index_adj.cpu().numpy()  # shape [2, E]

# 节点总数
N = data_full.x.shape[0]
print(f"Total nodes: {N}")

# 2. 计算度（无向图，edge_index 存储了双向边，每条无向边出现两次）
degrees = np.bincount(edge_full[0], minlength=N) + np.bincount(edge_full[1], minlength=N)
degrees = degrees // 2   # 除以2得到实际度数
degrees = degrees.astype(int)

# 3. 构建站名到节点id的映射
# 从之前保存的 node_mapping.txt 读取
map_path = "./processed_data_2/node_mapping.txt"
if not os.path.exists(map_path):
    raise FileNotFoundError(f"Missing node mapping file: {map_path}")
node2id = {}
with open(map_path, "r", encoding="utf-8") as f:
    for line in f:
        idx, name = line.strip().split('\t')
        node2id[name] = int(idx)
nodes = sorted(node2id.keys())
assert len(nodes) == N, "Node mapping length mismatch"

# 4. 计算总客流（出发+到达）
od_df = pd.read_csv("stationsOD_cleaned.csv", low_memory=False)
total_flow = np.zeros(N)
for _, row in od_df.iterrows():
    dep, arr = row['出发站'], row['到达站']
    num = row['人数']
    if dep in node2id:
        total_flow[node2id[dep]] += num
    if arr in node2id:
        total_flow[node2id[arr]] += num

# 5. 计算接近中心性
print("Building full graph for closeness centrality...")
G_full = nx.Graph()
for i in range(edge_full.shape[1]):
    u, v = edge_full[0, i], edge_full[1, i]
    G_full.add_edge(u, v)

print("Computing closeness centrality (may take ~10 seconds)...")
closeness_dict = nx.closeness_centrality(G_full)
closeness = np.array([closeness_dict.get(i, 0) for i in range(N)])

# 6. 社区标签（假设 communities 已经存在，且长度等于 N）
# 如果还没有 communities，需要先运行 Louvain
if 'communities' not in dir():
    # 使用之前构建的 kNN 图 G 进行 Louvain
    # 注意：这里应该使用你之前构建的 G（基于嵌入的 kNN 图）
    partition = community_louvain.best_partition(G, resolution=1.0, random_state=42)
    communities = np.array([partition[i] for i in range(N)])

# 创建分析 DataFrame
df_analysis = pd.DataFrame({
    'node_id': np.arange(N),
    'community': communities,
    'degree': degrees,
    'total_flow': total_flow,
    'closeness': closeness
})

# 7. 分组统计
stats = df_analysis.groupby('community')[['degree', 'total_flow', 'closeness']].agg(['mean', 'std', 'count'])
print("\nCommunity Statistics:")
print(stats)

# 8. 箱线图可视化
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
df_analysis.boxplot(column='degree', by='community', ax=axes[0])
axes[0].set_title('Degree by Community')
axes[0].set_xlabel('Community')
axes[0].set_ylabel('Degree')

df_analysis.boxplot(column='total_flow', by='community', ax=axes[1])
axes[1].set_title('Total Flow by Community')
axes[1].set_xlabel('Community')
axes[1].set_ylabel('Total Flow')

df_analysis.boxplot(column='closeness', by='community', ax=axes[2])
axes[2].set_title('Closeness Centrality by Community')
axes[2].set_xlabel('Community')
axes[2].set_ylabel('Closeness')

plt.suptitle('')
plt.tight_layout()
plt.show()

# 9. 显著性检验
from scipy.stats import kruskal

communities_list = sorted(df_analysis['community'].unique())
def kruskal_test(metric_name):
    groups = [df_analysis[df_analysis['community'] == c][metric_name].values for c in communities_list]
    stat, p = kruskal(*groups)
    return stat, p

print("\nKruskal-Wallis H-test for differences among communities:")
for metric in ['degree', 'total_flow', 'closeness']:
    stat, p = kruskal_test(metric)
    print(f"{metric:12s}: H = {stat:.4f}, p = {p:.6e}")

# 10. 平均度 vs 平均客流散点图
plt.figure(figsize=(8,6))
for c in communities_list:
    sub = df_analysis[df_analysis['community'] == c]
    plt.scatter(sub['degree'].mean(), sub['total_flow'].mean(), s=100, label=f'Comm {c}')
plt.xlabel('Average Degree')
plt.ylabel('Average Total Flow')
plt.title('Community Characteristics: Degree vs Flow')
plt.legend(bbox_to_anchor=(1.05, 1))
plt.grid(True)
plt.tight_layout()
plt.show()