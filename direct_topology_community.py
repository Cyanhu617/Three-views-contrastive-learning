"""
direct_topology_community.py
直接基于原始高铁网络拓扑（邻接矩阵）进行 Louvain 社区发现
"""
import os
import numpy as np
import pandas as pd
import torch
import networkx as nx
import community as community_louvain
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from collections import Counter

# ==============================
# 配置
# ==============================
GRAPH_PATH = "./processed_data_2/graph_data_enhanced.pt"
INFO_PATH = "station_info.xlsx"
OUTPUT_DIR = "./topology_community_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# 1. 加载数据
# ==============================
print("=" * 50)
print("Loading graph data...")
data = torch.load(GRAPH_PATH, weights_only=False)
edge_index = data.edge_index_adj.cpu().numpy()  # [2, E]
N = data.x.shape[0]

# 加载站点信息
info = pd.read_excel(INFO_PATH)
info['站点'] = info['站点'].astype(str).str.strip().str.replace('站$', '', regex=True)

# 读取节点映射（假设已有）
map_path = "./processed_data_2/node_mapping.txt"
if os.path.exists(map_path):
    node2id = {}
    with open(map_path, "r", encoding="utf-8") as f:
        for line in f:
            idx, name = line.strip().split('\t')
            node2id[name] = int(idx)
    nodes = sorted(node2id.keys())
else:
    # 如果没有映射文件，从 edge_index 中提取唯一站名（需要 service 表）
    print("Warning: node_mapping.txt not found. Using node indices only.")
    nodes = [str(i) for i in range(N)]
    node2id = {str(i): i for i in range(N)}

# ==============================
# 2. 构建原始拓扑无向图
# ==============================
print("Building original topology graph...")
G_topo = nx.Graph()
for i in range(edge_index.shape[1]):
    u, v = edge_index[0, i], edge_index[1, i]
    G_topo.add_edge(u, v)

print(f"Nodes: {G_topo.number_of_nodes()}, Edges: {G_topo.number_of_edges()}")

# ==============================
# 3. Louvain 社区发现
# ==============================
print("Running Louvain on original topology...")
partition_topo = community_louvain.best_partition(G_topo, resolution=1.0, random_state=42)
communities_topo = np.array([partition_topo[i] for i in range(N)])
num_comm_topo = len(np.unique(communities_topo))
modularity_topo = community_louvain.modularity(partition_topo, G_topo)

print(f"Detected communities: {num_comm_topo}")
print(f"Modularity: {modularity_topo:.4f}")

# 社区规模统计
comm_sizes = Counter(communities_topo)
print("Community sizes:")
for c, size in sorted(comm_sizes.items()):
    print(f"  Community {c}: {size} stations")

# ==============================
# 4. 与站点等级交叉统计
# ==============================
# 等级映射
grade_map = {
    '特等站': 1, '一等站': 2, '二等站': 3,
    '三等站': 4, '四等站': 5, '五等站': 6
}
info['grade_code'] = info['等级'].map(grade_map).fillna(0).astype(int)
station_to_grade = dict(zip(info['站点'], info['grade_code']))

# 构建等级数组（按节点顺序）
grades = np.zeros(N, dtype=int)
for station, idx in node2id.items():
    if station in station_to_grade:
        grades[idx] = station_to_grade[station]

# 只考虑有等级的节点
valid = grades > 0
grades_valid = grades[valid]
comm_valid = communities_topo[valid]

cross_tab = pd.crosstab(comm_valid, grades_valid)
print("\nCross-tabulation (Community vs Grade):")
print(cross_tab)

# 每个社区的主要等级
major_grade = {}
for c in np.unique(comm_valid):
    comm_grades = grades_valid[comm_valid == c]
    if len(comm_grades) > 0:
        major = Counter(comm_grades).most_common(1)[0][0]
        major_grade[c] = major
print("\nMajor grade per community:")
for c, g in sorted(major_grade.items()):
    grade_name = [k for k, v in grade_map.items() if v == g][0]
    print(f"Comm {c}: Grade {g} ({grade_name})")

# ==============================
# 5. 与地理分布的关系（可选）
# ==============================
# 此处可以绘制地理分布图，类似你之前的方法，但颜色换成 topology communities
# 快速展示

geo_data = []
for station, idx in node2id.items():
    row = info[info['站点'] == station]
    if len(row) == 0 or idx >= len(communities_topo):
        continue
    lon = row['经度'].iloc[0]
    lat = row['纬度'].iloc[0]
    comm = communities_topo[idx]
    geo_data.append([lon, lat, comm])
geo_df = pd.DataFrame(geo_data, columns=['lon', 'lat', 'community'])

plt.figure(figsize=(14, 10))
scatter = plt.scatter(geo_df['lon'], geo_df['lat'], c=geo_df['community'], cmap='tab20', s=20, alpha=0.7)
plt.colorbar(scatter)
plt.title("Geographic Distribution of Topology-based Communities")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, "topology_communities_geo.png"), dpi=150)
plt.close()
print("Geographic map saved.")

# ==============================
# 6. 保存结果
# ==============================
# 保存社区标签到文件
np.save(os.path.join(OUTPUT_DIR, "topology_communities.npy"), communities_topo)
with open(os.path.join(OUTPUT_DIR, "topology_community_summary.txt"), "w") as f:
    f.write(f"Number of communities: {num_comm_topo}\n")
    f.write(f"Modularity: {modularity_topo:.4f}\n")
    f.write("\nMajor grade per community:\n")
    for c, g in sorted(major_grade.items()):
        f.write(f"Comm {c}: Grade {g}\n")
    f.write("\nCross-tabulation:\n")
    f.write(cross_tab.to_string())

print("\nResults saved to:", OUTPUT_DIR)
print("=" * 50)