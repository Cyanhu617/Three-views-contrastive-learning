"""
descriptive_stats.py
计算网络节点数、边数、度与流量的 top-10 站点
"""

import pandas as pd
from collections import defaultdict

# 文件路径
SERVICE_PATH = "service_cleaned.csv"
OD_PATH = "stationsOD_cleaned.csv"

# 读取数据
service = pd.read_csv(SERVICE_PATH)
service['站名'] = service['站名'].str.strip()

od = pd.read_csv(OD_PATH)
od['出发站'] = od['出发站'].str.strip()
od['到达站'] = od['到达站'].str.strip()

# 1. 构建无向图（基于列车经停顺序）
edges = set()
for train, group in service.groupby('车次'):
    stations = group['站名'].tolist()
    for i in range(len(stations)-1):
        u, v = stations[i], stations[i+1]
        if u > v:
            u, v = v, u
        edges.add((u, v))

num_nodes = len(set([node for edge in edges for node in edge]))
num_edges = len(edges)

print(f"网络节点数: {num_nodes}")
print(f"网络边数: {num_edges}")

# 2. 计算每个节点的度（基于无向图）
degree = defaultdict(int)
for u, v in edges:
    degree[u] += 1
    degree[v] += 1

# 3. 计算每个节点的总客流量（出发+到达）
flow = defaultdict(float)
for _, row in od.iterrows():
    dep, arr, num = row['出发站'], row['到达站'], row['人数']
    flow[dep] += num
    flow[arr] += num

# 4. 度 top-10
degree_sorted = sorted(degree.items(), key=lambda x: x[1], reverse=True)
print("\n度排名前10的站点：")
for i, (station, deg) in enumerate(degree_sorted[:10], 1):
    print(f"{i}. {station}: {deg}")

# 5. 流量 top-10
flow_sorted = sorted(flow.items(), key=lambda x: x[1], reverse=True)
print("\n客流量排名前10的站点：")
for i, (station, f) in enumerate(flow_sorted[:10], 1):
    print(f"{i}. {station}: {f:.0f}")

# 可选：保存为表格
stats_df = pd.DataFrame({
    '站点': [s for s, _ in degree_sorted[:10]],
    '度': [d for _, d in degree_sorted[:10]],
    '总客流量': [flow[s] for s, _ in degree_sorted[:10]]
})
stats_df.to_csv('top10_degree_flow.csv', index=False, encoding='utf-8-sig')
print("\n统计结果已保存至 top10_degree_flow.csv")