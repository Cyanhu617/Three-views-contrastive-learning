"""
prepare_gephi_data.py
生成用于 Gephi 可视化的节点和边数据（边权重为客流量）
"""

import pandas as pd
import numpy as np
from collections import defaultdict

# 文件路径
SERVICE_PATH = "service_cleaned.csv"
OD_PATH = "stationsOD_cleaned.csv"
INFO_PATH = "station_info.xlsx"

# 输出文件
NODE_CSV = "gephi_nodes.csv"
EDGE_CSV = "gephi_edges.csv"
MISSING_COORD_FILE = "missing_coordinates.txt"

# 读取数据
service = pd.read_csv(SERVICE_PATH)
service['站名'] = service['站名'].str.strip()

od = pd.read_csv(OD_PATH)
od['出发站'] = od['出发站'].str.strip()
od['到达站'] = od['到达站'].str.strip()

info = pd.read_excel(INFO_PATH)
info['站点'] = info['站点'].str.strip().str.replace('站$', '', regex=True)
info['经度'] = pd.to_numeric(info['经度'], errors='coerce')
info['纬度'] = pd.to_numeric(info['纬度'], errors='coerce')

# 1. 构建无向图，计算节点度（根据服务网络，而不是客流）
edges_for_degree = set()
for train, group in service.groupby('车次'):
    stations = group['站名'].tolist()
    for i in range(len(stations)-1):
        u, v = stations[i], stations[i+1]
        if u > v:
            u, v = v, u
        edges_for_degree.add((u, v))

degree = defaultdict(int)
for u, v in edges_for_degree:
    degree[u] += 1
    degree[v] += 1

# 2. 统计每对站点之间的总客流量（作为边权重）
flow_between = defaultdict(float)
for _, row in od.iterrows():
    u, v = row['出发站'], row['到达站']
    if u > v:
        u, v = v, u
    flow_between[(u, v)] += row['人数']

# 3. 获取所有站点（服务网络中的站点）
all_stations = set(degree.keys())

# 4. 统计每个站点的总流量（出发+到达），用于节点属性
flow = defaultdict(float)
for (u, v), w in flow_between.items():
    flow[u] += w
    flow[v] += w
# 为没有客流记录的站点设置0.1
for s in all_stations:
    if flow[s] == 0:
        flow[s] = 0.1

# 5. 获取经纬度，并记录缺失的站点
coord = {}
missing = []
for s in all_stations:
    row = info[info['站点'] == s]
    if len(row) > 0 and not pd.isna(row['经度'].iloc[0]) and not pd.isna(row['纬度'].iloc[0]):
        coord[s] = (row['经度'].iloc[0], row['纬度'].iloc[0])
    else:
        missing.append(s)
        coord[s] = (0.0, 0.0)

# 6. 输出节点CSV
nodes_df = pd.DataFrame([
    {
        'Id': s,
        'Label': s,
        'Degree': degree[s],
        'Latitude': coord[s][1],
        'Longitude': coord[s][0],
        'Flow': flow[s]
    }
    for s in all_stations
])
nodes_df.to_csv(NODE_CSV, index=False, encoding='utf-8-sig')
print(f"节点表已保存至 {NODE_CSV}，共 {len(nodes_df)} 个节点")

# 7. 输出边CSV（只输出有客流量的边）
edges_df = pd.DataFrame([
    {'Source': u, 'Target': v, 'Weight': w}
    for (u, v), w in flow_between.items()
    if w > 0
])
edges_df.to_csv(EDGE_CSV, index=False, encoding='utf-8-sig')
print(f"边表已保存至 {EDGE_CSV}，共 {len(edges_df)} 条边")

# 8. 输出缺失经纬度的站点列表
if missing:
    with open(MISSING_COORD_FILE, 'w', encoding='utf-8') as f:
        f.write("以下站点在 station_info.xlsx 中缺失经纬度信息：\n")
        for s in missing:
            f.write(s + "\n")
    print(f"缺失经纬度的站点列表已保存至 {MISSING_COORD_FILE}，共 {len(missing)} 个站点")
else:
    print("所有站点均匹配到经纬度。")