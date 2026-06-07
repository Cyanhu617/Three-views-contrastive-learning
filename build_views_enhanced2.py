"""
build_views_enhanced_fixed.py

"""

import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from collections import defaultdict
import os
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)

# ==================== 配置 ====================
SERVICE_PATH = "service_cleaned.csv"
OD_PATH = "stationsOD_cleaned.csv"
INFO_PATH = "station_info.xlsx"

OUTPUT_DIR = "./processed_data_2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 时段划分（小时）
TIME_BINS = {
    'morning_peak': (6, 9),   # 早高峰 6-9
    'flat': (9, 17),          # 平峰 9-17
    'evening_peak': (17, 20), # 晚高峰 17-20
    'night': (20, 24)         # 夜间 20-24
}

def parse_time_to_hour(time_str):
    """将时间字符串转换为小时数，支持 "1445" 或 "14:45" 格式"""
    if pd.isna(time_str) or time_str == '' or time_str.strip() == '':
        return np.nan
    time_str = str(time_str).strip()
    # 处理 "14:45" 格式
    if ':' in time_str:
        parts = time_str.split(':')
        if len(parts) >= 2:
            try:
                hour = int(parts[0])
                minute = int(parts[1])
                return hour + minute / 60.0
            except:
                return np.nan
    # 处理 "1445" 格式
    if len(time_str) == 4 and time_str.isdigit():
        try:
            hour = int(time_str[:2])
            minute = int(time_str[2:])
            return hour + minute / 60.0
        except:
            return np.nan
    # 其他情况
    return np.nan

def get_time_slot(hour):
    """根据小时返回时段名称"""
    if np.isnan(hour):
        return 'night'  # 默认归为夜间
    for slot, (start, end) in TIME_BINS.items():
        if start <= hour < end:
            return slot
    # 0-6点归为夜间
    if 0 <= hour < 6:
        return 'night'
    return 'night'

# ==================== 1. 读取并规范数据 ====================
print("读取数据...")
# 读取 service，指定列类型避免混合类型警告
service = pd.read_csv(SERVICE_PATH, dtype={'车次': str, '站名': str, '站序': int})
service['站名'] = service['站名'].str.strip()

# 读取 OD，指定列类型，避免混合类型警告
od = pd.read_csv(OD_PATH, dtype={'出发站': str, '到达站': str, '人数': float, '出发时间': str, '到达时间': str})
# 清理时间列：去除空格，替换空字符串为 NaN
od['出发时间'] = od['出发时间'].astype(str).str.strip()
od['到达时间'] = od['到达时间'].astype(str).str.strip()
od['出发时间'] = od['出发时间'].replace(r'^\s*$', np.nan, regex=True)
od['到达时间'] = od['到达时间'].replace(r'^\s*$', np.nan, regex=True)

# 转换时间为小时
od['dep_hour'] = od['出发时间'].apply(parse_time_to_hour)
od['arr_hour'] = od['到达时间'].apply(parse_time_to_hour)
# 丢弃无效时间记录
od = od.dropna(subset=['dep_hour', 'arr_hour'])
print(f"有效 OD 记录数: {len(od)}")

# 读取站点信息
info = pd.read_excel(INFO_PATH)
info['站点'] = info['站点'].astype(str).str.strip().str.replace('站$', '', regex=True)

# ==================== 2. 构建原始图并计算 PPR 扩散矩阵 ====================
print("构建原始图...")
service = service.sort_values(['车次', '站序'])
nodes = sorted(set(service['站名']))
node2id = {node: i for i, node in enumerate(nodes)}
num_nodes = len(nodes)
print(f"总节点数: {num_nodes}")

# 构建无向边
edges = set()
for train, group in service.groupby('车次'):
    stations = group['站名'].tolist()
    for i in range(len(stations)-1):
        u, v = stations[i], stations[i+1]
        if u > v:
            u, v = v, u
        edges.add((u, v))

# 转换为邻接矩阵（稀疏）
row, col, data_vals = [], [], []
for u, v in edges:
    i, j = node2id[u], node2id[v]
    row.append(i); col.append(j); data_vals.append(1)
    row.append(j); col.append(i); data_vals.append(1)
adj = sp.coo_matrix((data_vals, (row, col)), shape=(num_nodes, num_nodes))

# 归一化邻接矩阵：D^{-1/2} A D^{-1/2}
deg = np.array(adj.sum(axis=1)).flatten()
deg_inv_sqrt = np.power(deg, -0.5, where=deg>0)
deg_inv_sqrt_sparse = sp.diags(deg_inv_sqrt)   # 转换为稀疏对角矩阵
norm_adj = deg_inv_sqrt_sparse @ adj @ deg_inv_sqrt_sparse

# 计算 PPR 矩阵：alpha (I - (1-alpha) norm_adj)^{-1}
alpha = 0.15
I = sp.eye(num_nodes, format='csc')
M = I - (1 - alpha) * norm_adj.tocsc()
print("计算 PPR 扩散矩阵（使用稀疏求解器，可能需要几分钟）...")
# 使用逐列求解（节点数 2481，可接受）
ppr_dense = np.zeros((num_nodes, num_nodes))
for i in range(num_nodes):
    if i % 500 == 0:
        print(f"  计算列 {i}/{num_nodes}")
    e_i = np.zeros(num_nodes)
    e_i[i] = 1.0
    x = spsolve(M, e_i)
    ppr_dense[:, i] = x
ppr_matrix = alpha * ppr_dense

# 稀疏化 PPR：每行保留前 k 个最大元素
k = 50
print(f"稀疏化 PPR 矩阵 (每行保留 top-{k})...")
ppr_sparse = sp.lil_matrix((num_nodes, num_nodes))
for i in range(num_nodes):
    row = ppr_matrix[i, :]
    nonzero_idx = np.where(row != 0)[0]
    nonzero_vals = row[nonzero_idx]
    if len(nonzero_idx) == 0:
        continue
    if len(nonzero_idx) <= k:
        ppr_sparse[i, nonzero_idx] = nonzero_vals
    else:
        sorted_idx = np.argsort(nonzero_vals)[-k:]  # 在 nonzero_vals 中的位置
        selected_cols = nonzero_idx[sorted_idx]
        selected_vals = nonzero_vals[sorted_idx]
        ppr_sparse[i, selected_cols] = selected_vals

# 将 PPR 稀疏矩阵转换为 edge_index
diff_coo = ppr_sparse.tocoo()
edge_index_diff = torch.tensor([diff_coo.row, diff_coo.col], dtype=torch.long)
# 同时保留原始邻接矩阵的边索引（adj_coo 已有）
edge_index_adj = torch.tensor([adj.row, adj.col], dtype=torch.long)

# ==================== 3. 节点初始特征：经纬度 + 度 ====================
degree = torch.tensor(deg, dtype=torch.float)
max_deg = degree.max().item()
deg_norm = degree / max_deg

# 处理经纬度
info['经度'] = pd.to_numeric(info['经度'], errors='coerce')
info['纬度'] = pd.to_numeric(info['纬度'], errors='coerce')
lon_median = info['经度'].median()
lat_median = info['纬度'].median()
info['经度'].fillna(lon_median, inplace=True)
info['纬度'].fillna(lat_median, inplace=True)

lon_min, lon_max = info['经度'].min(), info['经度'].max()
lat_min, lat_max = info['纬度'].min(), info['纬度'].max()
info['lon_norm'] = (info['经度'] - lon_min) / (lon_max - lon_min)
info['lat_norm'] = (info['纬度'] - lat_min) / (lat_max - lat_min)

province_col = '省份'   # 实际列名可能为 '省份' 或 '省'
# city_col = '城市'       # 实际列名可能为 '城市' 或 '市'
region_col = '区域'     # 实际列名可能为 '区域'

# 填充缺失值
info[province_col] = info[province_col].fillna('未知').astype(str)
# info[city_col] = info[city_col].fillna('未知').astype(str)
info[region_col] = info[region_col].fillna('未知').astype(str)

# 对出现次数过少的类别进行合并（避免维度爆炸）
def merge_rare_categories(series, min_freq=5):
    freq = series.value_counts()
    rare = freq[freq < min_freq].index
    series = series.apply(lambda x: '其他' if x in rare else x)
    return series

info[province_col] = merge_rare_categories(info[province_col], min_freq=5)
# info[city_col] = merge_rare_categories(info[city_col], min_freq=5)
info[region_col] = merge_rare_categories(info[region_col], min_freq=5)

# one-hot 编码
province_dummies = pd.get_dummies(info[province_col], prefix='prov')
# city_dummies = pd.get_dummies(info[city_col], prefix='city')
region_dummies = pd.get_dummies(info[region_col], prefix='region')

# 合并 one-hot 特征
info_onehot = pd.concat([province_dummies, region_dummies], axis=1)

# 为每个节点生成特征：先找原始特征，再拼接 one-hot
node_features = []
for i, node in enumerate(nodes):
    row = info[info['站点'] == node]
    if len(row) > 0:
        lon = row['lon_norm'].iloc[0]
        lat = row['lat_norm'].iloc[0]
        # 获取 one-hot 向量
        oh = info_onehot.loc[row.index[0]].values
    else:
        lon = lat = 0.5
        # 未知站点的 one-hot 全为 0（或者使用默认的 '未知' 类别）
        oh = np.zeros(info_onehot.shape[1])
    deg = deg_norm[i].item()
    node_features.append(np.concatenate([[lon, lat, deg], oh]))
x = torch.tensor(np.array(node_features), dtype=torch.float)
print(f"节点特征维度: {x.shape}")

# ==================== 4. 等级标签 ====================
grade_map = {
    '特等站': 1, '一等站': 2, '二等站': 3,
    '三等站': 4, '四等站': 5, '五等站': 6
}
info['grade_code'] = info['等级'].map(grade_map).fillna(0).astype(int)

y_grade = []
for node in nodes:
    row = info[info['站点'] == node]
    if len(row) > 0:
        y_grade.append(row['grade_code'].iloc[0])
    else:
        y_grade.append(0)
y_grade = torch.tensor(y_grade, dtype=torch.long)
print(f"等级标签分布: {torch.bincount(y_grade)}")

# ==================== 5. 流量视图特征：时段客流 ====================
slots = list(TIME_BINS.keys())
outflow = {slot: defaultdict(float) for slot in slots}
inflow = {slot: defaultdict(float) for slot in slots}

valid_stations = set(nodes)
print("统计时段客流...")
for idx, row in od.iterrows():
    dep = row['出发站']
    arr = row['到达站']
    num = row['人数']
    dep_hour = row['dep_hour']
    arr_hour = row['arr_hour']

    if dep in valid_stations:
        dep_slot = get_time_slot(dep_hour)
        outflow[dep_slot][dep] += num
    if arr in valid_stations:
        arr_slot = get_time_slot(arr_hour)
        inflow[arr_slot][arr] += num

# 构建特征向量：每个站点的 [out_morning, in_morning, out_flat, in_flat, out_evening, in_evening, out_night, in_night]
flow_feat = []
for node in nodes:
    vec = []
    for slot in slots:
        vec.append(outflow[slot].get(node, 0))
        vec.append(inflow[slot].get(node, 0))
    flow_feat.append(vec)
flow_feat = np.array(flow_feat, dtype=np.float32)

# 对数变换 + 标准化
flow_feat_log = np.log1p(flow_feat)
scaler = StandardScaler()
flow_feat_scaled = scaler.fit_transform(flow_feat_log)
flow_feat_tensor = torch.tensor(flow_feat_scaled, dtype=torch.float)
print(f"增强后流量特征维度: {flow_feat_tensor.shape}")

# 可选：将流量特征稀疏化（设阈值为第20百分位数）
threshold = np.percentile(flow_feat_scaled, 20)  # 根据数据分布调整
flow_feat_scaled[flow_feat_scaled < threshold] = 0
flow_feat_tensor = torch.tensor(flow_feat_scaled, dtype=torch.float)

# ==================== 6. 保存数据 ====================
data = Data(x=x, edge_index_adj=edge_index_adj, edge_index_diff=edge_index_diff,
            flow_feat=flow_feat_tensor, y_grade=y_grade)

torch.save(data, os.path.join(OUTPUT_DIR, "graph_data_enhanced.pt"))
print(f"已保存增强图数据至 {OUTPUT_DIR}/graph_data_enhanced.pt")

# 保存节点映射
with open(os.path.join(OUTPUT_DIR, "node_mapping.txt"), "w", encoding="utf-8") as f:
    for node, idx in node2id.items():
        f.write(f"{idx}\t{node}\n")
print("节点映射已保存。")