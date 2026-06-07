"""
descriptive_stats_visualization.py
对高铁网络数据进行描述性统计和可视化（无地理分布）
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import os

# ==================== 配置 ====================
SERVICE_PATH = "service_cleaned.csv"
OD_PATH = "stationsOD_cleaned.csv"
INFO_PATH = "station_info.xlsx"

OUTPUT_DIR = "./stats_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置全局绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'SimHei' # 选择一个支持中文的字体
sns.set_palette("Set2")
COLORS = sns.color_palette("Set2", 8)

# ==================== 1. 读取数据 ====================
print("读取数据...")
service = pd.read_csv(SERVICE_PATH)
service['站名'] = service['站名'].str.strip()

od = pd.read_csv(OD_PATH)
od['出发站'] = od['出发站'].str.strip()
od['到达站'] = od['到达站'].str.strip()

info = pd.read_excel(INFO_PATH)
info['站点'] = info['站点'].str.strip().str.replace('站$', '', regex=True)

# ==================== 2. 基础统计 ====================
print("\n===== 基础统计 =====")
# 站点总数
total_stations = service['站名'].nunique()
print(f"站点总数: {total_stations}")

# 车次总数
total_trains = service['车次'].nunique()
print(f"车次总数: {total_trains}")

# 构建边（无向）
edges = set()
for train, group in service.groupby('车次'):
    stations = group.sort_values('站序')['站名'].tolist()
    for i in range(len(stations)-1):
        u, v = stations[i], stations[i+1]
        if u > v:
            u, v = v, u
        edges.add((u, v))
total_edges = len(edges)
print(f"无向边总数: {total_edges}")

# 客流统计
total_passengers = od['人数'].sum()
print(f"单日总客流: {total_passengers:,.0f} 人次")
avg_passengers_per_od = od['人数'].mean()
print(f"OD对平均客流: {avg_passengers_per_od:.2f} 人次")

# ==================== 3. 站点度分布 ====================
degree = defaultdict(int)
for u, v in edges:
    degree[u] += 1
    degree[v] += 1
degrees = list(degree.values())

plt.figure(figsize=(8, 5))
sns.histplot(degrees, bins=30, color=COLORS[0], edgecolor='black', alpha=0.7)
plt.xlabel('节点度 (连接的站点数)')
plt.ylabel('频数')
plt.title('站点度分布')
plt.axvline(np.mean(degrees), color='red', linestyle='--', label=f'均值: {np.mean(degrees):.1f}')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'degree_distribution.png'), dpi=150)
plt.close()
print("已保存: degree_distribution.png")

# ==================== 4. 客流分布（考虑对数变换）====================
od_flow = od['人数'].values
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.histplot(od_flow, bins=50, color=COLORS[1], edgecolor='black', alpha=0.7)
plt.xlabel('OD客流（人次）')
plt.ylabel('频数')
plt.title('OD客流原始分布')

plt.subplot(1, 2, 2)
sns.histplot(np.log1p(od_flow), bins=50, color=COLORS[1], edgecolor='black', alpha=0.7)
plt.xlabel('log(OD客流+1)')
plt.ylabel('频数')
plt.title('OD客流对数变换后分布')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'od_flow_distribution.png'), dpi=150)
plt.close()
print("已保存: od_flow_distribution.png")

# ==================== 5. 站点等级分布（过滤未知等级）====================
grade_map = {'特等站': 1, '一等站': 2, '二等站': 3, '三等站': 4, '四等站': 5, '五等站': 6}
info['等级码'] = info['等级'].map(grade_map)
# 合并等级标签到站点
station_grade = {}
for _, row in info.iterrows():
    station_grade[row['站点']] = row['等级码']
# 为每个站点分配等级，未知为0
grades = []
for station in degree.keys():
    g = station_grade.get(station, 0)
    grades.append(g)
# 过滤掉未知等级
grade_counts = pd.Series(grades).value_counts().sort_index()
grade_counts = grade_counts[grade_counts.index > 0]  # 去掉0
grade_labels = {1: '特等站', 2: '一等站', 3: '二等站', 4: '三等站', 5: '四等站', 6: '五等站'}
grade_names = [grade_labels[i] for i in grade_counts.index]

plt.figure(figsize=(8, 6))
bars = plt.bar(grade_names, grade_counts.values, color=COLORS[2], edgecolor='black')
plt.xlabel('车站等级')
plt.ylabel('站点数量')
plt.title('已知等级站点分布')
# 添加数值标签
for bar, count in zip(bars, grade_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, str(count), ha='center', va='bottom')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'grade_distribution.png'), dpi=150)
plt.close()
print("已保存: grade_distribution.png")

# ==================== 6. 站点客流与度的关系（箱线图）====================
# 计算每个站点的总客流（出发+到达）
station_outflow = defaultdict(float)
station_inflow = defaultdict(float)
for _, row in od.iterrows():
    dep, arr, num = row['出发站'], row['到达站'], row['人数']
    station_outflow[dep] += num
    station_inflow[arr] += num
stations_flow = {s: station_outflow.get(s, 0) + station_inflow.get(s, 0) for s in degree.keys()}

# 将站点按度分箱（例如低度、中度、高度）
degree_bins = pd.cut(degrees, bins=[0, 5, 15, 30, max(degrees)], labels=['1-5', '6-15', '16-30', '>30'])
flow_by_degree = [stations_flow[station] for station in degree.keys()]

df_degree_flow = pd.DataFrame({'degree_bin': degree_bins, 'total_flow': flow_by_degree})
plt.figure(figsize=(8, 6))
sns.boxplot(x='degree_bin', y='total_flow', data=df_degree_flow, palette='Set2')
plt.yscale('log')
plt.xlabel('节点度分组')
plt.ylabel('总客流（人次，对数坐标）')
plt.title('站点总客流与节点度的关系')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'flow_vs_degree.png'), dpi=150)
plt.close()
print("已保存: flow_vs_degree.png")

# ==================== 7. 时段客流分布（如果OD有出发/到达时间）====================
time_cols = ['出发时间', '到达时间']
if all(col in od.columns for col in time_cols):
    def hour_from_str(t):
        t_str = str(t).strip()
        if len(t_str) == 4 and t_str.isdigit():
            return int(t_str[:2])
        elif ':' in t_str:
            return int(t_str.split(':')[0])
        else:
            return np.nan
    od['dep_hour'] = od['出发时间'].apply(hour_from_str)
    od['arr_hour'] = od['到达时间'].apply(hour_from_str)
    od_hours = pd.concat([od['dep_hour'].dropna(), od['arr_hour'].dropna()])
    if len(od_hours) > 0:
        plt.figure(figsize=(10, 5))
        sns.histplot(od_hours, bins=24, color=COLORS[3], edgecolor='black', alpha=0.7)
        plt.xlabel('小时')
        plt.ylabel('客流量（人次）')
        plt.title('全天客流时段分布')
        plt.xticks(range(0, 24))
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'temporal_flow_distribution.png'), dpi=150)
        plt.close()
        print("已保存: temporal_flow_distribution.png")
else:
    print("OD数据缺少出发/到达时间列，跳过时段分布图。")

# ==================== 8. 车次经停站点数分布 ====================
train_stop_counts = service.groupby('车次')['站名'].nunique()
plt.figure(figsize=(8, 5))
sns.histplot(train_stop_counts, bins=30, color=COLORS[4], edgecolor='black', alpha=0.7)
plt.xlabel('车次经停站点数')
plt.ylabel('车次数')
plt.title('车次经停站点数分布')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'train_stop_distribution.png'), dpi=150)
plt.close()
print("已保存: train_stop_distribution.png")

# ==================== 9. 输出汇总统计表 ====================
summary_stats = {
    '指标': ['站点总数', '车次总数', '无向边总数', '单日总客流（人次）', 'OD对平均客流（人次）',
             '平均节点度', '最大节点度', '最小节点度', '已知等级站点总数'],
    '数值': [total_stations, total_trains, total_edges, f"{total_passengers:,.0f}", f"{avg_passengers_per_od:.2f}",
             f"{np.mean(degrees):.2f}", max(degrees), min(degrees), grade_counts.sum()]
}
df_stats = pd.DataFrame(summary_stats)
df_stats.to_csv(os.path.join(OUTPUT_DIR, 'summary_statistics.csv'), index=False, encoding='utf-8-sig')
print("\n汇总统计已保存: summary_statistics.csv")
print(df_stats.to_string(index=False))

print("\n所有描述性统计和可视化完成！")