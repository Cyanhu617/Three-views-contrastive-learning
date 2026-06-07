# Three-Views Contrastive Learning for High-Speed Railway Station Embedding

本仓库为本科毕业设计《基于“拓扑—流量”多视图对齐的高铁站点自监督嵌入研究》的完整源代码与实验数据。

## 项目简介

本项目提出了一种三视图对比学习框架，用于高铁站点的自监督嵌入学习。框架联合建模了：
- **邻接拓扑视图**（局部连接关系）
- **扩散拓扑视图**（全局高阶依赖，基于个性化PageRank）
- **流量语义视图**（时段客流统计与静态属性）

通过两两视图间的 InfoNCE 对比损失与自适应融合模块，在无人工标注条件下生成兼具结构完整性与功能判别力的站点嵌入。

## 仓库结构
├── baseline_models.py # 基线模型实现（MLP, GCN, GAT, GPRGNN, DeepWalk）
├── build_views_enhanced2.py # 多视图构建（邻接、扩散、流量视图）
├── train_three_views_balanced.py # 三视图对比学习模型训练（带类别平衡采样）
├── evaluation.py # 站点分类评估
├── od_prediction.py # 客流OD预测任务
├── community_detection.py # 社区发现（Louvain算法 + 可视化）
├── direct_topology_community.py # 基于原始拓扑的社区发现（对比实验）
├── hub_identification.py # 枢纽站点识别分析
├── descriptive_stats.py # 描述性统计
├── descriptive_viz.py # 可视化图表生成（度-客流关系等）
├── prepare_gephi_data.py # 导出Gephi网络可视化所需数据
├── evaluate_baselines.py # 独立运行所有基线模型并输出结果
├── service_cleaned.csv # 列车运行数据（停站序列）
├── stationsOD_cleaned.csv # 客流OD数据（时段客流）
├── station_info.xlsx # 站点属性数据（经纬度、省份、等级）
└── code.zip # 代码压缩包备份

text

## 环境依赖

- Python 3.8+
- PyTorch 1.10+
- numpy, pandas, scikit-learn, xgboost
- matplotlib, seaborn

