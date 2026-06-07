import numpy as np
import torch
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.svm import SVC
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE  # 需要安装 imbalanced-learn
import os

# 设置环境变量避免并行问题（Windows）
os.environ["JOBLIB_START_METHOD"] = "spawn"

# ==================== 配置 ====================
EMBED_PATH = "./checkpoints_balanced_fusion/z_fused_balanced.npy"
LABEL_PATH = "./processed_data_2/graph_data_enhanced.pt"
SAVE_DIR = "./evaluation_results_unified"
os.makedirs(SAVE_DIR, exist_ok=True)


# ==================== 数据加载与预处理 ====================
def load_data():
    z_comb = np.load(EMBED_PATH)
    data = torch.load(LABEL_PATH, weights_only=False)
    y = data.y_grade.cpu().numpy()
    mask = y > 0
    z = z_comb[mask]
    y = y[mask]
    return z, y


def merge_classes(y):
    """将四等站(5)和五等站(6)合并为5"""
    y_new = y.copy()
    y_new[y == 1] = 1
    y_new[y == 2] = 1
    y_new[y == 3] = 2
    y_new[y == 4] = 3
    y_new[y == 5] = 4
    y_new[y == 6] = 4
    # y_new[y == 6] = 5
    return y_new


def remap_labels(y):
    """将标签映射为0,1,2,3,4 (XGBoost要求)"""
    unique = np.unique(y)
    mapping = {old: new for new, old in enumerate(sorted(unique))}
    y_mapped = np.array([mapping[v] for v in y])
    return y_mapped, mapping


# ==================== 标准 SVM (无过采样) ====================
def evaluate_with_svm(X_train, X_test, y_train, y_test):
    print("\n========== SVM (RBF) 分类 ==========")
    svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.01, 0.1, 1]
    }
    grid = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=1)
    grid.fit(X_train, y_train)
    print(f"最佳参数: {grid.best_params_}")
    y_pred = grid.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))


# ==================== 标准 XGBoost (无过采样) ====================
def evaluate_with_xgboost(X_train, X_test, y_train, y_test, num_class):
    print("\n========== XGBoost 分类 ==========")
    xgb = XGBClassifier(
        objective='multi:softmax',
        num_class=num_class,
        eval_metric='mlogloss',
        random_state=42
    )
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0]
    }
    grid = GridSearchCV(xgb, param_grid, cv=5, scoring='accuracy', n_jobs=1)
    grid.fit(X_train, y_train)
    print(f"最佳参数: {grid.best_params_}")
    y_pred = grid.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))


# ==================== SMOTE + XGBoost ====================
def evaluate_with_smote_xgboost(X_train, X_test, y_train, y_test, num_class):
    print("\n========== SMOTE + XGBoost 分类 ==========")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"SMOTE 后训练集类别分布: {np.bincount(y_train_res)}")

    xgb = XGBClassifier(
        objective='multi:softmax',
        num_class=num_class,
        eval_metric='mlogloss',
        random_state=42
    )
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0]
    }
    grid = GridSearchCV(xgb, param_grid, cv=5, scoring='accuracy', n_jobs=1)
    grid.fit(X_train_res, y_train_res)
    print(f"最佳参数: {grid.best_params_}")
    y_pred = grid.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))


# ==================== SMOTE + SVM ====================
def evaluate_with_smote_svm(X_train, X_test, y_train, y_test):
    print("\n========== SMOTE + SVM (RBF) 分类 ==========")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"SMOTE 后训练集类别分布: {np.bincount(y_train_res)}")

    svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.01, 0.1, 1]
    }
    grid = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=1)
    grid.fit(X_train_res, y_train_res)
    print(f"最佳参数: {grid.best_params_}")
    y_pred = grid.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))


# ==================== 主函数 ====================
def main():
    print("加载数据...")
    z, y_orig = load_data()
    print(f"原始嵌入形状: {z.shape}")
    print(f"原始标签分布: {np.bincount(y_orig)}")

    y_merged = merge_classes(y_orig)
    print(f"合并后标签分布: {np.bincount(y_merged)}")

    y_mapped, mapping = remap_labels(y_merged)
    num_class = len(np.unique(y_mapped))
    print(f"映射后标签分布: {np.bincount(y_mapped)}")
    print(f"标签映射关系: {mapping}")

    scaler = StandardScaler()
    X = scaler.fit_transform(z)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_mapped, test_size=0.2, random_state=42, stratify=y_mapped
    )

    # 标准方法
    evaluate_with_svm(X_train, X_test, y_train, y_test)
    evaluate_with_xgboost(X_train, X_test, y_train, y_test, num_class)

    # SMOTE 过采样方法
    evaluate_with_smote_xgboost(X_train, X_test, y_train, y_test, num_class)
    evaluate_with_smote_svm(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()