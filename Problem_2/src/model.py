# -*- coding: utf-8 -*-
"""Q2 模型层：多输出 RF 基线与三种特征归因（置换 / 条件置换 / 单维 MDI）。

三种归因在同一 RF 协议上计算（200 树、leaf=2、seed=42，与 Q1 共享口径）；
MDI 按感官维单独拟合 100 树 RF，置换类方法用测试集 ΔR² 度量。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

RF_MAIN = dict(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=1)
RF_MDI = dict(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=1)


def fit_multi_rf(X_tr: np.ndarray, Y_tr: np.ndarray) -> RandomForestRegressor:
    """拟合多输出 RF（226 特征 → 50 感官维）。"""
    return RandomForestRegressor(**RF_MAIN).fit(X_tr, Y_tr)


def _delta_r2(y_true: np.ndarray, base_pred: np.ndarray, perm_pred: np.ndarray) -> np.ndarray:
    """逐感官维的 R² 下降量（置换前 − 置换后），shape=(n_dim,)。"""
    base = np.array([r2_score(y_true[:, j], base_pred[:, j]) for j in range(y_true.shape[1])])
    perm = np.array([r2_score(y_true[:, j], perm_pred[:, j]) for j in range(y_true.shape[1])])
    return base - perm


def permutation_importance(rf, X_te, Y_te, n_reps: int = 3, seed: int = 42) -> np.ndarray:
    """逐特征置换重要性：mean(ΔR²)，shape=(n_feat, n_dim)。"""
    rng = np.random.RandomState(seed)
    base_pred = rf.predict(X_te)
    imp = np.zeros((X_te.shape[1], Y_te.shape[1]))
    for k in range(X_te.shape[1]):
        for _ in range(n_reps):
            Xp = X_te.copy()
            Xp[:, k] = rng.permutation(Xp[:, k])
            imp[k] += _delta_r2(Y_te, base_pred, rf.predict(Xp))
    return imp / n_reps


def conditional_permutation_importance(rf, X_te, Y_te, groups, n_reps: int = 3, seed: int = 42):
    """条件置换重要性：按共表达社区整块置换（块内样本联动打乱），shape=(n_feat, n_dim)。"""
    rng = np.random.RandomState(seed)
    base_pred = rf.predict(X_te)
    imp = np.zeros((X_te.shape[1], Y_te.shape[1]))
    blocks: dict[int, list[int]] = {}
    for i, g in enumerate(groups):
        if g >= 0:  # -1 = 未映射到社区，按独立特征处理
            blocks.setdefault(int(g), []).append(i)
    for idx in blocks.values():
        for _ in range(n_reps):
            Xp = X_te.copy()
            Xp[:, idx] = Xp[rng.permutation(len(Xp))][:, idx]
            imp[idx] += _delta_r2(Y_te, base_pred, rf.predict(Xp))
    singles = [i for i, g in enumerate(groups) if g < 0]
    for k in singles:
        for _ in range(n_reps):
            Xp = X_te.copy()
            Xp[:, k] = rng.permutation(Xp[:, k])
            imp[k] += _delta_r2(Y_te, base_pred, rf.predict(Xp))
    return imp / n_reps


def _mdi_col(args) -> tuple[int, np.ndarray]:
    j, X_tr, Y_col = args
    rf = RandomForestRegressor(**RF_MDI)
    rf.fit(X_tr, Y_col)
    return j, rf.feature_importances_


def mdi_importance(X_tr: np.ndarray, Y_tr: np.ndarray, workers: int = 1) -> np.ndarray:
    """单维 MDI：每个感官维单独拟合 100 树 RF，取 gain 重要度，shape=(n_feat, n_dim)。"""
    imp = np.zeros((X_tr.shape[1], Y_tr.shape[1]))
    tasks = [(j, X_tr, Y_tr[:, j]) for j in range(Y_tr.shape[1])]
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for j, col in pool.map(_mdi_col, tasks):
                imp[:, j] = col
    else:
        for task in tasks:
            j, col = _mdi_col(task)
            imp[:, j] = col
    return imp


def max_spearman(X: pd.DataFrame, Y: pd.DataFrame, cols, dims) -> dict:
    """逐感官维的最大 |Spearman| 与对应化合物（有效样本须 > 100），返回 {dim: (rho, comp)}。"""
    out = {}
    for d in dims:
        y = Y[d].to_numpy()
        best, bestc = 0.0, ""
        for c in cols:
            x = X[c].to_numpy()
            m = ~np.isnan(x)
            if m.sum() > 100:
                r = abs(pd.Series(x[m]).corr(pd.Series(y[m]), method="spearman"))
                if r > best:
                    best, bestc = float(r), c
        out[d] = (best, bestc)
    return out
