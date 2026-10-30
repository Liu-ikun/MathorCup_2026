# -*- coding: utf-8 -*-
"""Q1 模型层：多输出 RF 与线性对照。

RF 协议与 Q2/参考实现一致（200 树、leaf=2、seed=42），保证基线可复现；
三块输入表示 = 数值块(226 独立列) + 缺失指示块 + 地板指示块（按建模方案主线）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score

RF_MAIN = dict(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=1)


def fit_multi_rf(X_tr: np.ndarray, Y_tr: np.ndarray, sample_weight=None) -> RandomForestRegressor:
    """拟合多输出 RF（可选样本权重，用于风格均衡臂）。"""
    return RandomForestRegressor(**RF_MAIN).fit(X_tr, Y_tr, sample_weight=sample_weight)


def fill_by_rows(df: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """仅用 rows 行计算的中位数填补整表（训练折内拟合，防泄漏）。"""
    return df.fillna(df.iloc[rows].median())


def eval_r2_multi(model, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """逐维 R²，shape=(n_dim,)。"""
    return r2_score(Y, model.predict(X), multioutput="raw_values")


def linear_baselines(X_all: np.ndarray, Y: np.ndarray, tr, te) -> dict:
    """LR / Ridge 多输出基线的逐维 R²（“树模型必要”的负证据）。"""
    out = {}
    for name, model in (("LR", LinearRegression()), ("Ridge", Ridge(alpha=1.0))):
        model.fit(X_all[tr], Y[tr])
        out[name] = r2_score(Y[te], model.predict(X_all[te]), multioutput="raw_values")
    return out
