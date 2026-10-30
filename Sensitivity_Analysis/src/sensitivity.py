"""稳健性/敏感性实验层：种子敏感性、训练样本量学习曲线、Q3 生成种子敏感性。
只读三题的冻结数据与 outputs，不重训任何主模型；Q1/Q2 共享同一 RF 底座，故学习曲线只跑一遍。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

RF_MAIN = dict(n_estimators=200, min_samples_leaf=2, n_jobs=1)  # random_state 每次覆盖


def seed_sensitivity_q1(X: np.ndarray, Y: np.ndarray, seeds=(0, 1, 7, 42, 123)) -> pd.DataFrame:
    """Q1/Q2 共享模型：换种子（划分 + 拟合）的测试集平均 R²。"""
    rows = []
    for sd in seeds:
        tr, te = train_test_split(np.arange(len(X)), test_size=0.3, random_state=sd)
        rf = RandomForestRegressor(**RF_MAIN, random_state=sd)
        rf.fit(X[tr], Y[tr])
        r2 = float(np.mean(r2_score(Y[te], rf.predict(X[te]), multioutput="raw_values")))
        rows.append({"seed": sd, "R2": round(r2, 4)})
    return pd.DataFrame(rows)


def learning_curve_q1(X: np.ndarray, Y: np.ndarray, seed: int = 42,
                      fracs=(0.4, 0.5, 0.6, 0.7)) -> pd.DataFrame:
    """训练样本量学习曲线：测试集固定 30%，训练比例 40%→70%（同一 seed）。"""
    rows = []
    tr, te = train_test_split(np.arange(len(X)), test_size=0.3, random_state=seed)
    for fr in fracs:
        tr_sub = tr[: int(len(tr) * fr)]
        rf = RandomForestRegressor(**RF_MAIN, random_state=seed)
        rf.fit(X[tr_sub], Y[tr_sub])
        r2 = float(np.mean(r2_score(Y[te], rf.predict(X[te]), multioutput="raw_values")))
        rows.append({"训练比例": fr, "训练样本": len(tr_sub), "R2": round(r2, 4)})
    return pd.DataFrame(rows)


def gen_seed_sensitivity(gen_fn, project_fn, gate_fn, fidelity_fn,
                         Xc: pd.DataFrame, mask, floors, ester, sulf, hop,
                         edges, real_ref, seeds=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    """Q3 Copula 生成器：换生成种子的结构失真与缺陷超标（投影 full 后度量）。"""
    rows = []
    for sd in seeds:
        g = gen_fn(Xc, mask, n=20, k=10, lam=0.7, seed=sd)
        p = project_fn(g, mask, Xc, floors, ester, sulf, hop, "full")
        g3 = gate_fn(p)
        rows.append({"seed": sd, "结构失真|Δρ|": round(fidelity_fn(p, edges, real_ref), 4),
                     "DMS超标": g3.get("DMS", np.nan),
                     "双乙酰超标": g3.get("X2.3.butanedione", np.nan)})
    return pd.DataFrame(rows)
