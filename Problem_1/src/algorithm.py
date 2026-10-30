# -*- coding: utf-8 -*-
"""Q1 算法层：split conformal 区间 + LOSO 风格泛化 + 0-6 候选映射。

协议同参考实现 an5 / an2：校准集取训练折内 25%，分位方法 quantile(method="higher")；
0-6 是“约定交付尺度”（z 不可逆），三种候选映射随表交付并做敏感性论证。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from model import RF_MAIN, fill_by_rows


def fit_conformal(X_df: pd.DataFrame, Y: np.ndarray, tr, te, seed: int = 42) -> dict:
    """split conformal：训练折内再切 25% 做校准，返回 80/90% 分位、覆盖率、区间宽度。"""
    tr2, cal = train_test_split(tr, test_size=0.25, random_state=seed)
    Xm = fill_by_rows(X_df, tr2)
    rf = RandomForestRegressor(**RF_MAIN).fit(Xm.to_numpy()[tr2], Y[tr2])
    resid = np.abs(Y[cal] - rf.predict(Xm.to_numpy()[cal]))
    n_cal = len(cal)
    qs = {}
    for level in (0.8, 0.9):
        q = np.quantile(resid, min(np.ceil((n_cal + 1) * level) / n_cal, 1.0), axis=0, method="higher")
        qs[level] = q
    pred_te = rf.predict(Xm.to_numpy()[te])
    y_te = Y[te]
    cov = {level: np.mean(np.abs(y_te - pred_te) <= q, axis=0) for level, q in qs.items()}
    width90 = 2 * qs[0.9]
    r2_te = r2_score(y_te, pred_te, multioutput="raw_values")
    return dict(pred=pred_te, cov80=cov[0.8], cov90=cov[0.9], width90=width90, r2=r2_te)


def loso(X_df: pd.DataFrame, Y: np.ndarray, styles: np.ndarray):
    """leave-one-style-out：整风格留出，返回（逐风格表, 池化 R², 池化 MAE_z）。"""
    rows = []
    pool_pred = np.zeros_like(Y)
    seen = np.zeros(len(Y), dtype=bool)
    for s in sorted(set(styles)):
        m_te = styles == s
        m_tr = ~m_te
        Xs = fill_by_rows(X_df, np.where(m_tr)[0])
        rf = RandomForestRegressor(**RF_MAIN).fit(Xs.to_numpy()[m_tr], Y[m_tr])
        p = rf.predict(Xs.to_numpy()[m_te])
        pool_pred[m_te] = p
        seen |= m_te
        mae = float(mean_absolute_error(Y[m_te], p))
        mae_base = float(np.mean(np.abs(Y[m_te] - Y[m_tr].mean(axis=0))))
        mse = float(np.mean((Y[m_te] - p) ** 2))
        mse_base = float(np.mean((Y[m_te] - Y[m_tr].mean(axis=0)) ** 2))
        rows.append({"style": s, "n": int(m_te.sum()), "R2_pooled": round(1 - mse / mse_base, 3),
                     "MAE_z": round(mae, 3), "MAE_base_z": round(mae_base, 3),
                     "skill": round(1 - mae / mae_base, 3)})
    pool_r2 = float(np.mean(r2_score(Y[seen], pool_pred[seen], multioutput="raw_values")))
    pool_mae = float(mean_absolute_error(Y[seen], pool_pred[seen]))
    return pd.DataFrame(rows).sort_values("n").reset_index(drop=True), pool_r2, pool_mae


def map_tscore(z: np.ndarray) -> np.ndarray:
    """T 分数映射：3 + z，截断到 [0,6]。"""
    return np.clip(3.0 + z, 0, 6)


def map_quantile(z: np.ndarray, z_train: np.ndarray) -> np.ndarray:
    """分位数锚定：训练真值 p5→0.5、p95→5.5，逐维。"""
    lo, hi = np.percentile(z_train, [5, 95], axis=0)
    return np.clip(0.5 + (z - lo) / (hi - lo) * 5.0, 0, 6)


def map_rank(z: np.ndarray) -> np.ndarray:
    """排名线性：按列排名 → [0.3, 5.7]（只依赖次序，不依赖定标）。"""
    out = np.zeros_like(z)
    for j in range(z.shape[1]):
        r = pd.Series(z[:, j]).rank().to_numpy()
        out[:, j] = 0.3 + (r - 1) / (len(r) - 1) * 5.4
    return out


def map_sensitivity(pred_te: np.ndarray, y_te: np.ndarray, z_train: np.ndarray):
    """三种映射的敏感性：分数范围、Spearman/Pearson 均值、映射间排名一致性。"""
    maps = {"T分数": map_tscore, "分位数锚定": lambda z: map_quantile(z, z_train), "排名线性": map_rank}
    mapped = {k: f(pred_te) for k, f in maps.items()}
    report = []
    for k, mp in mapped.items():
        sp = np.array([spearmanr(mp[:, j], y_te[:, j]).statistic for j in range(mp.shape[1])])
        pr = np.array([np.corrcoef(mp[:, j], y_te[:, j])[0, 1] for j in range(mp.shape[1])])
        report.append({"mapping": k, "score_min": round(float(mp.min()), 2), "score_max": round(float(mp.max()), 2),
                       "Spearman均值": round(float(np.nanmean(sp)), 4), "Pearson均值": round(float(np.nanmean(pr)), 4)})
    rho12 = float(np.nanmean([spearmanr(mapped["T分数"][:, j], mapped["分位数锚定"][:, j]).statistic
                              for j in range(mapped["T分数"].shape[1])]))
    rho13 = float(np.nanmean([spearmanr(mapped["T分数"][:, j], mapped["排名线性"][:, j]).statistic
                              for j in range(mapped["T分数"].shape[1])]))
    return pd.DataFrame(report), rho12, rho13
