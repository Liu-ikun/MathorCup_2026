# -*- coding: utf-8 -*-
"""Q3 算法层：共表达模块与稳定性、结构保真度、联合约束投影、自适应收缩、模块残差校正。

模块口径同 Q2（|ρ|≥0.7 建边、剔除派生端点）；联合约束投影用 SLSQP 单次求解
（软目标 = 基酒改动量 + 目标风格距离；硬约束 = 逐项缺陷不恶化）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from scipy.stats import norm

from model import DERIVED, DEF_THR, _style_model


def module_edges(corr: pd.DataFrame, name_to_cand: dict, derived_cn: set, thr: float = 0.7):
    """|ρ|≥thr 且两端点均为独立化合物的边（98 条口径）。"""
    R = corr.to_numpy(dtype=float)
    np.fill_diagonal(R, 0.0)
    cols = list(corr.columns)
    edges = []
    for i, j in zip(*np.where(np.abs(R) >= thr)):
        if i >= j or cols[i] in derived_cn or cols[j] in derived_cn:
            continue
        a, b = name_to_cand.get(cols[i]), name_to_cand.get(cols[j])
        if a and b:
            edges.append((a, b))
    return edges


def edge_real_ref(X_real: pd.DataFrame, edges) -> dict:
    """逐边真实 |Spearman|（结构保真度的参照）。"""
    return {(a, b): abs(float(X_real[a].corr(X_real[b], method="spearman"))) for a, b in edges}


def struct_fidelity(df: pd.DataFrame, edges, real_ref: dict) -> float:
    """生成谱在模块边上的 ||ρ_gen|−|ρ_real|| 均值（越小越好）。"""
    vals = [abs(abs(float(df[a].corr(df[b], method="spearman"))) - real_ref[(a, b)]) for a, b in edges]
    return float(np.mean(vals))


def bootstrap_stability(Xdf: pd.DataFrame, edges, B: int = 200, seed: int = 42) -> dict:
    """模块边在 B 次重采样中仍 ≥0.7 的频率（稳定性口径）。"""
    rng = np.random.RandomState(seed)
    arr = Xdf.to_numpy()
    idx = np.arange(len(arr))
    freq = {e: 0.0 for e in edges}
    for _ in range(B):
        rows = rng.choice(idx, size=len(arr), replace=True)
        sub = pd.DataFrame(arr[rows], columns=Xdf.columns)
        for e in edges:
            if abs(float(sub[e[0]].corr(sub[e[1]], method="spearman"))) >= 0.7:
                freq[e] += 1.0
    return {e: v / B for e, v in freq.items()}


def gen_copula_corrected(Xall: pd.DataFrame, mask, edges, edge_freq, n=20, k=10, lam=0.7, seed=1) -> pd.DataFrame:
    """模块 C 校正臂：Copula 因子 + 按稳定模块整块补回近邻残差（实验模块）。"""
    from model import gen_copula_gaussian, project

    def to_ns(x):
        xs = np.sort(np.asarray(x, float))
        nn = len(xs)
        lo = np.searchsorted(xs, np.asarray(x, float), side="left")
        hi = np.searchsorted(xs, np.asarray(x, float), side="right")
        u = (lo + hi) / (2.0 * nn)
        return norm.ppf(np.clip(u, 1.0 / (2 * nn), 1.0 - 1.0 / (2 * nn)))

    Zns = np.column_stack([to_ns(Xall[c].to_numpy()) for c in Xall.columns])
    pca = PCA(n_components=k, random_state=42).fit(Zns)
    scores = pca.transform(Zns)
    R_resid = Zns - pca.inverse_transform(scores)
    resid_var = np.var(R_resid, axis=0) + 1e-12
    mu, cov_s, cov_g = _style_model(scores, mask, k)
    cov = lam * cov_s + (1 - lam) * cov_g + np.eye(k) * 1e-6
    rng = np.random.RandomState(seed)
    f = rng.multivariate_normal(mu, cov, size=n)
    e = rng.normal(0, 1, size=(n, Zns.shape[1])) * np.sqrt(resid_var)
    Zn = pca.inverse_transform(f) + e
    # 近邻残差供体：目标风格内最近的真实样本，按模块稳定度加权整块补回
    rows_m = np.flatnonzero(mask)
    sc = scores[mask]
    w_style = min(1.0, float(mask.sum()) / 10.0)
    rng_d = np.random.RandomState(seed + 991)
    col_idx = {c: i for i, c in enumerate(Xall.columns)}
    parent = {c: c for c in Xall.columns}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict = {}
    for c in Xall.columns:
        groups.setdefault(find(c), []).append(c)
    blocks = []
    for cols_m in groups.values():
        if len(cols_m) < 2:
            continue
        es = [edge_freq.get((a, b), edge_freq.get((b, a), 0.0)) for a in cols_m for b in cols_m if a != b]
        blocks.append(([col_idx[c] for c in cols_m], float(np.mean(es)) if es else 0.0))
    for g in range(n):
        d2 = np.linalg.norm(sc - f[g], axis=1)
        donor = int(rows_m[int(rng_d.choice(np.argsort(d2)[: min(5, len(rows_m))]))])
        for cols_m, stab in blocks:
            Zn[g, cols_m] += stab * w_style * R_resid[donor, cols_m]
    Xn = np.empty((n, Zns.shape[1]))
    for j, c in enumerate(Xall.columns):
        u = norm.cdf(np.clip(Zn[:, j], -8, 8))
        xs = np.sort(Xall.loc[mask, c].to_numpy())
        xg = np.sort(Xall[c].to_numpy())
        supp = np.unique(np.concatenate([xs, xg]))
        F = 0.7 * (np.searchsorted(xs, supp, side="right") / len(xs)) \
            + 0.3 * (np.searchsorted(xg, supp, side="right") / len(xg))
        Xn[:, j] = np.interp(u, F, supp)
    return pd.DataFrame(Xn, columns=Xall.columns)


def migrate(base_z: np.ndarray, mu_style: np.ndarray, feat_idx: dict, w1: float = 1.0, w2: float = 0.6) -> np.ndarray:
    """必保模块 A：联合约束投影（SLSQP 单次求解）。

    min w1·‖z−z_base‖² + w2·‖z−μ_style‖²
    s.t. 已知阈值缺陷 c_j ≤ max(T_j, c_base_j)；未知阈值缺陷 z_j ≤ z_base_j。
    """
    def obj(z):
        return w1 * float(np.sum((z - base_z) ** 2)) + w2 * float(np.sum((z - mu_style) ** 2))

    cons = []
    for col, j in feat_idx.items():
        if col in DEF_THR:
            th, is_log = DEF_THR[col]
            ub = float(np.log10(max(th, 10 ** base_z[j]))) if is_log else float(max(th, base_z[j]))
            cons.append({"type": "ineq", "fun": lambda z, ub=ub, j=j: ub - z[j]})
        elif col in ("X.E..2.nonenal", "stale_hops_proxy"):
            cons.append({"type": "ineq", "fun": lambda z, j=j: base_z[j] - z[j]})
    res = minimize(obj, base_z.copy(), method="SLSQP", constraints=cons, options={"maxiter": 300, "ftol": 1e-9})
    return res.x


def defect_exceed(df: pd.DataFrame) -> dict:
    """逐项缺陷 E_j = max(0, c_j/T_j − 1)（阈值不明列退化为浓度比）。"""
    out = {}
    for col, (th, is_log) in DEF_THR.items():
        if col not in df.columns:
            continue
        c = np.power(10, df[col].to_numpy(dtype=float)) if is_log else df[col].to_numpy(dtype=float)
        out[col] = float(np.maximum(0, np.nanmedian(c) / th - 1))
    for col in ("X.E..2.nonenal",):
        if col in df.columns:
            out[col] = float(np.nanmedian(df[col]))  # 阈值不明 → 直接报浓度中位
    return out


def diversity(z: pd.DataFrame, ref: pd.DataFrame | None = None) -> float:
    """样本间平均标准化欧氏距离（标准化用全局参考统计量，口径同 an6）。"""
    mu = ref.mean() if ref is not None else z.mean()
    sd = ref.std() if ref is not None else z.std()
    Z = ((z - mu) / (sd + 1e-9)).fillna(0)
    return float(pdist(Z.to_numpy()).mean())
