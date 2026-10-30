# -*- coding: utf-8 -*-
"""Q2 算法层：阈值共表达网络 + 连通分量 + bootstrap 稳定性 + Jaccard + 置信分层。

网络以 2.csv（231×231 Spearman）为输入，|ρ|≥thr 建边；社区用连通分量（无外部依赖）。
bootstrap 用 GradientBoostingRegressor（gain 重要度）重采样 Top-3 入选频率。
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

# 并行后端：process=多进程；thread=多线程；auto=进程优先、失败回退线程
BACKEND = os.environ.get("Q2_BACKEND", "auto")

GBM_PARAMS = dict(
    n_estimators=40, learning_rate=0.10, max_depth=2,
    min_samples_leaf=15, random_state=0,  # random_state 在 fit 前按 bootstrap 序号覆盖
)


def build_network(corr: pd.DataFrame, thr: float = 0.7) -> list[tuple[str, str, float]]:
    """阈值网络：|ρ|≥thr 的无向边（对角置零、i<j），返回 [(a, b, |ρ|), ...]。"""
    R = corr.to_numpy(dtype=float)
    np.fill_diagonal(R, 0.0)
    names = list(corr.columns)
    edges = [
        (names[i], names[j], float(abs(R[i, j])))
        for i, j in zip(*np.where(np.abs(R) >= thr))
        if i < j
    ]
    return edges


def connected_components(nodes: list[str], edges: list[tuple]) -> list[list[str]]:
    """并查集求连通分量，按规模降序返回（社区 id = 排序后的序号）。"""
    parent = {n: n for n in nodes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, _ in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[str, list[str]] = {}
    for n in nodes:
        groups.setdefault(find(n), []).append(n)
    comps = sorted(groups.values(), key=len, reverse=True)
    return comps


def top3_indices(imp: np.ndarray) -> dict[int, list[int]]:
    """每列取重要性最高的 3 个特征下标，返回 {col: [i1, i2, i3]}。"""
    return {j: list(np.argsort(-imp[:, j])[:3]) for j in range(imp.shape[1])}


def jaccard_mean(sets: list[set]) -> float:
    """三法 Top-3 集合两两 Jaccard 的平均值。"""
    vals = []
    for i in range(len(sets)):
        for k in range(i + 1, len(sets)):
            u = len(sets[i] | sets[k])
            vals.append(len(sets[i] & sets[k]) / u if u else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def community_constrained(imp_col: np.ndarray, comm_of, k: int = 3) -> list[int]:
    """按重要性降序取 Top-k，但每个共表达社区至多占 1 席（未映射社区放行）。"""
    picked: list[int] = []
    used: set[int] = set()
    for i in np.argsort(-imp_col):
        c = comm_of(int(i))
        if c != -1 and c in used:
            continue
        picked.append(int(i))
        if c != -1:
            used.add(c)
        if len(picked) == k:
            break
    return picked


def _bootstrap_dim(args) -> tuple[int, np.ndarray]:
    j, X_tr, Y_col, B, seed = args
    counts = np.zeros(X_tr.shape[1])
    rng = np.random.RandomState(seed)
    for b in range(B):
        idx = rng.choice(len(X_tr), size=len(X_tr), replace=True)
        m = GradientBoostingRegressor(**{**GBM_PARAMS, "random_state": b})
        m.fit(X_tr[idx], Y_col[idx])
        counts[np.argsort(-m.feature_importances_)[:3]] += 1
    return j, counts


def bootstrap_freq(X_tr: np.ndarray, Y_tr: np.ndarray, B: int = 200, seed: int = 42, workers: int = 1) -> np.ndarray:
    """bootstrap 重采样下每维 Top-3 的入选频率，shape=(n_feat, n_dim)。

    并行后端按 Q2_BACKEND 选择（process / thread / auto）；
    auto 下进程池不可用时打印原因并回退线程，再不行回退串行。
    """
    counts = np.zeros((X_tr.shape[1], Y_tr.shape[1]))
    tasks = [(j, X_tr, Y_tr[:, j], B, seed + j) for j in range(Y_tr.shape[1])]

    if workers <= 1:
        print("[bootstrap] backend=sequential")
        for task in tasks:
            j, col = _bootstrap_dim(task)
            counts[:, j] = col
        return counts / B

    executors = [ProcessPoolExecutor, ThreadPoolExecutor]
    if BACKEND == "process":
        executors = executors[:1]
    elif BACKEND == "thread":
        executors = executors[1:]
    for executor in executors:
        try:
            with executor(max_workers=workers) as pool:
                for j, col in pool.map(_bootstrap_dim, tasks, chunksize=1):
                    counts[:, j] = col
            print(f"[bootstrap] backend={executor.__name__} workers={workers}")
            return counts / B
        except Exception as exc:  # 受限环境可能禁止建子进程，记录原因后回退
            print(f"[bootstrap] backend={executor.__name__} 不可用: {type(exc).__name__}: {exc}")
            counts[:] = 0.0

    print("[bootstrap] backend=sequential（并行后端均不可用）")
    for task in tasks:
        j, col = _bootstrap_dim(task)
        counts[:, j] = col
    return counts / B


def assign_layer(max_rho: float, top1_freq: float, jac: float) -> str:
    """置信分层（口径同建模方案）：低相关不给 Top-3 / 稳定 / 候选。"""
    if max_rho < 0.3:
        return "不可靠（低相关，不给Top-3）"
    if top1_freq >= 0.7 and jac >= 0.34:
        return "稳定"
    return "候选（簇内/方法分歧）"