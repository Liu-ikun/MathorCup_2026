# -*- coding: utf-8 -*-
"""Q3 模型层：风格条件生成器 + 四级投影 + 感官画像器。

生成器口径同建模方案：Copula 因子（主）、PCA 高斯、风格自助、独立边缘（负对照）；
投影四级 none → floors → envelope → full（缺陷封顶）；画像器复用 Q1 三块输入 RF。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

DERIVED = ("kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum")
DEF_THR = {"X2.3.butanedione": (0.299, False), "DMS": (17.25, True), "X4VG": (0.2063, True)}
RF_MAIN = dict(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=1)


def derived_col_lists(ind: list[str], df: pd.DataFrame):
    """酯类/硫化物/酒花三组列（口径同 build_clean_table 冻结公式）。"""
    ester = [c for c in ind if re.search(
        r"(?<!m)ethyl|acetate|octanoate|decanoate|hexanoate|propionate|butyrate|isovalerate|caprylate",
        c.lower()) and "sum" not in c.lower() and not re.search(r"methyl|ethanol", c.lower())]
    ester = [c for c in ester if df[c].max() <= 5]
    sulf = [c for c in ["CS2", "DES", "DMS", "H2S", "MeSH", "SO2.mg.L.", "GFS"] if c in ind]
    hop = [c for c in ["linalool", "geraniol", "X1.alpha.terpineol", "limonene", "terpinolene",
                       "terpinen.4.ol", "citronellol", "nerol"] if c in ind]
    return ester, sulf, hop


def recompute_derived(df: pd.DataFrame, ester, sulf, hop) -> pd.DataFrame:
    """按冻结公式重算 5 个派生列（关1 校准对象）。"""
    d = df.copy()
    d["acids_sum"] = d["acetic_acid.g.L."].fillna(0) + d["lactic_acid.mg.L."].fillna(0)
    d["esters_sum"] = np.log10(np.power(10, d[ester].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    d["sulfur_sum"] = np.log10(np.power(10, d[sulf].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    d["aroma_hops_sum"] = d[hop].fillna(-3).sum(axis=1)
    d["kcalperc"] = np.log10(7 * np.power(10, d["ethanol..v.v."].fillna(0).clip(-2, 3))
                             + 4 * np.power(10, d["GFS"].fillna(-3).clip(-10, 5)) + 1e-12)
    return d[list(DERIVED)]


def _style_model(scores: np.ndarray, mask, k: int):
    mu = scores[mask].mean(axis=0)
    cov_s = np.cov(scores[mask].T) if int(mask.sum()) > 3 else np.zeros((k, k))
    cov_g = np.cov(scores.T)
    return mu, cov_s, cov_g


def gen_pca_gaussian(Xall: pd.DataFrame, mask, n=20, k=10, lam=0.7, seed=1) -> pd.DataFrame:
    """PCA 高斯生成器：标准化 → PCA → 风格收缩协方差 → 采样 → 逆变换。"""
    Xall = Xall.fillna(Xall.median())  # PCA 不接受 NaN，按中位数填补（口径同 an4/an6）
    sc = StandardScaler().fit(Xall.to_numpy())
    Z = sc.transform(Xall.to_numpy())
    pca = PCA(n_components=k, random_state=42).fit(Z)
    scores = pca.transform(Z)
    mu, cov_s, cov_g = _style_model(scores, mask, k)
    cov = lam * cov_s + (1 - lam) * cov_g + np.eye(k) * 1e-6
    rng = np.random.RandomState(seed)
    s = rng.multivariate_normal(mu, cov, size=n)
    Zn = np.clip(pca.inverse_transform(s), Z.min(axis=0), Z.max(axis=0))
    return pd.DataFrame(sc.inverse_transform(Zn), columns=Xall.columns)


def gen_copula_gaussian(Xall: pd.DataFrame, mask, n=20, k=10, lam=0.7, seed=1) -> pd.DataFrame:
    """Copula 因子生成器（主）：经验边缘 + 高斯 Copula 因子 + 风格收缩 + 对角残差。"""
    Xall = Xall.fillna(Xall.median())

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
    resid_var = np.var(Zns - pca.inverse_transform(scores), axis=0) + 1e-12
    mu, cov_s, cov_g = _style_model(scores, mask, k)
    cov = lam * cov_s + (1 - lam) * cov_g + np.eye(k) * 1e-6
    rng = np.random.RandomState(seed)
    f = rng.multivariate_normal(mu, cov, size=n)
    e = rng.normal(0, 1, size=(n, Zns.shape[1])) * np.sqrt(resid_var)
    Zn = pca.inverse_transform(f) + e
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


def gen_indep_marginals(Xall: pd.DataFrame, mask, n=20, seed=1) -> pd.DataFrame:
    """独立边缘（负对照）：逐列有放回抽样，无任何相关结构。"""
    rng = np.random.RandomState(seed)
    arr = np.column_stack([rng.choice(Xall.loc[mask, c].dropna().to_numpy(), size=n, replace=True)
                           for c in Xall.columns])
    return pd.DataFrame(arr, columns=Xall.columns)


def gen_bootstrap(Xall: pd.DataFrame, mask, n=20, seed=1) -> pd.DataFrame:
    """风格自助 + 抖动：对风格内真实样本重采样并加 15%·std 噪声。"""
    Xall = Xall.fillna(Xall.median())
    rng = np.random.RandomState(seed)
    idx = np.where(mask)[0]
    pick = rng.choice(idx, size=n, replace=True)
    df = Xall.iloc[pick].reset_index(drop=True) \
        + rng.normal(0, 1, size=(n, Xall.shape[1])) * (Xall.std().to_numpy() * 0.15)
    return df


def project(df: pd.DataFrame, mask, Xall: pd.DataFrame, floors: dict, ester, sulf, hop,
            stage: str = "full") -> pd.DataFrame:
    """四级投影：none / floors / envelope / full（缺陷封顶），每级重算派生列。"""
    d = df.copy()
    d[list(DERIVED)] = recompute_derived(d, ester, sulf, hop).to_numpy()
    if stage == "none":
        return d
    for c, f in floors.items():
        if c in d.columns:
            d[c] = d[c].clip(lower=f)
    if stage == "floors":
        d[list(DERIVED)] = recompute_derived(d, ester, sulf, hop).to_numpy()
        return d
    for c in d.columns:
        if c in DERIVED:
            continue
        lo = float(np.nanquantile(Xall.loc[mask, c], 0.05))
        hi = float(np.nanquantile(Xall.loc[mask, c], 0.95))
        d[c] = d[c].clip(lower=lo, upper=hi)
    if stage == "envelope":
        d[list(DERIVED)] = recompute_derived(d, ester, sulf, hop).to_numpy()
        return d
    for c in ["DMS", "X2.3.butanedione", "X4VG", "X.E..2.nonenal"]:
        if c not in d.columns:
            continue
        med = float(np.nanmedian(Xall.loc[mask, c]))
        if c in DEF_THR:
            th, is_log = DEF_THR[c]
            cap = max(th, 10 ** med if is_log else med)
            d[c] = np.minimum(d[c].to_numpy(), float(np.log10(cap)) if is_log else cap)
        else:
            d[c] = np.minimum(d[c].to_numpy(), med)  # 阈值不明 → 浓度 ≤ 目标风格中位
    d[list(DERIVED)] = recompute_derived(d, ester, sulf, hop).to_numpy()
    return d


def gate3_over(df: pd.DataFrame) -> dict:
    """三关之三：缺陷超标率（DMS/双乙酰/4VG 超阈值比例）。"""
    out = {}
    for col, (th, is_log) in DEF_THR.items():
        if col not in df.columns:
            continue
        v = df[col].dropna().to_numpy()
        v = np.power(10, v) if is_log else v
        out[col] = round(float((v > th).mean()), 3)
    return out


def fit_sensory_scorer(X3: pd.DataFrame, Y: np.ndarray) -> RandomForestRegressor:
    """Q1 主协议画像器：三块输入 RF，返回 z 空间预测器。"""
    return RandomForestRegressor(**RF_MAIN).fit(X3.to_numpy(), Y)


def make_blocks(beer: pd.DataFrame, cand: list[str], profiles: pd.DataFrame,
                miss_cols: list[str], floor_cols: list[str]) -> pd.DataFrame:
    """给新剖面构造与训练一致的三块特征（缺失指示按剖面、地板指示按相等判定）。"""
    med = beer[cand].median()
    num = profiles[cand].fillna(med)
    miss = pd.DataFrame({c + "_na": profiles[c].isna().astype("int8") for c in miss_cols})
    fl = pd.DataFrame({c: (profiles[c] == float(beer[c].dropna().value_counts().index[0])).astype("int8")
                       for c in floor_cols})
    return pd.concat([num, miss, fl], axis=1)
