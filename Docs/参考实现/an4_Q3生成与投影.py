# -*- coding: utf-8 -*-
"""an4: Q3 风格条件生成(经验边缘+高斯Copula因子) + 化学投影 + 决策层筛选(LCB/帕累托/多样性) + 关1–6 + Pils→Tripel 迁移；assert 对照基准"""
import warnings, os, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
OUT = os.path.join(_ROOT, "07_产物")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"
    OUT = r"D:\mathorcup建模比赛\数据挖掘\产物"
t0 = time.time()

c1 = pd.read_csv(os.path.join(P, "1.csv"))
c4 = pd.read_csv(os.path.join(P, "4.csv"), index_col=0)
cal = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Calibrated chemical dataset")
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
derived_r = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]
cand = [c for c in chem if c not in derived_r]
defects = ["DMS", "X2.3.butanedione", "X4VG", "X.E..2.nonenal"]
DEF_THR = {"X2.3.butanedione": (0.299, False), "DMS": (17.25, True), "X4VG": (0.2063, True)}  # (阈值原量纲, 存储为log10)；t2n 无阈值行不列
styles = c1["tasting_category_fine"].values

import re
ester_cols = [c for c in cand if re.search(r"(?<!m)ethyl|acetate|octanoate|decanoate|hexanoate|propionate|butyrate|isovalerate|caprylate", c.lower()) and "sum" not in c.lower() and not re.search(r"methyl|ethanol", c.lower())]
ester_cols = [c for c in ester_cols if c1[c].max() <= 5]
sulf_cols = ["CS2", "DES", "DMS", "H2S", "MeSH", "SO2.mg.L.", "GFS"]
sulf_cols = [c for c in sulf_cols if c in cand]
hop_cols = [c for c in ["linalool", "geraniol", "X1.alpha.terpineol", "limonene", "terpinolene", "terpinen.4.ol", "citronellol", "nerol"] if c in cand]

# ====== 1. 派生列重算公式校准（构造混用两种口径，逐列择优复原）======
print("=== 1. 派生列公式校准 ===")
def recompute_derived(df):
    d = df.copy()
    d["acids_sum"] = d["acetic_acid.g.L."].fillna(0) + d["lactic_acid.mg.L."].fillna(0)
    d["esters_sum"] = np.log10(np.power(10, d[ester_cols].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    d["sulfur_sum"] = np.log10(np.power(10, d[sulf_cols].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    d["aroma_hops_sum"] = d[hop_cols].fillna(-3).sum(axis=1)
    d["kcalperc"] = np.log10(7 * np.power(10, d["ethanol..v.v."].fillna(0).clip(-2, 3)) + 4 * np.power(10, d["GFS"].fillna(-3).clip(-10, 5)) + 1e-12)
    return d[derived_r]

rc = recompute_derived(c1[chem])
calib = {}
for c in derived_r:
    ok = c1[c].notna() & rc[c].notna()
    calib[c] = round(float(c1.loc[ok, c].corr(rc.loc[ok, c])), 3)
print("重算 vs 1.csv 存值 相关:", calib)

# ====== 2. 经验边缘 + 高斯 Copula 因子风格生成 ======
# 边缘层（经验分位，地板频率自然生成）→ 依赖层（秩正态得分 PCA 因子）→ 风格收缩 0.7/0.3 → 对角残差
print("\n=== 2. 风格条件生成（经验边缘 + 高斯 Copula 因子）===")
from sklearn.decomposition import PCA
from scipy.stats import norm

X_all = c1[cand].copy()
for c in X_all.columns:
    if X_all[c].isna().any():
        X_all[c] = X_all[c].fillna(X_all[c].median())

def to_ns(x_ref, x_new):
    xs = np.sort(np.asarray(x_ref, float))
    n = len(xs)
    lo = np.searchsorted(xs, np.asarray(x_new, float), side="left")
    hi = np.searchsorted(xs, np.asarray(x_new, float), side="right")
    u = (lo + hi) / (2.0 * n)
    return norm.ppf(np.clip(u, 1.0 / (2 * n), 1.0 - 1.0 / (2 * n)))

Z_ns = np.column_stack([to_ns(X_all[c].values, X_all[c].values) for c in cand])
pca = PCA(n_components=10, random_state=42).fit(Z_ns)
scores = pca.transform(Z_ns)
resid_var = np.var(Z_ns - pca.inverse_transform(scores), axis=0) + 1e-12
print("10 主成分解释方差(正态得分空间):", round(float(pca.explained_variance_ratio_.sum()), 3))

TAU = 12  # 模块4 自适应收缩 w_s=n_s/(n_s+τ)；τ=12 使 Tripel(n=28) 恰为 0.7，锚定原 0.7/0.3（对照臂保留）

def style_model(style, adaptive=True):
    m = styles == style
    mu = scores[m].mean(axis=0)
    cov_s = np.cov(scores[m].T) if m.sum() > 3 else np.zeros((10, 10))
    cov_g = np.cov(scores.T)
    ns = int(m.sum())
    w = ns / (ns + TAU) if adaptive else 0.7
    cov = w * cov_s + (1 - w) * cov_g + np.eye(10) * 1e-6
    return mu, cov, ns

W_MARG = 0.7  # 边缘层风格混合权重，与协方差收缩同哲学

def inv_ecdf(x_style, x_global, u):
    xs = np.sort(np.asarray(x_style, float))
    xg = np.sort(np.asarray(x_global, float))
    supp = np.unique(np.concatenate([xs, xg]))
    F = W_MARG * (np.searchsorted(xs, supp, side="right") / len(xs)) \
        + (1 - W_MARG) * (np.searchsorted(xg, supp, side="right") / len(xg))
    return np.interp(u, F, supp)

def decode_z(Zn, style):
    m = styles == style
    Xn = np.empty((len(Zn), len(cand)))
    for j, c in enumerate(cand):
        u = norm.cdf(np.clip(Zn[:, j], -8, 8))
        Xn[:, j] = inv_ecdf(X_all.loc[m, c].values, X_all[c].values, u)
    df = pd.DataFrame(Xn, columns=cand)
    for c in chem:
        if c not in df.columns:
            df[c] = np.nan
    return df

# ====== 2b. 模块5: 共表达模块引导局部残差校正（Q2→Q3 数据传递，P2 层）======
# r_i = z_i − PCA重构(z_i)（正态得分空间）；近邻残差供体 → 按稳定共表达模块整块补回
print("\n=== 2b. 模块5 共表达残差校正 ===")
R_resid = Z_ns - pca.inverse_transform(scores)
thr_sheet = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory thresholds")
def unmojibake(s):
    try:
        return s.encode("latin1").decode("utf8")
    except Exception:
        return s
thr_sheet["_cn"] = thr_sheet["chemical_name"].astype(str).map(unmojibake)
cn2r = {cn: r for r, cn in zip(thr_sheet["field_name_R"].astype(str), thr_sheet["_cn"])}
c2 = pd.read_csv(os.path.join(P, "2.csv"), index_col=0)
Rm = c2.values.astype(float)
np.fill_diagonal(Rm, 0.0)
iw, jw = np.where(np.abs(Rm) >= 0.7)
edges = [(cn2r[c2.columns[i]], cn2r[c2.columns[j]]) for i, j in zip(iw, jw) if i < j and c2.columns[i] in cn2r and c2.columns[j] in cn2r]
edges = [(a, b) for a, b in edges if a in cand and b in cand]
# 连通分量=共表达模块；单节点不校正（保留基线）
parent = {c: c for c in cand}
def _find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a
for a, b in edges:
    ra, rb = _find(a), _find(b)
    if ra != rb:
        parent[ra] = rb
from collections import defaultdict
comp = defaultdict(list)
for c in cand:
    comp[_find(c)].append(c)
modules = [m_ for m_ in comp.values() if len(m_) >= 2]
# 边 bootstrap 稳定频率 B=200（与 Q2 bootstrap 同口径）；模块稳定度=其边频率均值→校正强度 α
B = 200
rng_b = np.random.RandomState(42)
Xb_arr = X_all.values
col_idx = {c: i for i, c in enumerate(cand)}
freq = {e: 0.0 for e in edges}
for _ in range(B):
    rows = rng_b.randint(0, len(Xb_arr), len(Xb_arr))
    sub = Xb_arr[rows]
    for a, b in edges:
        if abs(float(pd.Series(sub[:, col_idx[a]]).corr(pd.Series(sub[:, col_idx[b]]), method="spearman"))) >= 0.7:
            freq[(a, b)] += 1.0
for e in edges:
    freq[e] /= B
mod_blocks = []  # (列下标数组, 稳定度 α 上限)
for m_ in modules:
    es = [freq[e] for e in edges if e[0] in m_ and e[1] in m_]
    stab = float(np.mean(es))
    mod_blocks.append((np.array([col_idx[c] for c in m_]), stab))
stab_vals = [b_[1] for b_ in mod_blocks]
print(f"共表达模块: 边 {len(edges)}、多节点模块 {len(modules)}（单节点 {len(cand) - sum(len(m_) for m_ in modules)} 不校正）; "
      f"模块稳定度 均值 {round(float(np.mean(stab_vals)), 3)}、最低 {round(min(stab_vals), 3)}")

def correct_Z(Zn, f, style, seed=0):
    # 近邻残差供体（潜空间 K=5 均匀抽取）+ 按模块整块补回；强度 α=模块稳定度×风格样本衰减
    m = styles == style
    sc = scores[m]
    rows_m = np.flatnonzero(m)
    n_s = int(m.sum())
    w_style = min(1.0, n_s / 10.0)  # 目标风格样本过少→减弱校正
    rng_d = np.random.RandomState(seed + 991)
    out = Zn.copy()
    donors = np.zeros(len(Zn), dtype=int)
    for g in range(len(Zn)):
        d2 = np.linalg.norm(sc - f[g], axis=1)
        nn = np.argsort(d2)[:min(5, n_s)]
        donors[g] = int(rows_m[int(rng_d.choice(nn))])
        for cols_m, stab in mod_blocks:
            out[g, cols_m] += stab * w_style * R_resid[donors[g], cols_m]
    return out, donors

def generate(style, n=20, seed=0, correct=False):
    mu, cov, ns = style_model(style)
    rng = np.random.RandomState(seed)
    f = rng.multivariate_normal(mu, cov, size=n)
    e = rng.normal(0, 1, size=(n, len(cand))) * np.sqrt(resid_var)  # 对角残差
    Zn = pca.inverse_transform(f) + e
    donors = None
    if correct:
        Zn, donors = correct_Z(Zn, f, style, seed=seed)  # P2: 模块整块补回后再解码
    return decode_z(Zn, style), ns, donors

gen_pool_raw, n_tripel, _ = generate("Tripel", 300, seed=2, correct=False)
gen_pool_cor, _, _donors_pool = generate("Tripel", 300, seed=2, correct=True)
print("Tripel 样本量", n_tripel, "; 生成池 300 条(裸/校正各一), 特征", gen_pool_raw.shape)

# ====== 3. 化学投影层（硬约束）======
print("\n=== 3. 化学投影层 ===")
floors = {c: float(c1[c].dropna().value_counts().index[0]) for c in cand
          if len(c1[c].dropna().value_counts()) and c1[c].dropna().value_counts().iloc[0] >= 30 and c1[c].nunique() > 5}

def defect_caps(style_mask):
    # E_j 口径逐项上限：E_j(gen)≤E_j(风格真实中位) ⟺ 上限=max(T_j, 风格中位)（原量纲换算回存储空间）；无阈值项保留风格中位
    caps = {}
    for c in defects:
        med = float(np.nanmedian(c1.loc[style_mask, c]))
        if c in DEF_THR:
            th, is_log = DEF_THR[c]
            orig = 10 ** med if is_log else med
            cap = max(th, orig)
            caps[c] = float(np.log10(cap)) if is_log else cap
        else:
            caps[c] = med
    return caps

def project(df, baseline=None, style=None, cap_q=0.95):
    d = df.copy()
    for c, f in floors.items():
        if c in d.columns:
            d[c] = d[c].clip(lower=f)
    if style is not None:
        m = styles == style
        for c in cand:
            lo = float(np.nanquantile(c1.loc[m, c], 0.05)) if m.sum() > 3 else float(np.nanquantile(c1[c], 0.05))
            hi = float(np.nanquantile(c1.loc[m, c], 0.95)) if m.sum() > 3 else float(np.nanquantile(c1[c], 0.95))
            d[c] = d[c].clip(lower=lo, upper=hi)
        caps = defect_caps(m)
        for c in defects:  # 缺陷硬约束: 逐项 E_j 不劣于风格真实中位（取消统一压中位）
            d[c] = np.minimum(d[c].values, caps[c])
    if baseline is not None:
        for c in defects:  # 迁移侧锚定基酒（Δ≤0，强于 E_j 不增）
            d[c] = np.minimum(d[c].values, float(baseline[c]))
    d[derived_r] = recompute_derived(d[chem])
    return d

# ====== 3b. 模块5 回退判定：三防复制检验（n=20 同 seed 对照，投影 full 后比）======
print("\n=== 3b. 模块5 三防复制检验与回退判定 ===")
rho_ref = {e: abs(float(c1.loc[styles == "Tripel", e[0]].corr(c1.loc[styles == "Tripel", e[1]], method="spearman"))) for e in edges}

def struct_fidelity(df):
    return float(np.mean([abs(abs(float(df[e[0]].corr(df[e[1]], method="spearman"))) - rho_ref[e]) for e in edges]))

def zspace(df):
    return np.column_stack([to_ns(X_all[c].values, df[c].values) for c in cand])

from scipy.spatial.distance import pdist, cdist
def diversity_z(df):
    return float(pdist(zspace(df)).mean())

def nn_train_z(df):
    return cdist(zspace(df), Z_ns).min(axis=1)

g20r, _, _ = generate("Tripel", 20, seed=1, correct=False)
g20c, _, donors20 = generate("Tripel", 20, seed=1, correct=True)
p20r, p20c = project(g20r, style="Tripel"), project(g20c, style="Tripel")
sf_r, sf_c = struct_fidelity(p20r), struct_fidelity(p20c)
div_r, div_c = diversity_z(g20r), diversity_z(g20c)
nn_r, nn_c = nn_train_z(g20r), nn_train_z(g20c)
m_trip = styles == "Tripel"
pair_trip = float(pdist(Z_ns[m_trip]).mean())
dist_donor = float(np.median(np.linalg.norm(zspace(g20c) - Z_ns[donors20], axis=1)))
chk_A = (sf_c <= sf_r + 1e-9) and (sf_c <= 0.1697)  # 结构：有收益且底线不劣于 0.1697（≤0.154 记改善）
chk_B = div_c >= 0.8 * div_r  # 多样性保持：两两距离均值不塌到 0.8 倍以下
chk_C = (nn_c.min() > 1e-6) and (float(np.median(nn_c)) >= 0.5 * float(np.median(nn_r))) \
        and (dist_donor >= 0.3 * pair_trip)  # 非复制：无精确复制、未被拉向训练点、未塌到供体
use5 = bool(chk_A and chk_B and chk_C)
print(f"A 结构 |Δρ|: 校正 {round(sf_c, 4)} vs 裸 {round(sf_r, 4)} (≤0.154 改善 / 底线 0.1697) → {'PASS' if chk_A else 'FAIL'}")
print(f"B 多样性(两两距离均值): 校正 {round(div_c, 3)} vs 裸 {round(div_r, 3)} (阈 ≥0.8×) → {'PASS' if chk_B else 'FAIL'}")
print(f"C 非复制: 最近邻中位 {round(float(np.median(nn_c)), 3)} vs 裸 {round(float(np.median(nn_r)), 3)} (阈 ≥0.5×); "
      f"供体距离中位 {round(dist_donor, 3)} (阈 ≥0.3×风格两两 {round(pair_trip, 3)}); 精确复制 {int((nn_c <= 1e-6).sum())} → {'PASS' if chk_C else 'FAIL'}")
print("模块5 判定 →", "采用残差校正" if use5 else "回退 P0 内核（无收益或检验未过）")
pd.DataFrame([
    {"检验": "A 结构|Δρ|", "校正": round(sf_c, 4), "裸": round(sf_r, 4), "判据": "≤min(裸,0.1697)", "结果": "PASS" if chk_A else "FAIL"},
    {"检验": "B 多样性", "校正": round(div_c, 3), "裸": round(div_r, 3), "判据": "≥0.8×裸", "结果": "PASS" if chk_B else "FAIL"},
    {"检验": "C 非复制(近邻中位)", "校正": round(float(np.median(nn_c)), 3), "裸": round(float(np.median(nn_r)), 3),
     "判据": "≥0.5×裸且无精确复制", "结果": "PASS" if chk_C else "FAIL"},
    {"检验": "C 非复制(供体距离)", "校正": round(dist_donor, 3), "裸": round(pair_trip, 3),
     "判据": "≥0.3×风格两两距离", "结果": "PASS" if chk_C else "FAIL"},
    {"检验": "最终判定", "校正": 1 if use5 else 0, "裸": 0 if use5 else 1, "判据": "三检验全过才采用", "结果": "采用校正" if use5 else "回退P0"},
]).to_csv(os.path.join(OUT, "an4_Q3残差校正检验.csv"), index=False, encoding="utf-8-sig")

gen_pool = gen_pool_cor if use5 else gen_pool_raw
gen_pool_p = project(gen_pool, style="Tripel")

# ====== 3b. 决策层：conformal LCB 筛选 + 帕累托 + 最远点多样性（取 20 条）======
# 筛选目标用 conformal 下界（预测匹配度 − 90% 区间半宽），抑制弱模型（R²≈0.2）的过度乐观
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
Yv = c4[dims].values
idx_all = np.arange(len(X_all))
tr0, _te0 = train_test_split(idx_all, test_size=0.3, random_state=42)
tr1, ca1 = train_test_split(tr0, test_size=0.25, random_state=42)  # an5 split conformal 同口径
Xm_c = c1[cand].copy()  # 训练折中位数填补（无泄漏，同 an5）
for c in Xm_c.columns:
    if Xm_c[c].isna().any():
        Xm_c[c] = Xm_c[c].fillna(c1.loc[c1.index[tr1], c].median())
rf_c = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf_c.fit(Xm_c.values[tr1], Yv[tr1])
resid = np.abs(Yv[ca1] - rf_c.predict(Xm_c.values[ca1]))
n_cal = len(ca1)
q90 = np.quantile(resid, min(np.ceil((n_cal + 1) * 0.9) / n_cal, 1.0), axis=0, method="higher")
print("conformal 90% 半宽 q90 均值 =", round(float(q90.mean()), 3), "（an5 同公式口径；D5 登记 半宽≈0.956）")

rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(X_all.values, Yv)
sens_target = Yv[styles == "Tripel"].mean(axis=0)
pred = rf.predict(gen_pool_p[cand].values)
lcb = -np.mean(np.abs(pred - sens_target) + q90, axis=1)  # 越大越好
mu_t, _, _ = style_model("Tripel")
f_pool = pca.transform(np.column_stack([to_ns(X_all[c].values, gen_pool_p[c].values) for c in cand]))
sdist = np.linalg.norm(f_pool - mu_t, axis=1)  # 风格距离，越小越好
caps_t = defect_caps(styles == "Tripel")
defects_ok = np.ones(len(gen_pool_p), bool)  # 投影已按 E_j 口径逐项封顶
for c in defects:
    defects_ok &= gen_pool_p[c].values <= caps_t[c] + 1e-9

pareto = []
for i in range(len(gen_pool_p)):
    if not defects_ok[i]:
        continue
    dominated = any(lcb[j] >= lcb[i] and sdist[j] <= sdist[i] and (lcb[j] > lcb[i] or sdist[j] < sdist[i])
                    for j in range(len(gen_pool_p)) if defects_ok[j])
    if not dominated:
        pareto.append(i)
cand_set = pareto if len(pareto) >= 20 else pareto + [int(i) for i in np.argsort(-lcb)
            if defects_ok[i] and i not in pareto][:20 - len(pareto)]
start = max(cand_set, key=lambda i: lcb[i])
sel = [start]
while len(sel) < 20:
    rest = [i for i in cand_set if i not in sel]
    sel.append(max(rest, key=lambda i: min(float(np.linalg.norm(f_pool[i] - f_pool[j])) for j in sel)))
sel = sorted(sel)
gen_proj = gen_pool_p.iloc[sel].reset_index(drop=True)

rng_s = np.random.RandomState(42)
rand_means = [float(lcb[rng_s.choice(len(gen_pool_p), 20, replace=False)].mean()) for _ in range(200)]
lcb_sel, lcb_p95 = float(lcb[sel].mean()), float(np.quantile(rand_means, 0.95))
gate6 = lcb_sel > lcb_p95
print(f"决策层: 帕累托 {len(pareto)} 条 → 最远点采样 20 条; LCB均值 {round(lcb_sel, 3)} vs 随机20条 p95 {round(lcb_p95, 3)}")
print("关6 筛选有效性 →", "PASS" if gate6 else "FAIL")
pd.DataFrame({"gen_id": [f"gen_tripel_{i+1:02d}" for i in range(20)],
              "LCB_匹配": np.round(lcb[sel], 3), "风格距离": np.round(sdist[sel], 3),
              "是否帕累托": [i in pareto for i in sel]}).to_csv(
    os.path.join(OUT, "an4_Q3筛选记录.csv"), index=False, encoding="utf-8-sig")

# 投影自洽：派生列必须等于重算
cons = float(np.max(np.abs(gen_proj[derived_r].values - recompute_derived(gen_proj[chem]).values)))
print("投影后派生列自洽 max|diff| =", round(cons, 8))
print("地板截断列数", len(floors), "; Tripel 缺陷 95 分位封顶已施加")
# 答案表: Tripel 生成谱（投影后，Q3 主表）
gp = gen_proj[chem].copy()
gp.insert(0, "gen_id", [f"gen_tripel_{i+1:02d}" for i in range(len(gp))])
gp.insert(0, "style", "Tripel")
gp.to_csv(os.path.join(OUT, "an4_Q3生成谱.csv"), index=False, encoding="utf-8-sig")
print("答案表已存 产物/an4_Q3生成谱.csv", gp.shape)

# ====== 4. 三关验证 ======
print("\n=== 4. 三关验证 ===")
# 关1: 派生自洽（上）+ 公式校准达标
gate1 = calib["acids_sum"] >= 0.9 and calib["esters_sum"] >= 0.75 and calib["sulfur_sum"] >= 0.7 and calib["aroma_hops_sum"] >= 0.7 and calib["kcalperc"] >= 0.5
print("关1 派生自洽: 公式校准", calib, "→", "PASS" if gate1 else "FAIL")
# 关2: 风格画像（log 空间中位数 vs 真实风格，锚：乙醇/乳酸/双乙酰）
def style_med(df, style_col):
    return df
anchors = ["ethanol..v.v.", "lactic_acid.mg.L.", "X2.3.butanedione"]
real_trip = c1.loc[styles == "Tripel", anchors].median()
gen_trip = gen_proj[anchors].median()
print("关2 风格画像（真实Tripel中位 vs 生成中位, log/原量纲）:")
for a in anchors:
    print(f"   {a}: 真实 {round(float(real_trip[a]), 3)} vs 生成 {round(float(gen_trip[a]), 3)}")
gate2 = abs(float(gen_trip["ethanol..v.v."]) - float(real_trip["ethanol..v.v."])) < 1.0
print("关2 →", "PASS" if gate2 else "FAIL", "（乙醇偏差<1 阈值）")
# 关3: 缺陷超标率——量纲逐列标定（diacetyl/t2n 为原值；DMS/4VG 为 log10 原值，由 cal 逐列 corr≈1 证实）
# 基准口径=同风格（Tripel）真实超标率；全体 250 款仅作参考——Tripel 的 DMS 天然 89% 超标
thr_orig = DEF_THR
print("关3 缺陷超标率（生成 vs 真实同风格基准, 括号内为全体）:")
gate3 = True
g3 = []
for col, (th, is_log) in thr_orig.items():
    v_real = np.power(10, c1[col]) if is_log else c1[col]
    real_over = float((v_real[styles == "Tripel"] > th).mean())
    real_all = float((v_real > th).mean())
    vals = gen_proj[col].dropna()
    vals = np.power(10, vals) if is_log else vals
    gen_over = float((vals > th).mean())
    g3.append((col, gen_over, real_over))
    print(f"   {col}: 生成 {round(gen_over,3)} vs 真实Tripel {round(real_over,3)} (全体 {round(real_all,3)})")
    if gen_over > real_over + 0.1:
        gate3 = False
print("关3 →", "PASS" if gate3 else "FAIL")

# 关4: 边缘保真（评估池 300 条=生成池投影后，不入答案表；阈值预注册：地板率均值|Δ|<0.10、中位Spearman≥0.95、IQR Spearman≥0.6）
print("关4 边缘保真（评估池 300 条 vs 真实 Tripel n=28）:")
gen_eval_p = gen_pool_p
real_trip_df = c1.loc[styles == "Tripel", cand]
fr_diffs, fr_diag = [], []
for c, f in floors.items():
    r_rate = float((real_trip_df[c].dropna() <= f).mean())
    g_rate = float((gen_eval_p[c].dropna() <= f).mean())
    all_rate = float((c1[c].dropna() <= f).mean())
    fr_diffs.append(abs(g_rate - r_rate))
    fr_diag.append(abs(r_rate - all_rate))
from scipy.stats import spearmanr
med_ref, med_gen = real_trip_df.median(), gen_eval_p[cand].median()
iqr_ref = real_trip_df.quantile(0.75) - real_trip_df.quantile(0.25)
iqr_gen = gen_eval_p[cand].quantile(0.75) - gen_eval_p[cand].quantile(0.25)
okm = med_ref.notna() & med_gen.notna()
rho_med = float(spearmanr(med_ref[okm], med_gen[okm]).correlation)
oki = (iqr_ref > 0) & (iqr_gen > 0) & iqr_ref.notna() & iqr_gen.notna()
rho_iqr = float(spearmanr(iqr_ref[oki], iqr_gen[oki]).correlation)
fr_mean = float(np.mean(fr_diffs))
gate4 = fr_mean < 0.10 and rho_med >= 0.95 and rho_iqr >= 0.6
print(f"   地板率均值|Δ| {round(fr_mean, 3)} (阈<0.10, {len(fr_diffs)}列; 参考:风格vs全体偏差均值 {round(float(np.mean(fr_diag)), 3)})")
print(f"   中位 Spearman {round(rho_med, 3)} (阈≥0.95); IQR Spearman {round(rho_iqr, 3)} (阈≥0.6)")
print("关4 →", "PASS" if gate4 else "FAIL")

# 关5: 结构保真 |Δρ|（同 an6 生成器对照协议：2.csv 共表达 98 边、真实 Tripel 为参照、n=20 生成谱；edges/rho_ref 见 2b）
sf_shipped = float(np.mean([abs(abs(float(gen_proj[e[0]].corr(gen_proj[e[1]], method="spearman"))) - rho_ref[e]) for e in edges]))
gate5 = len(edges) == 98 and sf_shipped <= 0.174  # 不劣于 PCA 高斯 0.154+0.02；≤0.154 记改善，(0.154,0.174] 记持平
print(f"关5 结构保真: 边 {len(edges)} (应98); |Δρ| = {round(sf_shipped, 4)} (PCA高斯基线 0.154; ≤0.154 改善 / ≤0.174 持平)")
print("关5 →", "PASS" if gate5 else "FAIL", "（改善）" if sf_shipped <= 0.154 else "（持平）" if gate5 else "")

# ====== 4b. 三关对照图 ======
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(7, 4))
kn = list(calib.keys())
ax.bar(range(len(kn)), [calib[k] for k in kn], color="#4C72B0")
for i, th in enumerate([0.9, 0.75, 0.7, 0.7, 0.5]):
    ax.plot([i - 0.4, i + 0.4], [th, th], "r--", lw=1.5)
ax.set_xticks(range(len(kn)))
ax.set_xticklabels(kn, rotation=20)
ax.set_ylabel("corr(重算, 存值)")
ax.set_title("关1 派生列公式校准 vs 阈值")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "an4_关1公式校准.png"), dpi=150)
plt.close(fig)

rv_med = c1.loc[styles == "Tripel", cand].median()
gv_med = gen_proj[cand].median()
okm = np.isfinite(rv_med.values) & np.isfinite(gv_med.values)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(rv_med.values[okm], gv_med.values[okm], s=12, alpha=0.6, label="化学列")
for a in anchors:
    ax.scatter([rv_med[a]], [gv_med[a]], s=60, marker="x", color="red")
    ax.annotate(a, (rv_med[a], gv_med[a]), fontsize=8)
lims = [float(np.min([rv_med.values[okm].min(), gv_med.values[okm].min()])),
        float(np.max([rv_med.values[okm].max(), gv_med.values[okm].max()]))]
ax.plot(lims, lims, "r--", lw=1)
ax.set_xlabel("真实 Tripel 中位")
ax.set_ylabel("生成 Tripel 中位")
ax.set_title("关2 风格画像对照（红线=对角）")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "an4_关2风格画像.png"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
xs = np.arange(len(g3))
ax.bar(xs - 0.18, [g[2] for g in g3], width=0.36, label="真实 Tripel", color="#999999")
ax.bar(xs + 0.18, [g[1] for g in g3], width=0.36, label="生成", color="#C44E52")
ax.set_xticks(xs)
ax.set_xticklabels([g[0] for g in g3], rotation=15)
ax.set_ylabel("超标率")
ax.set_title("关3 缺陷超标率对照")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "an4_关3缺陷超标率.png"), dpi=150)
plt.close(fig)
print("三关对照图已存 产物/an4_关1公式校准.png / an4_关2风格画像.png / an4_关3缺陷超标率.png")

# ====== 5. 迁移示例 Pils/Lager → Tripel ======
print("\n=== 5. 迁移 Pils/Lager → Tripel ===")
from sklearn.ensemble import RandomForestRegressor
pil_idx = np.where(styles == "Pils/Lager")[0][0]
base = X_all.iloc[[pil_idx]]
zb = pca.transform(np.column_stack([to_ns(X_all[c].values, base[c].values) for c in cand]))
mu_t, _, _ = style_model("Tripel")
mu_p, _, _ = style_model("Pils/Lager")
z_m = zb + (mu_t - mu_p)
mig = decode_z(pca.inverse_transform(z_m), "Tripel")
mig_base = X_all.iloc[[pil_idx]].copy()
for c in chem:
    if c not in mig_base.columns:
        mig_base[c] = np.nan
mig_base[derived_r] = c1.loc[[c1.index[pil_idx]], derived_r].values
mig_proj = project(mig, baseline=mig_base.iloc[0], style="Tripel")
delta = (mig_proj[cand].values[0] - mig_base[cand].values[0])
order = np.argsort(-np.abs(delta))[:8]
print("基酒行号", int(c1.index[pil_idx]), "风格", styles[pil_idx])
print("迁移后变化最大 8 列 (Δ标准化前):")
for i in order:
    print(f"   {cand[i]}: {round(float(mig_base[cand[i]].values[0]), 3)} → {round(float(mig_proj[cand[i]].values[0]), 3)}")
print("缺陷保持: ", {c: round(float(mig_proj[c].values[0] - mig_base[c].values[0]), 4) for c in defects})
# 感官画像（Q1 RF 复用，rf 已在决策层训练）
sens_b = rf.predict(mig_base[cand].values)[0]
sens_m = rf.predict(mig_proj[cand].values)[0]
print("感官画像变化（z 分, 选 6 维）:")
for d in ["alcohol", "body", "bitterness", "sweet", "esters_fruity", "overall"]:
    if d in dims:
        j = dims.index(d)
        print(f"   {d}: {round(float(sens_b[j]), 3)} → {round(float(sens_m[j]), 3)}")

# 答案表: 迁移对照（Pils/Lager 基酒 → Tripel 方向投影后），化学全列 + 派生 + 感官 z
rows_m = []
for c in cand + derived_r:
    b, m_ = float(mig_base[c].values[0]), float(mig_proj[c].values[0])
    rows_m.append({"kind": "chemical", "name": c, "is_defect": c in defects,
                   "base_PilsLager": round(b, 4), "after_migration": round(m_, 4), "delta": round(m_ - b, 4)})
for d in ["alcohol", "body", "bitterness", "sweet", "esters_fruity", "overall"]:
    if d in dims:
        j = dims.index(d)
        rows_m.append({"kind": "sensory_z", "name": d, "is_defect": False,
                       "base_PilsLager": round(float(sens_b[j]), 4), "after_migration": round(float(sens_m[j]), 4),
                       "delta": round(float(sens_m[j] - sens_b[j]), 4)})
mig_tbl = pd.DataFrame(rows_m)
mig_tbl.to_csv(os.path.join(OUT, "an4_Q3迁移对照.csv"), index=False, encoding="utf-8-sig")
print("答案表已存 产物/an4_Q3迁移对照.csv", mig_tbl.shape)

# ====== 6. 基准核对 ======
print("\n=== 6. 基准核对 ===")
checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))
chk("缺失73格", int(c1[chem].isna().sum().sum()) == 73, str(int(c1[chem].isna().sum().sum())))
chk("派生列5个", len(derived_r) == 5 and all(c in c1.columns for c in derived_r), str(derived_r))
chk("缺陷列齐", all(c in c1.columns for c in defects), str(defects))
chk("acids 公式校准≥0.9", calib["acids_sum"] >= 0.9, str(calib["acids_sum"]))
chk("esters 公式校准≥0.75", calib["esters_sum"] >= 0.75, str(calib["esters_sum"]))
chk("sulfur 公式校准≥0.7", calib["sulfur_sum"] >= 0.7, str(calib["sulfur_sum"]))
chk("hops 公式校准≥0.7", calib["aroma_hops_sum"] >= 0.7, str(calib["aroma_hops_sum"]))
chk("kcal 公式校准≥0.5", calib["kcalperc"] >= 0.5, str(calib["kcalperc"]))
chk("投影自洽", cons < 1e-6, str(cons))
chk("Tripel n=28", n_tripel == 28, str(n_tripel))
chk("关4 边缘保真 PASS", gate4, f"floor|Δ|={round(fr_mean,3)} medR={round(rho_med,3)} iqrR={round(rho_iqr,3)}")
chk("关5 边数98", len(edges) == 98, str(len(edges)))
chk("关5 |Δρ| 不劣于 PCA 0.154+0.02", sf_shipped <= 0.174, str(round(sf_shipped, 4)))
chk("关6 筛选 LCB>随机95分位", gate6, f"sel={round(lcb_sel,3)} vs p95={round(lcb_p95,3)}")
chk("缺陷可行性(投影后 E_j≤风格中位 E_j)", bool(defects_ok.all()), f"{int(defects_ok.sum())}/300")
chk("q90 半宽复现 D5 0.956±0.02", abs(float(q90.mean()) - 0.956) < 0.02, str(round(float(q90.mean()), 3)))
chk("模块5 多节点模块≥2且含≥3成员", len(modules) >= 2 and max(len(m_) for m_ in modules) >= 3,
    f"{len(modules)}模块, 最大{max(len(m_) for m_ in modules)}成员")
chk("模块5 三检验判定链完整", all(isinstance(x, (bool, np.bool_)) for x in (chk_A, chk_B, chk_C, use5)),
    f"A/B/C={chk_A}/{chk_B}/{chk_C} → use5={use5}")
chk("模块5 采用侧 |Δρ|≤0.1697", (sf_c if use5 else sf_r) <= 0.1697, str(round(sf_c if use5 else sf_r, 4)))
ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
print("总耗时", round(time.time() - t0, 1), "s")
