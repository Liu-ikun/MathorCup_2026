# -*- coding: utf-8 -*-
"""an6: 对照消融与灵敏度——Q1 预处理消融 + 标签形态拆指标 + Q3 投影消融/生成器对照/超参灵敏度；末尾 assert 对照基准"""
import warnings, os, time, re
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
c2 = pd.read_csv(os.path.join(P, "2.csv"), index_col=0)
c4 = pd.read_csv(os.path.join(P, "4.csv"), index_col=0)
sn = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory names")
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
derived_r = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]
DEF_THR = {"X2.3.butanedione": (0.299, False), "DMS": (17.25, True), "X4VG": (0.2063, True)}  # 同 an4
cand = [c for c in chem if c not in derived_r]
styles = c1["tasting_category_fine"].values
X = c1[cand].copy()
Y = c4[dims]

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

def rf_model():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)

idx = np.arange(len(X))
tr, te = train_test_split(idx, test_size=0.3, random_state=42)
cat = sn[sn["dataset"] == "Trained panel"].set_index("R_name")["Category_Paper"]
dtype = sn[sn["dataset"] == "Trained panel"].set_index("R_name")["DataType"]
grp = np.array([cat.get(d, "?") for d in dims])
dt = np.array([dtype.get(d, "?") for d in dims])
gi = {g: grp == g for g in ["Aroma", "Taste", "Palate", "Overall"]}

floors = {c: float(c1[c].dropna().value_counts().index[0]) for c in cand
          if len(c1[c].dropna().value_counts()) and c1[c].dropna().value_counts().iloc[0] >= 30 and c1[c].nunique() > 5}

def fill_median(x_tr, x_all):
    x = x_all.copy()
    for c in x.columns:
        if x[c].isna().any():
            x[c] = x[c].fillna(x_tr[c].median())
    return x

def run_arm(name, Xtr, Ytr, Xev, Yev, sample_weight=None):
    r = rf_model()
    r.fit(Xtr, Ytr, sample_weight=sample_weight)
    p = r.predict(Xev)
    r2 = r2_score(Yev, p, multioutput="raw_values")
    row = {"arm": name, "R2": round(float(np.mean(r2)), 3)}
    for g in gi:
        row[g] = round(float(np.mean(r2[gi[g]])), 3)
    return r, p, row

# ====== 1. Q1 预处理消融（同协议 70/30 seed42；对照臂预注册见 方法论证表）======
print("=== 1. Q1 预处理消融 ===")
rows = []
Xb = fill_median(X.loc[tr], X)
r_base, p_base, row = run_arm("基线: 中位数填补", Xb.values[tr], Y.values[tr], Xb.values[te], Y.values[te])
rows.append(row)

Xa = pd.DataFrame({c: X[c].fillna(X.loc[tr, c].mean()) for c in X.columns}, index=X.index)
rows.append(run_arm("均值填补", Xa.values[tr], Y.values[tr], Xa.values[te], Y.values[te])[2])

Xi = Xb.copy()
for c in X.columns:
    if X[c].isna().any():
        Xi[c + "_na"] = X[c].isna().astype(float)
rows.append(run_arm("+缺失指示列", Xi.values[tr], Y.values[tr], Xi.values[te], Y.values[te])[2])

Xf = X.copy()
for c in floors:
    Xf.loc[Xf[c] == floors[c], c] = np.nan
Xf = fill_median(Xf.loc[tr], Xf)
rows.append(run_arm("地板值→NaN→中位数(删失口径)", Xf.values[tr], Y.values[tr], Xf.values[te], Y.values[te])[2])

Xw = Xb.copy()
lo, hi = Xw.quantile(0.01), Xw.quantile(0.99)
Xw = Xw.clip(lower=lo, upper=hi, axis=1)
rows.append(run_arm("特征 winsorize 1%/99%", Xw.values[tr], Y.values[tr], Xw.values[te], Y.values[te])[2])

Yw = Y.copy()
Yw = Yw.clip(lower=Yw.quantile(0.01), upper=Yw.quantile(0.99), axis=1)
rows.append(run_arm("标签 winsorize 1%/99%", Xb.values[tr], Yw.values[tr], Xb.values[te], Yw.values[te])[2])

Xs = pd.concat([Xb, pd.get_dummies(styles, prefix="style").astype(float)], axis=1)
rows.append(run_arm("+风格 one-hot(业务规则特征)", Xs.values[tr], Y.values[tr], Xs.values[te], Y.values[te])[2])

n_st = pd.Series(styles).value_counts()
w = np.array([len(styles) / (len(n_st) * n_st[s]) for s in styles])
r_w, p_w, row = run_arm("风格均衡样本权重", Xb.values[tr], Y.values[tr], Xb.values[te], Y.values[te], sample_weight=w[tr])
rows.append(row)

abl = pd.DataFrame(rows)
abl["ΔR2"] = (abl["R2"] - abl.loc[0, "R2"]).round(3)
print(abl.to_string(index=False))
abl.to_csv(os.path.join(OUT, "an6_Q1预处理消融.csv"), index=False, encoding="utf-8-sig")

# ====== 2. 标签形态拆指标（不均衡陷阱）======
print("\n=== 2. 标签形态拆指标 ===")
sign_acc = np.mean(np.sign(p_base) == np.sign(Y.values[te]), axis=0)
base_rate = np.maximum((Y.values[te] > 0).mean(axis=0), (Y.values[te] < 0).mean(axis=0))
r2_all = r2_score(Y.values[te], p_base, multioutput="raw_values")
for g in ["numeric", "categorical"]:
    m = dt == g
    print(f"DataType={g}: 维数 {int(m.sum())}, R²均值 {round(float(r2_all[m].mean()), 3)}, "
          f"符号准确率 {round(float(sign_acc[m].mean()), 3)} vs 基率 {round(float(base_rate[m].mean()), 3)}")
imbal = (base_rate > 0.75)
print(f"强不均衡维(基率>0.75): {int(imbal.sum())} 个, 其 R²均值 {round(float(r2_all[imbal].mean()), 3)}, "
      f"符号准确率 {round(float(sign_acc[imbal].mean()), 3)} vs 基率 {round(float(base_rate[imbal].mean()), 3)}")
tab2 = pd.DataFrame({"dim": dims, "DataType": dt, "R2": np.round(r2_all, 3),
                     "sign_acc": np.round(sign_acc, 3), "base_rate": np.round(base_rate, 3)})
tab2.to_csv(os.path.join(OUT, "an6_标签形态拆指标.csv"), index=False, encoding="utf-8-sig")

# ====== 3. Q3: 公式/投影/生成器（复用 an4 口径）======
print("\n=== 3. Q3 投影消融与生成器对照 ===")
ester_cols = [c for c in cand if re.search(r"(?<!m)ethyl|acetate|octanoate|decanoate|hexanoate|propionate|butyrate|isovalerate|caprylate", c.lower()) and "sum" not in c.lower() and not re.search(r"methyl|ethanol", c.lower())]
ester_cols = [c for c in ester_cols if c1[c].max() <= 5]
sulf_cols = [c for c in ["CS2", "DES", "DMS", "H2S", "MeSH", "SO2.mg.L.", "GFS"] if c in cand]
hop_cols = [c for c in ["linalool", "geraniol", "X1.alpha.terpineol", "limonene", "terpinolene", "terpinen.4.ol", "citronellol", "nerol"] if c in cand]

def recompute_derived(df):
    d = df.copy()
    d["acids_sum"] = d["acetic_acid.g.L."].fillna(0) + d["lactic_acid.mg.L."].fillna(0)
    d["esters_sum"] = np.log10(np.power(10, d[ester_cols].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    d["sulfur_sum"] = np.log10(np.power(10, d[sulf_cols].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    d["aroma_hops_sum"] = d[hop_cols].fillna(-3).sum(axis=1)
    d["kcalperc"] = np.log10(7 * np.power(10, d["ethanol..v.v."].fillna(0).clip(-2, 3)) + 4 * np.power(10, d["GFS"].fillna(-3).clip(-10, 5)) + 1e-12)
    return d[derived_r]

def project(df, stage="full", style="Tripel"):
    d = df.copy()
    if stage == "none":
        d[derived_r] = recompute_derived(d[chem])
        return d
    for c, f in floors.items():
        if c in d.columns:
            d[c] = d[c].clip(lower=f)
    if stage == "floors":
        d[derived_r] = recompute_derived(d[chem])
        return d
    m = styles == style
    for c in cand:
        lo = float(np.nanquantile(c1.loc[m, c], 0.05))
        hi = float(np.nanquantile(c1.loc[m, c], 0.95))
        d[c] = d[c].clip(lower=lo, upper=hi)
    if stage == "envelope":
        d[derived_r] = recompute_derived(d[chem])
        return d
    caps = {}
    for c in ["DMS", "X2.3.butanedione", "X4VG", "X.E..2.nonenal"]:  # E_j 口径逐项上限（同 an4 defect_caps）
        med = float(np.nanmedian(c1.loc[m, c]))
        if c in DEF_THR:
            th, is_log = DEF_THR[c]
            orig = 10 ** med if is_log else med
            cap = max(th, orig)
            caps[c] = float(np.log10(cap)) if is_log else cap
        else:
            caps[c] = med
        d[c] = np.minimum(d[c].values, caps[c])
    d[derived_r] = recompute_derived(d[chem])
    return d

def style_model(scores, style, k):
    m = styles == style
    mu = scores[m].mean(axis=0)
    cov_s = np.cov(scores[m].T) if m.sum() > 3 else np.zeros((k, k))
    cov_g = np.cov(scores.T)
    return mu, cov_s, cov_g

def gen_pca_gaussian(Xall, style, n=20, seed=1, k=10, lam=0.7):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xall.values)
    Z = sc.transform(Xall.values)
    pca = PCA(n_components=k, random_state=42).fit(Z)
    scores = pca.transform(Z)
    mu, cov_s, cov_g = style_model(scores, style, k)
    cov = lam * cov_s + (1 - lam) * cov_g + np.eye(k) * 1e-6
    rng = np.random.RandomState(seed)
    s = rng.multivariate_normal(mu, cov, size=n)
    Zn = np.clip(pca.inverse_transform(s), Z.min(axis=0), Z.max(axis=0))
    df = pd.DataFrame(sc.inverse_transform(Zn), columns=Xall.columns)
    return fillna_chem(df)

def gen_bootstrap(style, n=20, seed=1):
    m = np.where(styles == style)[0]
    rng = np.random.RandomState(seed)
    pick = rng.choice(m, size=n, replace=True)
    df = X.iloc[pick].reset_index(drop=True) + rng.normal(0, 1, size=(n, len(cand))) * (X.std().values * 0.15)
    return fillna_chem(df)

def gen_indep_marginals(style, n=20, seed=1):
    m = styles == style
    rng = np.random.RandomState(seed)
    arr = np.column_stack([rng.choice(c1.loc[m, c].dropna().values, size=n, replace=True) for c in cand])
    return fillna_chem(pd.DataFrame(arr, columns=cand))

def fillna_chem(df):
    d = df.copy()
    for c in chem:
        if c not in d.columns:
            d[c] = np.nan
    for c in cand:
        if d[c].isna().any():
            d[c] = d[c].fillna(X[c].median())
    return d

def gen_copula_gaussian(Xall, style, n=20, seed=1, k=10, lam=0.7):
    # 独立实现（同 an4 口径）：经验边缘 + 高斯 Copula 因子 + 风格收缩 + 对角残差
    from sklearn.decomposition import PCA
    from scipy.stats import norm
    def to_ns(x_ref, x_new):
        xs = np.sort(np.asarray(x_ref, float))
        nn = len(xs)
        lo = np.searchsorted(xs, np.asarray(x_new, float), side="left")
        hi = np.searchsorted(xs, np.asarray(x_new, float), side="right")
        u = (lo + hi) / (2.0 * nn)
        return norm.ppf(np.clip(u, 1.0 / (2 * nn), 1.0 - 1.0 / (2 * nn)))
    Z_ns = np.column_stack([to_ns(Xall[c].values, Xall[c].values) for c in Xall.columns])
    pca = PCA(n_components=k, random_state=42).fit(Z_ns)
    scores = pca.transform(Z_ns)
    resid_var = np.var(Z_ns - pca.inverse_transform(scores), axis=0) + 1e-12
    m = styles == style
    mu = scores[m].mean(axis=0)
    cov_s = np.cov(scores[m].T) if m.sum() > 3 else np.zeros((k, k))
    cov_g = np.cov(scores.T)
    cov = lam * cov_s + (1 - lam) * cov_g + np.eye(k) * 1e-6
    rng = np.random.RandomState(seed)
    f = rng.multivariate_normal(mu, cov, size=n)
    e = rng.normal(0, 1, size=(n, Z_ns.shape[1])) * np.sqrt(resid_var)
    Zn = pca.inverse_transform(f) + e
    Xn = np.empty((n, Z_ns.shape[1]))
    w = 0.7
    for j, c in enumerate(Xall.columns):
        u = norm.cdf(np.clip(Zn[:, j], -8, 8))
        xs = np.sort(Xall.loc[m, c].values)
        xg = np.sort(Xall[c].values)
        supp = np.unique(np.concatenate([xs, xg]))
        F = w * (np.searchsorted(xs, supp, side="right") / len(xs)) \
            + (1 - w) * (np.searchsorted(xg, supp, side="right") / len(xg))
        Xn[:, j] = np.interp(u, F, supp)
    return fillna_chem(pd.DataFrame(Xn, columns=Xall.columns))

def gate3_over(d):
    out = {}
    for col, th, is_log in [("X2.3.butanedione", 0.299, False), ("DMS", 17.25, True), ("X4VG", 0.2063, True)]:
        v = d[col].dropna().values
        v = np.power(10, v) if is_log else v
        out[col] = round(float((v > th).mean()), 3)
    return out

# 结构保真度: an3 的 109 条共表达边（|ρ|≥0.7）在生成谱上的 |Δρ|
thr = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory thresholds")
def unmojibake(s):
    try:
        return s.encode("latin1").decode("utf8")
    except Exception:
        return s
thr["_cn"] = thr["chemical_name"].astype(str).map(unmojibake)
cn2r = {cn: r for r, cn in zip(thr["field_name_R"].astype(str), thr["_cn"])}
R = c2.values.astype(float)
np.fill_diagonal(R, 0.0)
iw, jw = np.where(np.abs(R) >= 0.7)
edges = [(cn2r[c2.columns[i]], cn2r[c2.columns[j]]) for i, j in zip(iw, jw) if i < j and c2.columns[i] in cn2r and c2.columns[j] in cn2r]
edges = [(a, b) for a, b in edges if a in cand and b in cand]
print("结构保真度边数:", len(edges))

real_trip = X[styles == "Tripel"]
rho_ref = {e: abs(float(real_trip[e[0]].corr(real_trip[e[1]], method="spearman"))) for e in edges}

def struct_fidelity(df):
    return round(float(np.mean([abs(abs(float(df[a].corr(df[b], method="spearman"))) - rho_ref[(a, b)]) for a, b in edges])), 4)

# --- 模块5 机器（独立实现，同 an4 口径）：共表达模块 + bootstrap 稳定度 B=200 + 近邻残差供体整块补回 ---
_parent = {c: c for c in cand}
def _find(a):
    while _parent[a] != a:
        _parent[a] = _parent[_parent[a]]
        a = _parent[a]
    return a
for a, b in edges:
    ra, rb = _find(a), _find(b)
    if ra != rb:
        _parent[ra] = rb
from collections import defaultdict
_comp = defaultdict(list)
for c in cand:
    _comp[_find(c)].append(c)
mod_blocks6 = []
cand_idx6 = {c: i for i, c in enumerate(cand)}
Xb6 = fill_median(X, X).values
rng_b6 = np.random.RandomState(42)
freq6 = {e: 0.0 for e in edges}
for _ in range(200):
    rows = rng_b6.randint(0, len(Xb6), len(Xb6))
    sub = Xb6[rows]
    for a, b in edges:
        if abs(float(pd.Series(sub[:, cand_idx6[a]]).corr(pd.Series(sub[:, cand_idx6[b]]), method="spearman"))) >= 0.7:
            freq6[(a, b)] += 1.0
for e in edges:
    freq6[e] /= 200.0
for m_ in _comp.values():
    if len(m_) < 2:
        continue
    es = [freq6[e] for e in edges if e[0] in m_ and e[1] in m_]
    mod_blocks6.append((np.array([cand_idx6[c] for c in m_]), float(np.mean(es))))
print("模块5(独立): 多节点模块", len(mod_blocks6), "; 稳定度均值", round(float(np.mean([b_[1] for b_ in mod_blocks6])), 3))

def gen_copula_corrected(Xall, style, n=20, seed=1, k=10, lam=0.7):
    # 模块5 臂：gen_copula_gaussian 同口径，解码前按稳定模块整块补回近邻残差（r=Z−PCA重构）
    from sklearn.decomposition import PCA
    from scipy.stats import norm
    def to_ns(x_ref, x_new):
        xs = np.sort(np.asarray(x_ref, float))
        nn = len(xs)
        lo = np.searchsorted(xs, np.asarray(x_new, float), side="left")
        hi = np.searchsorted(xs, np.asarray(x_new, float), side="right")
        u = (lo + hi) / (2.0 * nn)
        return norm.ppf(np.clip(u, 1.0 / (2 * nn), 1.0 - 1.0 / (2 * nn)))
    Z_ns = np.column_stack([to_ns(Xall[c].values, Xall[c].values) for c in Xall.columns])
    pca = PCA(n_components=k, random_state=42).fit(Z_ns)
    scores = pca.transform(Z_ns)
    resid_var = np.var(Z_ns - pca.inverse_transform(scores), axis=0) + 1e-12
    R_resid = Z_ns - pca.inverse_transform(scores)
    m = styles == style
    mu = scores[m].mean(axis=0)
    cov_s = np.cov(scores[m].T) if m.sum() > 3 else np.zeros((k, k))
    cov_g = np.cov(scores.T)
    cov = lam * cov_s + (1 - lam) * cov_g + np.eye(k) * 1e-6
    rng = np.random.RandomState(seed)
    f = rng.multivariate_normal(mu, cov, size=n)
    e = rng.normal(0, 1, size=(n, Z_ns.shape[1])) * np.sqrt(resid_var)
    Zn = pca.inverse_transform(f) + e
    rows_m = np.flatnonzero(m)
    w_style = min(1.0, int(m.sum()) / 10.0)
    rng_d = np.random.RandomState(seed + 991)
    sc = scores[m]
    for g in range(n):
        d2 = np.linalg.norm(sc - f[g], axis=1)
        nn = np.argsort(d2)[:min(5, int(m.sum()))]
        donor = int(rows_m[int(rng_d.choice(nn))])
        for cols_m, stab in mod_blocks6:
            Zn[g, cols_m] += stab * w_style * R_resid[donor, cols_m]
    Xn = np.empty((n, Z_ns.shape[1]))
    for j, c in enumerate(Xall.columns):
        u = norm.cdf(np.clip(Zn[:, j], -8, 8))
        xs = np.sort(Xall.loc[m, c].values)
        xg = np.sort(Xall[c].values)
        supp = np.unique(np.concatenate([xs, xg]))
        F = 0.7 * (np.searchsorted(xs, supp, side="right") / len(xs)) \
            + 0.3 * (np.searchsorted(xg, supp, side="right") / len(xg))
        Xn[:, j] = np.interp(u, F, supp)
    return fillna_chem(pd.DataFrame(Xn, columns=Xall.columns))

Xb_f = fill_median(X, X)
gen_cfg = {"PCA高斯": gen_pca_gaussian(Xb_f, "Tripel"), "风格自助+抖动": gen_bootstrap("Tripel"),
           "独立边缘(负对照)": gen_indep_marginals("Tripel"), "Copula因子(新)": gen_copula_gaussian(Xb_f, "Tripel"),
           "Copula+模块5校正": gen_copula_corrected(Xb_f, "Tripel")}
rows3 = []
for name, gdf in gen_cfg.items():
    p_none = project(gdf, "none")
    p_full = project(gdf, "full")
    g3 = gate3_over(p_full)
    sf = struct_fidelity(p_full)
    d_med = float(p_full["X2.3.butanedione"].median())
    rows3.append({"生成器": name, "双乙酰中位": round(d_med, 3), "DMS超标": g3["DMS"], "结构失真|Δρ|": sf})
    print(f"  {name}: 双乙酰中位 {round(d_med, 3)}, 缺陷超标 {g3}, 结构失真 {sf}")
print("  (结构失真=生成 vs 真实Tripel 在 109 条共表达边上的 ||ρ_gen|−|ρ_real|| 均值, 越小越好; 真实28款自身为参照)")

print("\n--- 投影逐级消融（双生成器）---")
rows3b = []
for gname, g1df in [("PCA高斯", gen_cfg["PCA高斯"]), ("Copula因子", gen_cfg["Copula因子(新)"])]:
    for stage in ["none", "floors", "envelope", "full"]:
        ps = project(g1df, stage)
        g3 = gate3_over(ps)
        rows3b.append({"生成器": gname, "投影": stage, "双乙酰中位": round(float(ps["X2.3.butanedione"].median()), 3),
                       "DMS超标": g3["DMS"], "双乙酰超标": g3["X2.3.butanedione"], "4VG超标": g3["X4VG"]})
        print(" ", rows3b[-1])
pd.DataFrame(rows3).to_csv(os.path.join(OUT, "an6_生成器对照.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(rows3b).to_csv(os.path.join(OUT, "an6_投影消融.csv"), index=False, encoding="utf-8-sig")

# ====== 4. 超参灵敏度 (k, λ) —— PCA 高斯与 Copula 因子双生成器 ======
print("\n=== 4. 主成分数 k 与协方差混合 λ 灵敏度（双生成器）===")
rows4 = []
for gen_name, gen_fn in [("PCA高斯", lambda k, lam: gen_pca_gaussian(Xb_f, "Tripel", k=k, lam=lam)),
                          ("Copula因子", lambda k, lam: gen_copula_gaussian(Xb_f, "Tripel", k=k, lam=lam))]:
    for k in [5, 10, 20]:
        for lam in [0.0, 0.5, 1.0]:
            g = project(gen_fn(k, lam), "full")
            dev = abs(float(g["ethanol..v.v."].median()) - float(c1.loc[styles == "Tripel", "ethanol..v.v."].median()))
            g3 = gate3_over(g)
            pass3 = all(g3[c] <= {"X2.3.butanedione": 0.564, "DMS": 0.993, "X4VG": 0.1}[c] for c in g3)
            rows4.append({"生成器": gen_name, "k": k, "λ": lam, "乙醇偏差": round(dev, 3), "DMS超标": g3["DMS"], "关3达标": pass3})
            print(" ", rows4[-1])
pd.DataFrame(rows4).to_csv(os.path.join(OUT, "an6_超参灵敏度.csv"), index=False, encoding="utf-8-sig")

# ====== 4b. 模块4 自适应收缩对照（小风格 Faro n=3）======
# 固定 0.7/0.3 vs w_s=n_s/(n_s+τ)，τ=12（Tripel n=28 时恰为 0.7）；PCA 高斯内核、3 seeds×200、投影 full
print("\n=== 4b. 模块4 自适应收缩（Faro n=3）===")
from scipy.spatial.distance import pdist
rows4b = []
m_f = styles == "Faro"
for arm, lam in [("固定 0.7/0.3", 0.7), ("自适应 w_s=n_s/(n_s+12)", 3 / 15)]:
    devs_e, devs_d, divs = [], [], []
    for sd in [1, 2, 3]:
        g = project(gen_pca_gaussian(Xb_f, "Faro", n=200, seed=sd, k=10, lam=lam), "full", style="Faro")
        devs_e.append(abs(float(g["ethanol..v.v."].median()) - float(c1.loc[m_f, "ethanol..v.v."].median())))
        devs_d.append(abs(float(g["X2.3.butanedione"].median()) - float(c1.loc[m_f, "X2.3.butanedione"].median())))
        Zs = ((g[cand] - Xb_f[cand].mean()) / (Xb_f[cand].std() + 1e-9)).fillna(0)
        divs.append(float(pdist(Zs.values).mean()))
    rows4b.append({"臂": arm, "w": round(lam, 3), "乙醇中位|Δ|均值": round(float(np.mean(devs_e)), 3),
                   "双乙酰中位|Δ|均值": round(float(np.mean(devs_d)), 3), "多样性均值": round(float(np.mean(divs)), 3)})
    print(" ", rows4b[-1])
pd.DataFrame(rows4b).to_csv(os.path.join(OUT, "an6_模块4自适应收缩.csv"), index=False, encoding="utf-8-sig")

# ====== 5. 基准核对 ======
print("\n=== 5. 基准核对 ===")
checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))
chk("缺失73格", int(c1[chem].isna().sum().sum()) == 73, str(int(c1[chem].isna().sum().sum())))
chk("基线R²=0.218", abs(float(abl.loc[0, "R2"]) - 0.218) < 0.01, str(abl.loc[0, "R2"]))
chk("DataType 26/24", [int((dt == g).sum()) for g in ["numeric", "categorical"]] == [26, 24], str([int((dt == g).sum()) for g in ["numeric", "categorical"]]))
chk("地板列71", len(floors) == 71, str(len(floors)))
chk("共表达边98(109剔除派生端点)", len(edges) == 98, str(len(edges)))
chk("分类15/30/4/1", [int((grp == g).sum()) for g in ["Aroma", "Taste", "Palate", "Overall"]] == [15, 30, 4, 1], str([int((grp == g).sum()) for g in ["Aroma", "Taste", "Palate", "Overall"]]))
chk("负对照结构失真>PCA", rows3[2]["结构失真|Δρ|"] > rows3[0]["结构失真|Δρ|"], f"{rows3[2]['结构失真|Δρ|']} vs {rows3[0]['结构失真|Δρ|']}")
chk("Copula |Δρ| 不劣于 PCA+0.02", rows3[3]["结构失真|Δρ|"] <= rows3[0]["结构失真|Δρ|"] + 0.02,
    f"{rows3[3]['结构失真|Δρ|']} vs {rows3[0]['结构失真|Δρ|']}")
cop_steady = [r for r in rows4 if r["生成器"] == "Copula因子" and r["λ"] <= 0.5]
chk("Copula λ≤0.5 全 k 关3 稳健", len(cop_steady) == 6 and all(r["关3达标"] for r in cop_steady),
    str([(r["k"], r["λ"], r["关3达标"]) for r in cop_steady]))
chk("Copula+模块5校正臂在列", rows3[4]["生成器"] == "Copula+模块5校正", rows3[4]["生成器"])
chk("模块5 方向与 an4 一致(不改善)", rows3[4]["结构失真|Δρ|"] >= rows3[3]["结构失真|Δρ|"] - 0.002,
    f"corr={rows3[4]['结构失真|Δρ|']} vs bare={rows3[3]['结构失真|Δρ|']}")
chk("模块4 两臂都有数", len(rows4b) == 2, str([(r["臂"], r["乙醇中位|Δ|均值"]) for r in rows4b]))
ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
print("总耗时", round(time.time() - t0, 1), "s")
