# -*- coding: utf-8 -*-
"""an2: 0-6 可辨识性数值论证 + 映射无关评估 + 换算敏感性；末尾 assert 对照 验证\\基准数字.md"""
import warnings, os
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

c1 = pd.read_csv(os.path.join(P, "1.csv"))
c4 = pd.read_csv(os.path.join(P, "4.csv"), index_col=0)
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
derived = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]

# ====== 1. 量纲审计：4.csv 不是 0-6 ======
Y = c4[dims]
audit = pd.DataFrame({"mean": Y.mean(), "std": Y.std(), "min": Y.min(), "max": Y.max()})
n_out3 = int((Y.abs() > 3).sum().sum())
print("=== 1. 4.csv 量纲审计 ===")
print("mean 范围", round(audit["mean"].min(), 3), "~", round(audit["mean"].max(), 3))
print("std 范围", round(audit["std"].min(), 3), "~", round(audit["std"].max(), 3))
print("全局 min/max", round(float(Y.min().min()), 2), "/", round(float(Y.max().max()), 2), "; |z|>3 格数", n_out3)
audit.to_csv(os.path.join(OUT, "an2_量纲审计.csv"), encoding="utf-8-sig")

# ====== 2. 不可辨识性：同一 z 对应无穷多个合法 0-6 原分 ======
print("\n=== 2. 不可辨识性数值论证 ===")
zmin, zmax = float(Y.min().min()), float(Y.max().max())
scen = [("μ=3.0, σ=1.0", 3.0, 1.0), ("μ=2.5, σ=0.8", 2.5, 0.8), ("μ=3.5, σ=0.5", 3.5, 0.5)]
rows = []
for z in [-2.0, 0.0, 1.0, 3.0]:
    row = {"z": z}
    for name, mu, sg in scen:
        row[name] = round(mu + sg * z, 2)
    rows.append(row)
demo = pd.DataFrame(rows)
print(demo.to_string(index=False))
feas = []
for sg in [0.3, 0.5, 0.8, 1.0, 1.5]:
    mu_lo = -sg * zmin
    mu_hi = 6 - sg * zmax
    feas.append({"sigma": sg, "mu_min": round(mu_lo, 2), "mu_max": round(mu_hi, 2),
                 "mu_valid": bool(mu_hi > mu_lo)})
fdf = pd.DataFrame(feas)
fdf["mu_valid"] = fdf["mu_max"] > fdf["mu_min"]
print("可行 (μ,σ) 区间（把全体 z 映进 [0,6] 的参数）:")
print(fdf.to_string(index=False))
print("→ 可行 (μ,σ) 是二维区域中的连续段（如 σ=0.5 时 μ∈[1.08,2.91]）：逆映射是假设族，不是可估计量")

# ====== 3. RF 基线（复刻 an1 协议）+ 映射无关评估 ======
print("\n=== 3. RF 基线与映射无关评估 ===")
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

X_all = c1[chem].copy()
for c in X_all.columns:
    if X_all[c].isna().any():
        X_all[c] = X_all[c].fillna(X_all[c].median())
X_no_der = X_all.drop(columns=derived)

idx = np.arange(len(X_all))
tr, te = train_test_split(idx, test_size=0.3, random_state=42)

def rf_eval(X):
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf.fit(X.values[tr], Y.values[tr])
    pred = rf.predict(X.values[te])
    r2s = r2_score(Y.values[te], pred, multioutput="raw_values")
    return rf, pred, r2s

rf, pred, r2s = rf_eval(X_all)
_, pred_nd, r2s_nd = rf_eval(X_no_der)
print("含派生列  R²均值 =", round(float(np.mean(r2s)), 3))
print("剔除派生  R²均值 =", round(float(np.mean(r2s_nd)), 3), "（泄漏敏感性预览）")

cat = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory names")
cat = cat[cat["dataset"] == "Trained panel"].set_index("R_name")["Category_Paper"]
for g in ["Aroma", "Taste", "Palate", "Overall"]:
    gdims = [d for d in dims if cat.get(d) == g]
    gi = [dims.index(d) for d in gdims]
    print(f"  {g}({len(gdims)}维) R²均值 = {round(float(np.mean(r2s[gi])), 3)}")

# ====== 4. 三种候选映射 + 敏感性 ======
print("\n=== 4. 候选映射敏感性 ===")
y_true_te = Y.values[te]
zt = Y.values[tr]

def m_tscore(z):  # 假设原始分 ~ (3,1)
    return np.clip(3.0 + z, 0, 6)

def m_quant(z):   # 分位数锚定：训练真值 p5→0.5, p95→5.5
    lo, hi = np.percentile(zt, [5, 95])
    return np.clip(0.5 + (z - lo) / (hi - lo) * 5.0, 0, 6)

def m_rank(z):    # 排名线性：测试集内按列排名 → [0.3, 5.7]
    out = np.zeros_like(z)
    for j in range(z.shape[1]):
        r = pd.Series(z[:, j]).rank().values
        out[:, j] = 0.3 + (r - 1) / (len(r) - 1) * 5.4
    return out

maps = {"T分数": m_tscore, "分位数锚定": m_quant, "排名线性": m_rank}
mapped = {k: f(pred) for k, f in maps.items()}
sp_true = np.array([spearmanr(pred[:, j], y_true_te[:, j]).statistic for j in range(pred.shape[1])])
report = []
for k, mp in mapped.items():
    sp = np.array([spearmanr(mp[:, j], y_true_te[:, j]).statistic for j in range(mp.shape[1])])
    pr_ = np.array([np.corrcoef(mp[:, j], y_true_te[:, j])[0, 1] for j in range(mp.shape[1])])
    report.append({"mapping": k, "score_min": round(float(mp.min()), 2), "score_max": round(float(mp.max()), 2),
                   "Spearman均值": round(float(np.nanmean(sp)), 4), "Pearson均值": round(float(np.nanmean(pr_)), 4)})
rep = pd.DataFrame(report)
print(rep.to_string(index=False))
d12 = np.array([spearmanr(mapped["T分数"][:, j], mapped["分位数锚定"][:, j]).statistic for j in range(pred.shape[1])])
d13 = np.array([spearmanr(mapped["T分数"][:, j], mapped["排名线性"][:, j]).statistic for j in range(pred.shape[1])])
print("映射间啤酒排名一致性: rho(T,分位) =", round(float(np.nanmean(d12)), 4), "; rho(T,排名) =", round(float(np.nanmean(d13)), 4))
rep.to_csv(os.path.join(OUT, "an2_映射敏感性.csv"), encoding="utf-8-sig")

# top-10 啤酒重合
top_sets = {}
for k, mp in mapped.items():
    score = mp.mean(axis=1)
    top_sets[k] = set(np.argsort(-score)[:10])
for a in maps:
    for b in maps:
        if a < b:
            inter = len(top_sets[a] & top_sets[b])
            print(f"top-10 重合 {a}∩{b} = {inter}/10")

# ====== 5. assert 对照基准数字.md ======
print("\n=== 5. 基准核对 ===")
checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

miss = int(c1[chem].isna().sum().sum())
chk("缺失73格", miss == 73, f"实际 {miss}")
chk("4.csv min -2.15", abs(float(Y.min().min()) + 2.15) < 0.01, f"{float(Y.min().min()):.2f}")
chk("4.csv max 6.17", abs(float(Y.max().max()) - 6.17) < 0.01, f"{float(Y.max().max()):.2f}")
chk("|z|>3 = 22", n_out3 == 22, f"实际 {n_out3}")
chk("std 0.37~0.86", abs(audit['std'].min() - 0.37) < 0.02 and abs(audit['std'].max() - 0.86) < 0.02,
    f"{audit['std'].min():.2f}~{audit['std'].max():.2f}")
chk("RF R²≈0.212", abs(float(np.mean(r2s)) - 0.212) < 0.02, f"实际 {float(np.mean(r2s)):.3f}")
al_idx, et_idx = dims.index("alcohol"), chem.index("ethanol..v.v.")
rv = float(pd.Series(c1["ethanol..v.v."].values).corr(pd.Series(c4["alcohol"].values), method="spearman"))
chk("alcohol↔ethanol 0.817", abs(rv - 0.817) < 0.01, f"实际 {rv:.3f}")
chk("排名映射不变性", float(np.nanmean(d12)) > 0.999 and float(np.nanmean(d13)) > 0.999,
    f"{float(np.nanmean(d12)):.4f}/{float(np.nanmean(d13)):.4f}")
ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
