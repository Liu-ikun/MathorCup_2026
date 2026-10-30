# -*- coding: utf-8 -*-
"""an5: Q1 加分项——split conformal 预测区间 + leave-one-style-out 风格泛化；末尾 assert 对照基准"""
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
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
derived_r = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]
cand = [c for c in chem if c not in derived_r]
styles = c1["tasting_category_fine"].values
X = c1[cand].copy()
Y = c4[dims]

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

def rf_model():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)

# ====== 1. 随机 70/30 基线复现（对照 an2 的 0.218 协议）======
print("=== 1. 基线复现 ===")
Xf = X.copy()
for c in Xf.columns:
    if Xf[c].isna().any():
        Xf[c] = Xf[c].fillna(Xf[c].median())
idx = np.arange(len(Xf))
tr, te = train_test_split(idx, test_size=0.3, random_state=42)
rf = rf_model()
rf.fit(Xf.values[tr], Y.values[tr])
r2_base = float(np.mean(r2_score(Y.values[te], rf.predict(Xf.values[te]), multioutput="raw_values")))
print("RF(226候选) 70/30 R² =", round(r2_base, 3), "（基准 0.218）")

# ====== 2. split conformal 预测区间 ======
print("\n=== 2. conformal 预测区间 ===")
# 协议: 全局仅用训练折中位数填补（无泄漏）；70% 训练中再切 25% 做校准
tr2, cal = train_test_split(tr, test_size=0.25, random_state=42)
Xm = X.copy()
for c in Xm.columns:
    if Xm[c].isna().any():
        Xm[c] = Xm[c].fillna(Xm.loc[tr2, c].median())
rf2 = rf_model()
rf2.fit(Xm.values[tr2], Y.values[tr2])
resid = np.abs(Y.values[cal] - rf2.predict(Xm.values[cal]))
n_cal = len(cal)
q80 = np.quantile(resid, min(np.ceil((n_cal + 1) * 0.8) / n_cal, 1.0), axis=0, method="higher")
q90 = np.quantile(resid, min(np.ceil((n_cal + 1) * 0.9) / n_cal, 1.0), axis=0, method="higher")
pred_te = rf2.predict(Xm.values[te])
y_te = Y.values[te]
cov80 = np.mean(np.abs(y_te - pred_te) <= q80, axis=0)
cov90 = np.mean(np.abs(y_te - pred_te) <= q90, axis=0)
width90 = 2 * q90
print(f"校准集 n={n_cal}, 测试集 n={len(te)}")
print("池化覆盖率: 名义80% →", round(float(cov80.mean()), 3), "; 名义90% →", round(float(cov90.mean()), 3))
print("90% 区间平均宽度(z) =", round(float(width90.mean()), 3), "; 按维 std 归一后 =", round(float((width90 / Y.std().values).mean()), 3))

r2_te = r2_score(y_te, pred_te, multioutput="raw_values")
layer_file = os.path.join(OUT, "an3_Top3两层答案.csv")
lay = pd.read_csv(layer_file).set_index("dim")["layer"] if os.path.exists(layer_file) else pd.Series("", index=dims)
tab = pd.DataFrame({"dim": dims, "R2": np.round(r2_te, 3), "coverage90": np.round(cov90, 3),
                    "width90_z": np.round(width90, 3), "width90_norm": np.round(width90 / Y.std().values, 3),
                    "layer": [lay.get(d, "") for d in dims]})
tab.to_csv(os.path.join(OUT, "an5_conformal覆盖表.csv"), index=False, encoding="utf-8-sig")
for g, sub in tab.groupby(tab["layer"].str.split("（").str[0]):
    print(f"  [{g or '未分层'}] 平均宽度(归一) {round(float(sub['width90_norm'].mean()), 3)}, 池化覆盖90 {round(float(sub['coverage90'].mean()), 3)}, R²均值 {round(float(sub['R2'].mean()), 3)}")

# ====== 3. leave-one-style-out ======
print("\n=== 3. leave-one-style-out（整风格留出）===")
rows = []
pool_pred = np.zeros_like(Y.values)
pool_seen = np.zeros(len(Y), dtype=bool)
for s in sorted(set(styles)):
    m_te = styles == s
    m_tr = ~m_te
    Xs = X.copy()
    for c in Xs.columns:
        if Xs[c].isna().any():
            Xs[c] = Xs[c].fillna(Xs.loc[m_tr, c].median())
    r = rf_model()
    r.fit(Xs.values[m_tr], Y.values[m_tr])
    p = r.predict(Xs.values[m_te])
    pool_pred[m_te] = p
    pool_seen |= m_te
    mae = float(mean_absolute_error(Y.values[m_te], p))
    mae_base = float(np.mean(np.abs(Y.values[m_te] - Y.values[m_tr].mean(axis=0))))
    # 逐风格 R² 用池化口径（样本×维度展平，基线=训练集各维均值）——n=5 时逐维 R² 会爆炸到 -100 量级
    mse = float(np.mean((Y.values[m_te] - p) ** 2))
    mse_base = float(np.mean((Y.values[m_te] - Y.values[m_tr].mean(axis=0)) ** 2))
    r2s = 1 - mse / mse_base
    rows.append({"style": s, "n": int(m_te.sum()), "R2_pooled": round(r2s, 3),
                 "MAE_z": round(mae, 3), "MAE_base_z": round(mae_base, 3), "skill": round(1 - mae / mae_base, 3)})
loso = pd.DataFrame(rows).sort_values("n")
loso.to_csv(os.path.join(OUT, "an5_LOSO泛化表.csv"), index=False, encoding="utf-8-sig")
print(loso.to_string(index=False))
pool_r2 = float(np.mean(r2_score(Y.values[pool_seen], pool_pred[pool_seen], multioutput="raw_values")))
pool_mae = float(mean_absolute_error(Y.values[pool_seen], pool_pred[pool_seen]))
print("池化(全部风格外预测) R² =", round(pool_r2, 3), "; MAE_z =", round(pool_mae, 3), "（对照随机切分 0.218）")
small = loso[loso["n"] < 10]
print("小风格(n<10)", len(small), "个, 平均 skill =", round(float(small["skill"].mean()), 3), "; 大风格平均 skill =", round(float(loso[loso["n"] >= 10]["skill"].mean()), 3))

# ====== 4. 两张图 ======
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
order = np.argsort(-tab["coverage90"].values)
axes[0].scatter(range(len(dims)), tab["coverage90"].values[order], s=18)
axes[0].axhline(0.9, color="red", ls="--", lw=1)
axes[0].set_xlabel("维度（按覆盖率降序）")
axes[0].set_ylabel("90% 区间经验覆盖率")
axes[0].set_title("conformal 覆盖率 vs 名义 90%")
grp = tab.groupby(tab["layer"].str.split("（").str[0])["width90_norm"].mean()
grp = grp.reindex([g for g in ["稳定", "候选", "不可靠"] if g in grp.index])
axes[1].bar(range(len(grp)), grp.values, color=["#55A868", "#C44E52", "#8172B2"][:len(grp)])
axes[1].set_xticks(range(len(grp)))
axes[1].set_xticklabels(grp.index)
axes[1].set_ylabel("平均区间宽度（按维 std 归一）")
axes[1].set_title("两层答案 vs 不确定性宽度")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "an5_conformal覆盖.png"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(range(len(loso)), loso["skill"].values, color="#4C72B0")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(range(len(loso)))
ax.set_xticklabels([f"{s}\n(n={n})" for s, n in zip(loso["style"], loso["n"])], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("skill = 1 - MAE/MAE_baseline")
ax.set_title("leave-one-style-out：各风格外推能力")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "an5_LOSO泛化.png"), dpi=150)
plt.close(fig)
print("图已存 产物/an5_conformal覆盖.png / an5_LOSO泛化.png")

# ====== 5. 基准核对 ======
print("\n=== 5. 基准核对 ===")
checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))
chk("缺失73格", int(c1[chem].isna().sum().sum()) == 73, str(int(c1[chem].isna().sum().sum())))
chk("维数50", len(dims) == 50, str(len(dims)))
chk("候选特征226", len(cand) == 226, str(len(cand)))
chk("基线R²=0.218", abs(r2_base - 0.218) < 0.01, f"{r2_base:.3f}")
chk("Tripel n=28", int((styles == "Tripel").sum()) == 28, str(int((styles == "Tripel").sum())))
chk("Faro n=3", int((styles == "Faro").sum()) == 3, str(int((styles == "Faro").sum())))
chk("风格数22", len(set(styles)) == 22, str(len(set(styles))))
chk("覆盖90∈(0,1]", bool(np.all((cov90 > 0) & (cov90 <= 1))), f"min {cov90.min():.2f} max {cov90.max():.2f}")
ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
print("总耗时", round(time.time() - t0, 1), "s")
