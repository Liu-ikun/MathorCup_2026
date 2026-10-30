# -*- coding: utf-8 -*-
"""A题数据深挖：缺失/地板/派生列/标签/共线/阈值/基线"""
import warnings, os, re
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"

c1 = pd.read_csv(os.path.join(P, "1.csv"))
c2 = pd.read_csv(os.path.join(P, "2.csv"), index_col=0)
c4 = pd.read_csv(os.path.join(P, "4.csv"))
c5 = pd.read_csv(os.path.join(P, "5.csv"), index_col=0)
c6 = pd.read_csv(os.path.join(P, "6.csv"), index_col=0)
c7 = pd.read_csv(os.path.join(P, "7.csv"))

chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
print("=== 1. 1.csv 基本 ===")
print("shape", c1.shape, "chem cols", len(chem))
miss = c1[chem].isna().sum()
print("缺失格总数", int(miss.sum()), "含缺失列数", int((miss > 0).sum()), "含缺失行数", int(c1[chem].isna().any(axis=1).sum()))
print("缺失 Top8:", miss[miss > 0].sort_values(ascending=False).head(8).to_dict())

print("\n=== 2. 地板值(检出限填充) ===")
floors = []
for c in chem:
    s = c1[c].dropna()
    vc = s.value_counts()
    if len(vc) and vc.iloc[0] >= 30 and s.nunique() > 5:
        floors.append((c, float(vc.index[0]), int(vc.iloc[0]), round(float((s == vc.index[0]).mean()), 3)))
floors.sort(key=lambda x: -x[2])
print("疑似地板列数:", len(floors))
for f in floors[:12]:
    print("  ", f)

print("\n=== 3. 派生列一致性 ===")
ester_cols = [c for c in chem if re.search(r"ethyl|acetate|octanoate|decanoate|hexanoate|propionate|butyrate|isovalerate|caprylate", c.lower()) and "sum" not in c.lower()]
print("酯类候选列数", len(ester_cols))
rowsum = c1[ester_cols].fillna(0).sum(axis=1)
print("corr(esters_sum, 酯类行和) =", round(float(c1["esters_sum"].corr(rowsum)), 4))
print("corr(esters_sum, ethyl_acetate) =", round(float(c1["esters_sum"].corr(c1["ethyl_acetate"])), 4))
kcal_like = np.log10(7 * np.power(10, c1["ethanol..v.v."].fillna(0).clip(-2, 3)) + 4 * np.power(10, c1["GFS"].fillna(-3).clip(-10, 5)) + 1e-12)
print("corr(kcalperc, log10(7*10^ethanol+4*10^GFS)) =", round(float(c1["kcalperc"].corr(kcal_like)), 4))
sulf_cols = [c for c in chem if c in ("CS2", "DES", "DMS", "H2S", "MeSH", "SO2.mg.L.", "GFS")]
print("硫化物列:", sulf_cols, "corr(sulfur_sum, 行和)=", round(float(c1["sulfur_sum"].corr(c1[sulf_cols].fillna(0).sum(axis=1))), 4))

print("\n=== 4. 风格分布 ===")
vc = c1["tasting_category_fine"].value_counts()
print("风格数", len(vc), "; n<10 的风格:", vc[vc < 10].to_dict())
print("目标风格:", {k: int(vc.get(k, 0)) for k in ["Tripel", "Kriek", "Lambic", "Pils/Lager"]})

print("\n=== 5. 4.csv 标签 ===")
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
print("维数", len(dims))
st = c4[dims].agg(["mean", "std", "min", "max"]).T
print("mean 范围", round(st["mean"].min(), 3), "~", round(st["mean"].max(), 3))
print("std 范围", round(st["std"].min(), 3), "~", round(st["std"].max(), 3))
print("min/max 范围", round(st["min"].min(), 2), "/", round(st["max"].max(), 2))

# 每维与化学的最大 |Spearman|
X = c1[chem].copy()
for c in X.columns:
    if X[c].isna().any():
        X[c] = X[c].fillna(X[c].median())
merged = pd.concat([X.reset_index(drop=True), c4[dims].reset_index(drop=True)], axis=1)
spear = merged.corr(method="spearman").loc[dims, chem]
maxabs = spear.abs().max(axis=1).sort_values(ascending=False)
print("各感官维 max|rho(化学)| Top8:")
for d, v in maxabs.head(8).items():
    top_c = spear.loc[d].abs().idxmax()
    print(f"   {d}: {v:.3f}  ({top_c})")
print("各感官维 max|rho| Bottom5:")
for d, v in maxabs.tail(5).items():
    print(f"   {d}: {v:.3f}")
print("max|rho|>0.6 的维数:", int((maxabs > 0.6).sum()), "; >0.5:", int((maxabs > 0.5).sum()))

print("\n=== 6. 快速基线(RF 70/30, 验证 R² 天花板) ===")
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
rng = np.random.RandomState(42)
idx = np.arange(len(X))
tr, te = train_test_split(idx, test_size=0.3, random_state=42)
Y = c4[dims].values
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(X.values[tr], Y[tr])
pred = rf.predict(X.values[te])
r2s = r2_score(Y[te], pred, multioutput="raw_values")
print("multi-output 平均 R² =", round(float(np.mean(r2s)), 3))
order = np.argsort(-r2s)
print("最好5维:", [(dims[i], round(float(r2s[i]), 3)) for i in order[:5]])
print("最差5维:", [(dims[i], round(float(r2s[i]), 3)) for i in order[-5:]])

print("\n=== 7. 2.csv 共线结构 ===")
print("2.csv vs 1.csv Spearman 是否一致(抽查 5 对):")
pairs = [("Ethanol", "ethanol..v.v."), ("Diacetyl", "X2.3.butanedione"), ("4-vinylguaiacol", "X4VG"),
         ("DMS", "DMS"), ("E-2-nonenal", "X.E..2.nonenal"), ("Iso-alpha acids", "bitterness")]
for n2, n1 in pairs:
    if n2 in c2.columns and n1 in c1.columns:
        r2v = float(c2.loc[n2, "Ethanol"]) if n2 != "Ethanol" else 1.0
        x, y = c1["ethanol..v.v."], c1[n1]
        ok = x.notna() & y.notna()
        r1 = float(pd.Series(x[ok]).corr(pd.Series(y[ok]), method="spearman"))
        # 2.csv 中该对的值
        r2val = float(c2.loc[n2, "Ethanol"])
        print(f"   {n2}<->{n1}: 1.csv算得rho(ethanol)={r1:.3f}  2.csv表值={r2val:.3f}")
# 酯类簇
cluster = ["Ethyl acetate", "Ethyl hexanoate", "Ethyl octanoate", "Ethyl decanoate", "Isoamyl acetate", "Total ester compounds"]
present = [c for c in cluster if c in c2.columns]
print("酯类簇相关(2.csv):")
print(c2.loc[present, present].round(2).to_string())

print("\n=== 8. 6.csv 预览 Top-3 (每维) 与 4.csv 重算对照 ===")
sens = list(c6.columns)
print("6.csv shape", c6.shape)
# 抽 3 个维度对比 6.csv 表值与从 1/4 重算的 spearman
for d in ["Bitterness", "Alcohol", "Acidity"]:
    if d not in sens:
        continue
    col = c6[d].abs().sort_values(ascending=False)
    print(f"  {d} Top3 (6.csv):", [(k, round(float(c6.loc[k, d]), 3)) for k in col.head(3).index])
# 重算一致性：随机抽 10 个 (chem, sensory) 对
if "Ethanol" in c6.index:
    checks = 0; maxdiff = 0
    idxs = list(c6.index)
    for name in idxs[:40]:
        if name not in c1.columns:
            continue
        d = sens[0]
        x = c1[name]; y = c4[d] if d in c4.columns else None
        if y is None:
            continue
        ok = x.notna()
        rv = float(pd.Series(x[ok]).corr(pd.Series(y[ok.values]), method="spearman"))
        tv = float(c6.loc[name, d])
        if not np.isnan(tv):
            maxdiff = max(maxdiff, abs(rv - tv)); checks += 1
    print(f"  6.csv 与重算 Spearman 抽查 {checks} 对, max|diff|={maxdiff:.4f}")

print("\n=== 9. 7.csv vs 4.csv ===")
d7 = [c for c in c7.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
print("7.csv 维数", len(d7), "全空列:", [c for c in d7 if c7[c].isna().all()])
common = [c for c in d7 if c in dims]
print("与 4.csv 同名维数", len(common))
if common:
    corrs = {}
    for d in common:
        ok = c7[d].notna() & c4[d].notna()
        if ok.sum() > 50:
            corrs[d] = float(c7[d][ok].corr(c4[d][ok], method="spearman"))
    s = pd.Series(corrs).sort_values()
    print("rho(7,4) 最低5:", s.head(5).round(3).to_dict())
    print("rho(7,4) 最高5:", s.tail(5).round(3).to_dict())

print("\n=== 10. 8.xlsx 阈值 vs 缺陷化合物 ===")
thr = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory thresholds")
print("阈值表列:", list(thr.columns), "行数", len(thr), "有阈值行:", int(thr.iloc[:, 7].notna().sum() if thr.shape[1] > 7 else 0))
key = thr[thr["chemical_name"].astype(str).str.contains("Diacetyl|Dimethyl|vinyl|nonenal|Stale|stale|DMS|Butanedione|butanedione", case=False, na=False)]
cols_show = [c for c in ["chemical_name", "chemical_name_short", "unit", "calibrated", thr.columns[7]] if c in thr.columns]
print(key[cols_show].to_string())
cal = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Calibrated chemical dataset")
print("校准表 shape", cal.shape)
print("DONE")
