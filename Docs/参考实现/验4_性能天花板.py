# -*- coding: utf-8 -*-
"""验4: 性能天花板独立复检——RF 70/30 多输出基线与逐维 R2，对照基准数字.md D 节（协议: 200树, leaf2, seed42, 含5派生列）。"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"
c1 = pd.read_csv(os.path.join(P, "1.csv"))
c4 = pd.read_csv(os.path.join(P, "4.csv"))
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]

X = c1[chem].copy()
for c in X.columns:
    if X[c].isna().any():
        X[c] = X[c].fillna(X[c].median())
Y = c4[dims].values
tr, te = train_test_split(np.arange(len(X)), test_size=0.3, random_state=42)
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(X.values[tr], Y[tr])
r2s = r2_score(Y[te], rf.predict(X.values[te]), multioutput="raw_values")
per = dict(zip(dims, r2s))

checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

chk("多输出 R2 = 0.212", abs(round(float(np.mean(r2s)), 3) - 0.212) < 0.005, str(round(float(np.mean(r2s)), 3)))
for d, v in [("acetic", 0.817), ("acidity", 0.759), ("alcohol", 0.643), ("lactic", 0.607),
             ("stale_hops", -0.015), ("diacetyl", -0.022), ("overall", -0.033)]:
    chk(f"{d} R2 {v}", abs(round(float(per[d]), 3) - v) < 0.005, str(round(float(per[d]), 3)))

ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
