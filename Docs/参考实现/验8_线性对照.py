# -*- coding: utf-8 -*-
"""验8: 线性对照独立复检——不复用 an7 中间结果，从 1.csv/4.csv 重算 LR/Ridge，对照基准数字.md D7。"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"
c1 = pd.read_csv(os.path.join(P, "1.csv"))
c4 = pd.read_csv(os.path.join(P, "4.csv"), index_col=0)
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
derived = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]

X = c1[chem].copy()
for c in X.columns:
    if X[c].isna().any():
        X[c] = X[c].fillna(X[c].median())
X_nd = X.drop(columns=derived)
Y = c4[dims]

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

idx = np.arange(len(X))
tr, te = train_test_split(idx, test_size=0.3, random_state=42)

def ev(model, Xx):
    model.fit(Xx.values[tr], Y.values[tr])
    return r2_score(Y.values[te], model.predict(Xx.values[te]), multioutput="raw_values")

rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf_r2 = ev(rf, X)
lr_r2 = ev(LinearRegression(), X)
ridge_r2 = ev(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))), X)
ridge_nd_r2 = ev(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))), X_nd)

checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

chk("RF 231 R2 0.212", abs(round(float(np.mean(rf_r2)), 3) - 0.212) < 0.005, str(round(float(np.mean(rf_r2)), 3)))
chk("LR 裸 OLS 均值 -39158（发散量级）", abs(float(np.mean(lr_r2)) + 39158) < 50, str(round(float(np.mean(lr_r2)), 1)))
chk("Ridge 231 均值 -10.575", abs(round(float(np.mean(ridge_r2)), 3) - (-10.575)) < 0.05, str(round(float(np.mean(ridge_r2)), 3)))
chk("Ridge 231 中位 -2.887", abs(round(float(np.median(ridge_r2)), 3) - (-2.887)) < 0.05, str(round(float(np.median(ridge_r2)), 3)))
chk("Ridge 231 正R2 维数 8", int((ridge_r2 > 0).sum()) == 8, str(int((ridge_r2 > 0).sum())))
chk("Ridge 226 均值 -10.884", abs(round(float(np.mean(ridge_nd_r2)), 3) - (-10.884)) < 0.05, str(round(float(np.mean(ridge_nd_r2)), 3)))
chk("结论口径：线性（裸 OLS 发散、Ridge 均值/中位均负）远逊 RF 0.212",
    float(np.mean(ridge_r2)) < 0 and float(np.mean(rf_r2)) > 0.2, "")

ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("验8 线性对照:", "ALL PASS" if ok else "FAIL")
