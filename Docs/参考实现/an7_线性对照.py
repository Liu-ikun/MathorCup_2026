# -*- coding: utf-8 -*-
"""an7: 线性对照（LR）实测——RF 同协议下的负证据锚点；末尾 assert 对照 验证\\基准数字.md。
动机：深度分析报告写过"树模型远好于线性（LR R²=−4）"但无脚本产出，本脚本补登记链。"""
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

X_all = c1[chem].copy()
for c in X_all.columns:
    if X_all[c].isna().any():
        X_all[c] = X_all[c].fillna(X_all[c].median())
X_nd = X_all.drop(columns=derived)
Y = c4[dims]

# 与 an1/an2 基线完全同协议：70/30、seed 42、全局列中位数填补
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

idx = np.arange(len(X_all))
tr, te = train_test_split(idx, test_size=0.3, random_state=42)

def eval_model(model, X):
    model.fit(X.values[tr], Y.values[tr])
    pred = model.predict(X.values[te])
    r2s = r2_score(Y.values[te], pred, multioutput="raw_values")
    return pred, r2s

def lr_eval(X):
    return eval_model(LinearRegression(), X)

def ridge_eval(X):
    # 标准化 + 岭（alpha 由训练折内 5 折 CV 选）：n<p 时公平的线性对照
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    return eval_model(m, X)

rf231 = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf226 = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
_, rf_r2 = eval_model(rf231, X_all)
_, rf_nd_r2 = eval_model(rf226, X_nd)
_, lr_r2 = lr_eval(X_all)
_, lr_nd_r2 = lr_eval(X_nd)
_, ridge_r2 = ridge_eval(X_all)
_, ridge_nd_r2 = ridge_eval(X_nd)

print("=== RF 协议复现（锚点，应≈0.212/0.218）===")
print("RF 231 含派生  R²均值 =", round(float(np.mean(rf_r2)), 3))
print("RF 226 剔派生  R²均值 =", round(float(np.mean(rf_nd_r2)), 3))
print("=== LR 裸 OLS（n<p，欠定，数值发散）===")
print("LR 231 含派生  R²均值 =", round(float(np.mean(lr_r2)), 1))
print("LR 226 剔派生  R²均值 =", round(float(np.mean(lr_nd_r2)), 1))
print("=== Ridge 线性对照（标准化+L2，公平口径）===")
print("Ridge 231 含派生  R²均值 =", round(float(np.mean(ridge_r2)), 3), "中位 =", round(float(np.median(ridge_r2)), 3),
      "正R²维数 =", int((ridge_r2 > 0).sum()))
print("Ridge 226 剔派生  R²均值 =", round(float(np.mean(ridge_nd_r2)), 3), "中位 =", round(float(np.median(ridge_nd_r2)), 3),
      "正R²维数 =", int((ridge_nd_r2 > 0).sum()))

per = pd.DataFrame({"dim": dims, "LR_R2_231": lr_r2, "LR_R2_226": lr_nd_r2,
                    "Ridge_R2_231": ridge_r2, "Ridge_R2_226": ridge_nd_r2})
per = per.sort_values("Ridge_R2_226")
per.to_csv(os.path.join(OUT, "an7_线性对照.csv"), index=False, encoding="utf-8-sig")
print("\nRidge 逐维最好 5 维:")
print(per.tail(5).to_string(index=False))
print("Ridge 逐维最差 5 维:")
print(per.head(5).to_string(index=False))

# ====== assert 对照 验证\\基准数字.md（登记链收口）======
ok = True
def chk(name, cond, detail):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}: {detail}")
    ok = ok and cond

print("\n=== assert ===")
chk("RF 231 R²=0.212", abs(round(float(np.mean(rf_r2)), 3) - 0.212) < 0.005, str(round(float(np.mean(rf_r2)), 3)))
chk("RF 226 R²=0.218", abs(round(float(np.mean(rf_nd_r2)), 3) - 0.218) < 0.005, str(round(float(np.mean(rf_nd_r2)), 3)))
chk("LR 裸 OLS 发散（R²<-1000，≈−4 不成立）", float(np.mean(lr_r2)) < -1000, str(round(float(np.mean(lr_r2)), 1)))
chk("Ridge 231 均值 R²<0（线性显著劣于 RF）", float(np.mean(ridge_r2)) < 0, str(round(float(np.mean(ridge_r2)), 3)))
chk("Ridge 231 中位 R²<0.212", float(np.median(ridge_r2)) < 0.212, str(round(float(np.median(ridge_r2)), 3)))
chk("Ridge 正R²维数<50（多数维线性不行）", int((ridge_r2 > 0).sum()) < 50, str(int((ridge_r2 > 0).sum())))
print("ALL PASS" if ok else "FAIL")
