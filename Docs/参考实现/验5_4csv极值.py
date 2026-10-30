# -*- coding: utf-8 -*-
"""验5: 4.csv 极值独立复检——z 空间极值/离群格数/mean,std 范围/与 Trained panel R_name 1:1，对照基准数字.md B/D2 节。"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"
c4 = pd.read_csv(os.path.join(P, "4.csv"))
sn = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory names")
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]

checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

tp = set(sn.loc[sn["dataset"] == "Trained panel", "R_name"].dropna())
chk("50 维 = Trained panel R_name 1:1", len(dims) == 50 and set(dims) == tp, f"{len(dims)}")
v = c4[dims].values
chk("min -2.15", abs(round(float(np.nanmin(v)), 2) - (-2.15)) < 0.005, str(round(float(np.nanmin(v)), 2)))
chk("max 6.17", abs(round(float(np.nanmax(v)), 2) - 6.17) < 0.005, str(round(float(np.nanmax(v)), 2)))
chk("|z|>3 共 22 格", int((np.abs(v) > 3).sum()) == 22, str(int((np.abs(v) > 3).sum())))
st = c4[dims].agg(["mean", "std"]).T
chk("mean 范围 -0.049~0.063", round(float(st["mean"].min()), 3) == -0.049 and round(float(st["mean"].max()), 3) == 0.063,
    f"{round(float(st['mean'].min()), 3)}~{round(float(st['mean'].max()), 3)}")
chk("std 范围 0.37~0.86", round(float(st["std"].min()), 2) == 0.37 and round(float(st["std"].max()), 2) == 0.86,
    f"{round(float(st['std'].min()), 3)}~{round(float(st['std'].max()), 3)}")

ok = True
for name, st_, detail in checks:
    print(f"  [{st_}] {name}: {detail}")
    ok = ok and st_ == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
