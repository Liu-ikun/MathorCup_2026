# -*- coding: utf-8 -*-
"""验2: 缺陷超标数独立复检——8.xlsx 校准原值 vs Sensory thresholds 阈值，对照基准数字.md E 节。"""
import os, warnings
warnings.filterwarnings("ignore")
import pandas as pd

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"
cal = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Calibrated chemical dataset")
thr = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory thresholds")
th = dict(zip(thr["field_name_R"], thr["threshold_mean"]))

checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

chk("校准表 250 行", len(cal) == 250, str(len(cal)))
chk("双乙酰超标 112 (>0.299 mg/L)", int((cal["X2.3.butanedione"] > th["X2.3.butanedione"]).sum()) == 112,
    str(int((cal["X2.3.butanedione"] > th["X2.3.butanedione"]).sum())))
chk("DMS 超标 168 (>17.25 ug/L)", int((cal["DMS"] > th["DMS"]).sum()) == 168,
    str(int((cal["DMS"] > th["DMS"]).sum())))
chk("4VG 超标 16 (>0.2063 mg/L)", int((cal["X4VG"] > th["X4VG"]).sum()) == 16,
    str(int((cal["X4VG"] > th["X4VG"]).sum())))
chk("阈值值本身 (0.299/17.25/0.2063)",
    round(th["X2.3.butanedione"], 3) == 0.299 and round(th["DMS"], 2) == 17.25 and round(th["X4VG"], 4) == 0.2063,
    f"{th['X2.3.butanedione']:.6f}/{th['DMS']:.2f}/{th['X4VG']:.6f}")
t2n = cal["X.E..2.nonenal"]
chk("t2n 无阈值", pd.isna(th["X.E..2.nonenal"]), str(th["X.E..2.nonenal"]))
chk("t2n 中位 0.012 / 最大 14.9", round(float(t2n.median()), 3) == 0.012 and round(float(t2n.max()), 1) == 14.9,
    f"{float(t2n.median()):.4f}/{float(t2n.max()):.2f}")

ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
