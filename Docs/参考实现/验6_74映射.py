# -*- coding: utf-8 -*-
"""验6: 7↔4 映射独立复检——8.xlsx CleanName_Paper 对齐（Trained panel × Ratebeer），对照基准数字.md D 节。
协议: merge on CleanName_Paper + drop_duplicates 保首行（A_*↔aroma_* 语义对），Spearman，n>50。"""
import os, warnings
warnings.filterwarnings("ignore")
import pandas as pd

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"
sn = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory names")
c4 = pd.read_csv(os.path.join(P, "4.csv"))
c7 = pd.read_csv(os.path.join(P, "7.csv"))

checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

pan = sn[sn["dataset"] == "Trained panel"].dropna(subset=["CleanName_Paper"])
rb = sn[sn["dataset"] == "Ratebeer"].dropna(subset=["CleanName_Paper"])
m = pan[["CleanName_Paper", "R_name"]].merge(rb[["CleanName_Paper", "R_name"]], on="CleanName_Paper", suffixes=("_p", "_r"))
m = m.drop_duplicates("CleanName_Paper")
chk("可对齐维度 29", len(m) == 29, str(len(m)))
res = {}
for _, r in m.iterrows():
    dp, dr = r["R_name_p"], r["R_name_r"]
    if dp in c4.columns and dr in c7.columns:
        ok = c7[dr].notna() & c4[dp].notna()
        if ok.sum() > 50:
            res[r["CleanName_Paper"]] = float(c7.loc[ok, dr].corr(c4.loc[ok, dp], method="spearman"))
s = pd.Series(res).sort_values()
chk("中位 rho 0.223", abs(round(float(s.median()), 3) - 0.223) < 0.005, f"{round(float(s.median()), 3)} (n={len(s)})")
chk("最低 Malt - grain -0.003", s.index[0] == "Malt - grain" and abs(round(float(s.iloc[0]), 3) - (-0.003)) < 0.005,
    f"{s.index[0]} {round(float(s.iloc[0]), 3)}")
chk("次低 Esters - fruity 0.005", abs(round(float(s["Esters - fruity"]), 3) - 0.005) < 0.005,
    str(round(float(s["Esters - fruity"]), 3)))
chk("最高 Alcohol 0.699", s.index[-1] == "Alcohol" and abs(round(float(s.iloc[-1]), 3) - 0.699) < 0.005,
    f"{s.index[-1]} {round(float(s.iloc[-1]), 3)}")
chk("次高 Bitterness 0.645", abs(round(float(s["Bitterness"]), 3) - 0.645) < 0.005, str(round(float(s["Bitterness"]), 3)))

ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
