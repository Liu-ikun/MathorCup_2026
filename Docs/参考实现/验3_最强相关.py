# -*- coding: utf-8 -*-
"""验3: 最强相关独立复检——4.csv 感官维 × 1.csv 化学列 Spearman 逐维 max|rho|，对照基准数字.md D 节锚点。"""
import os, warnings
warnings.filterwarnings("ignore")
import pandas as pd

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
merged = pd.concat([X.reset_index(drop=True), c4[dims].reset_index(drop=True)], axis=1)
spear = merged.corr(method="spearman").loc[dims, chem]
maxabs = spear.abs().max(axis=1)

checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

def anchor(dim, expect_rho, expect_top):
    top = spear.loc[dim].abs().idxmax()
    rho = float(spear.loc[dim, top])
    chk(f"{dim} max|rho| {expect_rho}", abs(round(rho, 3) - expect_rho) < 0.005, f"{round(rho, 3)}")
    chk(f"{dim} top chem = {expect_top}", top == expect_top, top)

anchor("alcohol", 0.817, "ethanol..v.v.")   # 乙醇↔酒精感
anchor("body", 0.719, "ethanol..v.v.")      # 乙醇↔酒体
anchor("bitternes", 0.682, "bitterness")    # 苦味物质↔苦味（维名拼写缺 r，见基准数字.md D3）
chk("coriander max|rho| 0.238", abs(round(float(maxabs["coriander"]), 3) - 0.238) < 0.005, str(round(float(maxabs["coriander"]), 3)))
chk("t2n max|rho| 0.214", abs(round(float(maxabs["t2n"]), 3) - 0.214) < 0.005, str(round(float(maxabs["t2n"]), 3)))
chk("esters flower≈0.2", round(float(maxabs["A_esters_flower"]), 1) == 0.2, str(round(float(maxabs["A_esters_flower"]), 3)))
chk("esters fruity≈0.2", round(float(maxabs["A_esters_fruity"]), 1) == 0.2, str(round(float(maxabs["A_esters_fruity"]), 3)))

ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
