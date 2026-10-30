# -*- coding: utf-8 -*-
"""验1: 缺失量独立复检——从 1.csv 重新统计缺失格/列/行与 Top4，对照基准数字.md B 节。"""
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
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]

checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

miss = c1[chem].isna().sum()
chk("缺失 73 格", int(miss.sum()) == 73, str(int(miss.sum())))
chk("缺失 9 列", int((miss > 0).sum()) == 9, str(int((miss > 0).sum())))
chk("缺失 63 行", int(c1[chem].isna().any(axis=1).sum()) == 63, str(int(c1[chem].isna().any(axis=1).sum())))
top4 = miss[miss > 0].sort_values(ascending=False).head(4).to_dict()
BASE_TOP4 = {"amyl.acetate": 27, "aroma_hops_sum": 13, "methylpyrazine": 12, "X2.3.butanedione": 9}
chk("Top4 逐列一致", top4 == BASE_TOP4, str(top4))
chk("beer_id 唯一 250", int(c1["beer_id"].nunique()) == 250, str(int(c1["beer_id"].nunique())))

ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
