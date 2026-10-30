# -*- coding: utf-8 -*-
"""an3: Q2 共表达社区 + 三方法Top-3(Jaccard) + bootstrap稳定性 + 两层答案；末尾 assert 对照基准"""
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
c2 = pd.read_csv(os.path.join(P, "2.csv"), index_col=0)
c4 = pd.read_csv(os.path.join(P, "4.csv"), index_col=0)
thr = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory thresholds")
sn = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory names")
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
dims = [c for c in c4.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
derived_r = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]

def unmojibake(s):
    try:
        return s.encode("latin1").decode("utf8")
    except Exception:
        return s

# ====== 1. 命名桥: 1.csv(field_name_R) <-> 2.csv(chemical_name) ======
print("=== 1. 命名桥 ===")
thr["_cn"] = thr["chemical_name"].astype(str).map(unmojibake)
r2cn = dict(zip(thr["field_name_R"].astype(str), thr["_cn"]))
cn2r = {}
for r_, cn in zip(thr["field_name_R"].astype(str), thr["_cn"]):
    cn2r.setdefault(cn, r_)
c2_cols = list(c2.columns)
mapped = {c: cn2r.get(c, None) for c in c2_cols}
n_ok = sum(1 for v in mapped.values() if v in chem)
print("2.csv→1.csv 映射成功", n_ok, "/", len(c2_cols))
assert n_ok >= 225, "映射覆盖不足"
derived_cn = {r2cn[d] for d in derived_r if d in r2cn}
print("派生列在 2.csv 的名字:", derived_cn)

# ====== 2. 共表达图与社区（题面：利用 2.csv 构建）======
print("\n=== 2. 共表达社区 ===")
import networkx as nx
R = c2.values.astype(float)
np.fill_diagonal(R, 0.0)
G = nx.Graph()
G.add_nodes_from(c2_cols)
iw, jw = np.where(np.abs(R) >= 0.7)
for i, j in zip(iw, jw):
    if i < j:
        G.add_edge(c2_cols[i], c2_cols[j], weight=abs(R[i, j]))
comms = nx.community.louvain_communities(G, weight="weight", seed=42)
comms = sorted(comms, key=len, reverse=True)
cid = {n: k for k, cm in enumerate(comms) for n in cm}
sizes = [len(cm) for cm in comms]
print("节点", G.number_of_nodes(), "边", G.number_of_edges(), "社区数", len(comms), "最大社区规模", sizes[:8])
print("最大社区成员(≤20):", sorted(comms[0])[:20])
rows = [{"cluster": k, "size": len(cm), "members": "; ".join(sorted(cm))} for k, cm in enumerate(comms)]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "an3_共表达簇.csv"), index=False, encoding="utf-8-sig")

# ====== 3. 三种重要性 ======
print("\n=== 3. 三方法 Top-3 ===")
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

X_all = c1[chem].copy()
for c in X_all.columns:
    if X_all[c].isna().any():
        X_all[c] = X_all[c].fillna(X_all[c].median())
cand = [c for c in chem if c not in derived_r]
X = X_all[cand]
Y = c4[dims]
idx = np.arange(len(X))
tr, te = train_test_split(idx, test_size=0.3, random_state=42)
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(X.values[tr], Y.values[tr])
r2s = r2_score(Y.values[te], rf.predict(X.values[te]), multioutput="raw_values")
print("RF(226候选特征) R²均值 =", round(float(np.mean(r2s)), 3), "（对照含派生 0.212）")

import shap
sv = shap.TreeExplainer(rf).shap_values(X.values[te])
if isinstance(sv, list):
    sv = np.stack(sv, axis=-1)
shap_imp = np.abs(sv).mean(axis=0)

perm_imp = np.zeros((len(cand), len(dims)))
base_pred = rf.predict(X.values[te])
base_r2 = np.array([r2_score(Y.values[te][:, j], base_pred[:, j]) for j in range(len(dims))])
rng_p = np.random.RandomState(42)
for k in range(len(cand)):
    drops = np.zeros(len(dims))
    for rep in range(3):
        Xp = X.values[te].copy()
        Xp[:, k] = rng_p.permutation(Xp[:, k])
        pp = rf.predict(Xp)
        r2p = np.array([r2_score(Y.values[te][:, j], pp[:, j]) for j in range(len(dims))])
        drops += base_r2 - r2p
    perm_imp[k] = drops / 3

mdi_imp = np.zeros((len(cand), len(dims)))
for j, d in enumerate(dims):
    r1 = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1)
    r1.fit(X.values[tr], Y.values[tr][:, j])
    mdi_imp[:, j] = r1.feature_importances_

topA, topB, topC = {}, {}, {}
for j, d in enumerate(dims):
    topA[d] = list(np.argsort(-shap_imp[:, j])[:3])
    topB[d] = list(np.argsort(-perm_imp[:, j])[:3])
    topC[d] = list(np.argsort(-mdi_imp[:, j])[:3])

# 社区约束 Top-3（增列不换血）：SHAP 排序下每个共表达社区至多 1 席，消除簇内"代领奖"重复
PROXIES = ["ethyl_octanoate", "protein.g.L."]
def comm_of(i):
    return cid.get(r2cn.get(cand[i], cand[i]), -1)

topA_cons, proxy_hit = {}, {}
for j, d in enumerate(dims):
    picked, used = [], set()
    for i in np.argsort(-shap_imp[:, j]):
        cn = comm_of(int(i))
        if cn != -1 and cn in used:  # -1=未映射，按独立社区放行
            continue
        picked.append(int(i))
        if cn != -1:
            used.add(cn)
        if len(picked) == 3:
            break
    topA_cons[d] = picked
    names3 = [cand[i] for i in topA[d]]
    proxy_hit[d] = [p for p in PROXIES if p in names3]
n_changed = sum(1 for d in dims if set(topA_cons[d]) != set(topA[d]))
print(f"社区约束后 Top-3 集合变化的维数: {n_changed}/50")

jac = {}
for d in dims:
    sA, sB, sC = set(topA[d]), set(topB[d]), set(topC[d])
    jac[d] = float(np.mean([len(sA & sB) / len(sA | sB), len(sA & sC) / len(sA | sC), len(sB & sC) / len(sB | sC)]))
jser = pd.Series(jac)
print("三方法 Top-3 平均 Jaccard: 均值", round(float(jser.mean()), 3), "; >0.34 的维数", int((jser > 0.34).sum()), "/50")

# ====== 4. bootstrap 200（LightGBM 单维 gain，快）======
print("\n=== 4. bootstrap 200（Top-3 入选频率）===")
import lightgbm as lgb
rng = np.random.RandomState(42)
B = 200
counts = np.zeros((len(cand), len(dims)))
params = dict(objective="regression", n_estimators=60, learning_rate=0.08, num_leaves=15,
              min_child_samples=10, verbose=-1, n_jobs=-1)
for b in range(B):
    br = rng.choice(tr, size=len(tr), replace=True)
    Xb, Yb = X.values[br], Y.values[br]
    for j in range(len(dims)):
        m = lgb.LGBMRegressor(**params, random_state=b)
        m.fit(Xb, Yb[:, j])
        top3 = np.argsort(-m.feature_importances_)[:3]
        counts[top3, j] += 1
    if (b + 1) % 50 == 0:
        print(f"  bootstrap {b+1}/{B}, 累计 {round(time.time()-t0,1)}s")
freq = counts / B
top1_freq = freq.max(axis=0)
print("Top-1 入选频率: 均值", round(float(top1_freq.mean()), 3), "; ≥0.7 的维数", int((top1_freq >= 0.7).sum()))

# ====== 5. 两层答案表 ======
print("\n=== 5. 两层答案 ===")
rho_max = {}
for j, d in enumerate(dims):
    yv = c4[d].values
    best, bestc = 0.0, ""
    for c in cand:
        x = c1[c].values
        m = ~np.isnan(x)
        if m.sum() > 100:
            rv = abs(float(pd.Series(x[m]).corr(pd.Series(yv[m]), method="spearman")))
            if rv > best:
                best, bestc = rv, c
    rho_max[d] = (best, bestc)
rows = []
for j, d in enumerate(dims):
    rm, rmc = rho_max[d]
    clusters = [cid.get(r2cn.get(cand[i], cand[i]), -1) for i in topA[d]]
    if rm < 0.3:
        layer = "不可靠（低相关，不给Top-3）"
    elif top1_freq[j] >= 0.7 and jac[d] >= 0.34:
        layer = "稳定"
    else:
        layer = "候选（簇内/方法分歧）"
    rows.append({
        "dim": d, "layer": layer, "max|rho|": round(rm, 3), "锚化合物": rmc,
        "Top3_SHAP": "; ".join(cand[i] for i in topA[d]),
        "Top3_Perm": "; ".join(cand[i] for i in topB[d]),
        "Top3_MDI": "; ".join(cand[i] for i in topC[d]),
        "Jaccard均值": round(jac[d], 3), "Top1_bootstrap频率": round(float(top1_freq[j]), 3),
        "Top3所在簇": "/".join(str(x) for x in clusters),
        "Top3_社区约束": "; ".join(cand[i] for i in topA_cons[d]),
        "是否代理占榜": "; ".join(proxy_hit[d]),
    })
ans = pd.DataFrame(rows)
ans.to_csv(os.path.join(OUT, "an3_Top3两层答案.csv"), index=False, encoding="utf-8-sig")
print(ans["layer"].value_counts().to_dict())
show = ans[ans["dim"].isin(["bitterness", "alcohol", "acidity", "acetic", "lactic", "body", "t2n", "diacetyl", "clove", "coriander"])]
print(show[["dim", "layer", "max|rho|", "Top3_SHAP", "Top1_bootstrap频率", "Jaccard均值"]].to_string(index=False))

# ====== 6. 化学合理性锚点 ======
print("\n=== 6. 化学合理性锚点 ===")
anchors = {"bitternes": "bitterness", "alcohol": "ethanol..v.v.", "acetic": "acetic_acid.g.L.", "lactic": "lactic_acid.mg.L.", "acidity": "lactic_acid.mg.L."}
for d, comp in anchors.items():
    if d in dims and comp in cand:
        hit = comp in [cand[i] for i in topA[d]]
        print(f"  {d}: 期望关键化合物 {comp} → SHAP Top-3 {'命中' if hit else '未命中'}")

# ====== 7. 基准核对 ======
print("\n=== 7. 基准核对 ===")
checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))
chk("缺失73格", int(c1[chem].isna().sum().sum()) == 73, str(int(c1[chem].isna().sum().sum())))
chk("1.csv↔2.csv 映射≥225", n_ok >= 225, str(n_ok))
chk("共表达节点231", G.number_of_nodes() == 231, str(G.number_of_nodes()))
chk("维数50", len(dims) == 50, str(len(dims)))
rv = float(pd.Series(c1["ethanol..v.v."].values).corr(pd.Series(c4["alcohol"].values), method="spearman"))
chk("alcohol↔ethanol 0.817", abs(rv - 0.817) < 0.01, f"{rv:.3f}")
cat = sn[sn["dataset"] == "Trained panel"].set_index("R_name")["Category_Paper"]
cnt = [int((cat == g).sum()) for g in ["Aroma", "Taste", "Palate", "Overall"]]
chk("分类 15/30/4/1", cnt == [15, 30, 4, 1], str(cnt))
vc = ans["layer"].value_counts()
chk("两层 9/27/14", int(vc.get("稳定", 0)) == 9 and int(vc.get("候选（簇内/方法分歧）", 0)) == 27
    and int(vc.get("不可靠（低相关，不给Top-3）", 0)) == 14,
    f"{int(vc.get('稳定', 0))}/{int(vc.get('候选（簇内/方法分歧）', 0))}/{int(vc.get('不可靠（低相关，不给Top-3）', 0))}")
dup = [d for d in dims if len([cn for cn in {comm_of(i) for i in topA_cons[d]} if cn != -1]) !=
       len([i for i in topA_cons[d] if comm_of(i) != -1])]
chk("社区约束无同簇重复", len(dup) == 0, str(dup[:5]))
n_epi = sum(1 for d in dims if "ethyl_octanoate" in proxy_hit[d])
n_pro = sum(1 for d in dims if "protein.g.L." in proxy_hit[d])
chk("代理占榜 ethyl_octanoate 38 维", n_epi == 38, str(n_epi))
chk("代理占榜 protein.g.L. 39 维", n_pro == 39, str(n_pro))
ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
print("总耗时", round(time.time() - t0, 1), "s")
