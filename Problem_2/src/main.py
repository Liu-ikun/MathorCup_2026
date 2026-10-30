# -*- coding: utf-8 -*-
"""Q2 主流程：数据 → 共表达网络 → 三法归因 → bootstrap 稳定性 → 两层答案 → 落盘 + golden 验收。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # = MathorCup_2026
sys.path.insert(0, str(ROOT / "Shared_Utils"))
import data_loader as dl  # noqa: E402
from algorithm import (  # noqa: E402
    assign_layer, bootstrap_freq, build_network, community_constrained,
    connected_components, jaccard_mean, top3_indices,
)
from model import (  # noqa: E402
    conditional_permutation_importance, fit_multi_rf, max_spearman,
    mdi_importance, permutation_importance,
)

DERIVED = dl.DERIVED_COLS
PROXIES = ("ethyl_octanoate", "protein.g.L.")
B = int(os.environ.get("Q2_BOOTSTRAP", "200"))
WORKERS = int(os.environ.get("Q2_WORKERS", str(max(1, (os.cpu_count() or 2) - 1))))
THRS = (0.6, 0.7, 0.8)


def unmojibake(s: str) -> str:
    try:
        return s.encode("latin1").decode("utf8")
    except Exception:
        return s


def build_name_bridge():
    """8.xlsx 阈值表 → {1.csv 列名: 化学名} 与反向映射（修复 GBK 乱码）。"""
    thr = dl.load_excel("8.xlsx", "Sensory thresholds")
    cn = thr["chemical_name"].astype(str).map(unmojibake)
    r2cn = dict(zip(thr["field_name_R"].astype(str), cn))
    cn2r = {}
    for r, c in zip(thr["field_name_R"].astype(str), cn):
        cn2r.setdefault(c, r)
    return r2cn, cn2r


def main() -> int:
    t0 = time.time()
    out_t = dl.out_dir(2, "tables")
    out_f = dl.out_dir(2, "figures")
    out_r = dl.out_dir(2, "report")

    beer = dl.load_beer()
    corr = dl.load_compound_corr()          # 2.csv：231×231 Spearman
    sens = dl.load_sensory()                # 4.csv：250×53（z 空间）
    r2cn, cn2r = build_name_bridge()

    chem = [c for c in beer.columns if c not in dl.META_COLS]
    cand = [c for c in chem if c not in DERIVED]
    dims = [c for c in sens.columns if c not in dl.META_COLS]
    assert len(cand) == 226 and len(dims) == 50

    # ---------- 1. 共表达网络与社区 ----------
    edges = build_network(corr, 0.7)
    comps = connected_components(list(corr.columns), edges)
    cid = {n: k for k, cm in enumerate(comps) for n in cm}
    derived_cn = {r2cn[d] for d in DERIVED if d in r2cn}
    n_edges_cand = sum(1 for a, b, _ in edges if a not in derived_cn and b not in derived_cn)
    print(f"[1] 网络: 节点 231, |ρ|≥0.7 边 {len(edges)}, 剔除派生端点 {n_edges_cand}, 社区 {len(comps)}")

    rows_sens = []
    for thr in THRS:
        e = build_network(corr, thr)
        c = connected_components(list(corr.columns), e)
        rows_sens.append({"阈值": thr, "边数": len(e), "社区数": len(c), "最大社区规模": len(c[0])})
    sens_tab = pd.DataFrame(rows_sens)

    # ---------- 2. RF 基线与三法归因 ----------
    X_all = beer[chem].copy()
    for c in X_all.columns:
        if X_all[c].isna().any():
            X_all[c] = X_all[c].fillna(X_all[c].median())
    X = X_all[cand].to_numpy()
    Y = sens[dims].to_numpy()
    from sklearn.model_selection import train_test_split

    tr, te = train_test_split(np.arange(len(X)), test_size=0.3, random_state=42)

    rf = fit_multi_rf(X[tr], Y[tr])
    from sklearn.metrics import r2_score

    r2 = float(np.mean(r2_score(Y[te], rf.predict(X[te]), multioutput="raw_values")))
    print(f"[2] RF(226) 70/30 R² = {r2:.4f}（对照基线 0.218）")

    t1 = time.time()
    perm_imp = permutation_importance(rf, X[te], Y[te])
    print(f"    置换重要性 {time.time() - t1:.1f}s")
    comm_of = lambda i: cid.get(r2cn.get(cand[int(i)], cand[int(i)]), -1)  # noqa: E731
    groups = [comm_of(i) for i in range(len(cand))]
    t1 = time.time()
    cond_imp = conditional_permutation_importance(rf, X[te], Y[te], groups)
    print(f"    条件置换重要性 {time.time() - t1:.1f}s")
    t1 = time.time()
    mdi_imp = mdi_importance(X[tr], Y[tr], workers=WORKERS)
    print(f"    MDI 重要性 {time.time() - t1:.1f}s")

    tP = top3_indices(perm_imp)
    tC = top3_indices(cond_imp)
    tM = top3_indices(mdi_imp)

    # ---------- 3. bootstrap 稳定性 ----------
    t1 = time.time()
    freq = bootstrap_freq(X[tr], Y[tr], B=B, seed=42, workers=WORKERS)
    top1_freq = freq.max(axis=0)
    print(f"[3] bootstrap {B} 次 × 50 维 {time.time() - t1:.1f}s; Top-1 频率均值 {float(top1_freq.mean()):.3f}")

    # ---------- 4. 两层答案 ----------
    rho_max = max_spearman(beer[cand], sens, cand, dims)
    rows = []
    for j, d in enumerate(dims):
        rm, rmc = rho_max[d]
        s_perm, s_cond, s_mdi = set(tP[j]), set(tC[j]), set(tM[j])
        jac = jaccard_mean([s_perm, s_cond, s_mdi])
        cons = community_constrained(perm_imp[:, j], comm_of)
        names3 = [cand[i] for i in tP[j]]
        proxies_hit = [p for p in PROXIES if p in names3]
        clusters = [cid.get(r2cn.get(cand[i], cand[i]), -1) for i in tP[j]]
        rows.append({
            "dim": d,
            "layer": assign_layer(rm, float(top1_freq[j]), jac),
            "max|rho|": round(rm, 3),
            "锚化合物": rmc,
            "Top3_置换": "; ".join(cand[i] for i in tP[j]),
            "Top3_条件置换": "; ".join(cand[i] for i in tC[j]),
            "Top3_MDI": "; ".join(cand[i] for i in tM[j]),
            "Jaccard均值": round(jac, 3),
            "Top1_bootstrap频率": round(float(top1_freq[j]), 3),
            "Top3所在簇": "/".join(str(x) for x in clusters),
            "Top3_社区约束": "; ".join(cand[i] for i in cons),
            "是否代理占榜": "; ".join(proxies_hit),
        })
    ans = pd.DataFrame(rows)
    print("[4] 分层分布:", ans["layer"].value_counts().to_dict())

    # ---------- 5. 化学合理性锚点 ----------
    anchors = {"bitternes": "bitterness", "alcohol": "ethanol..v.v.", "acetic": "acetic_acid.g.L.",
               "lactic": "lactic_acid.mg.L.", "acidity": "lactic_acid.mg.L."}
    anch_rows = []
    for d, comp in anchors.items():
        if d in dims and comp in cand:
            anch_rows.append({"dim": d, "期望关键化合物": comp,
                              "命中SHAP位置(置换)": comp in [cand[i] for i in tP[dims.index(d)]]})
    anchor_tab = pd.DataFrame(anch_rows)

    # ---------- 6. 落盘 ----------
    pd.DataFrame([{"cluster": k, "size": len(cm), "members": "; ".join(sorted(cm))}
                  for k, cm in enumerate(comps)]
                 ).to_csv(out_t / "Q2_共表达簇.csv", index=False, encoding="utf-8-sig")
    sens_tab.to_csv(out_t / "Q2_阈值灵敏度.csv", index=False, encoding="utf-8-sig")
    ans.to_csv(out_t / "Q2_Top3两层答案.csv", index=False, encoding="utf-8-sig")
    anchor_tab.to_csv(out_t / "Q2_化学合理性锚点.csv", index=False, encoding="utf-8-sig")

    # ---------- 7. golden 验收（仅比对确定性列） ----------
    g = dl.load_golden("ans_an3_Top3两层答案.csv")
    g = g.set_index("dim")
    ver_rows = []
    for j, d in enumerate(dims):
        if d not in g.index:
            continue
        rho_ok = abs(ans.loc[j, "max|rho|"] - g.loc[d, "max|rho|"]) < 1e-9
        anchor_ok = ans.loc[j, "锚化合物"] == g.loc[d, "锚化合物"]
        pj = jaccard_mean([set(ans.loc[j, "Top3_置换"].split("; ")), set(g.loc[d, "Top3_Perm"].split("; "))])
        mj = jaccard_mean([set(ans.loc[j, "Top3_MDI"].split("; ")), set(g.loc[d, "Top3_MDI"].split("; "))])
        ver_rows.append({"dim": d, "rho一致": rho_ok, "锚化合物一致": anchor_ok,
                         "Perm_Jaccard": round(pj, 3), "MDI_Jaccard": round(mj, 3)})
    ver = pd.DataFrame(ver_rows)
    ver.to_csv(out_t / "Q2_验收对照.csv", index=False, encoding="utf-8-sig")
    n50 = len(ver)
    print(f"[7] golden 验收（{n50} 维）: max|rho| 一致 {int(ver['rho一致'].sum())}/{n50}, "
          f"锚化合物一致 {int(ver['锚化合物一致'].sum())}/{n50}, "
          f"Perm Top3 完全相同 {int((ver['Perm_Jaccard'] == 1).sum())}/{n50}, "
          f"MDI Top3 完全相同 {int((ver['MDI_Jaccard'] == 1).sum())}/{n50}")

    # ---------- 8. 图 ----------
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar([str(t) for t in sens_tab["阈值"]], sens_tab["边数"], color="#4C72B0")
    axes[0].set_title("不同阈值下的共表达边数")
    axes[0].set_xlabel("|ρ| 阈值")
    axes[0].set_ylabel("边数")
    axes[1].hist(top1_freq, bins=15, color="#55A868", edgecolor="white")
    axes[1].axvline(0.7, color="red", ls="--", lw=1)
    axes[1].set_title(f"各维 Top-1 bootstrap 入选频率（B={B}）")
    axes[1].set_xlabel("入选频率")
    axes[1].set_ylabel("维度数")
    fig.tight_layout()
    fig.savefig(out_f / "Q2_网络与稳定性.png", dpi=150)
    plt.close(fig)

    (out_r / "summary.md").write_text(
        "# 问题2 求解摘要\n\n"
        f"- 共表达网络：|ρ|≥0.7 边 {len(edges)}（剔除派生端点 {n_edges_cand}），社区 {len(comps)}（连通分量）\n"
        f"- RF(226) 70/30 R² = {r2:.4f}\n"
        f"- 三法归因：置换 / 条件置换（社区块）/ 单维 MDI；Jaccard 均值 {float(ans['Jaccard均值'].mean()):.3f}\n"
        f"- bootstrap B={B} Top-1 频率均值 {float(top1_freq.mean()):.3f}\n"
        f"- 置信分层：{ans['layer'].value_counts().to_dict()}\n"
        f"- golden 验收：max|rho| {int(ver['rho一致'].sum())}/{n50}，锚化合物 {int(ver['锚化合物一致'].sum())}/{n50}\n"
        f"- 总耗时 {time.time() - t0:.1f}s\n",
        encoding="utf-8",
    )
    print(f"[8] 总耗时 {time.time() - t0:.1f}s；产物目录 {out_t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())