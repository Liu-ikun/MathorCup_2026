# -*- coding: utf-8 -*-
"""Q3 主流程：口径自检 → 派生列校准(关1) → 模块稳定性 → 生成器对照(关2/3) → 投影消融
→ 超参灵敏度 → 模块B收缩 → 模块C三门槛 → 联合约束迁移 → 感官画像 → 落盘 + golden 验收。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[2]  # = MathorCup_2026
sys.path.insert(0, str(ROOT / "Shared_Utils"))
import data_loader as dl  # noqa: E402
from algorithm import (  # noqa: E402
    bootstrap_stability, defect_exceed, diversity, edge_real_ref,
    gen_copula_corrected, migrate, module_edges, struct_fidelity,
)
from model import (  # noqa: E402
    DEF_THR, DERIVED, derived_col_lists, fit_sensory_scorer, gate3_over,
    gen_bootstrap, gen_copula_gaussian, gen_indep_marginals, gen_pca_gaussian,
    make_blocks, project, recompute_derived,
)

CALIB_T = {"acids_sum": 0.969, "esters_sum": 0.801, "sulfur_sum": 0.739,
           "aroma_hops_sum": 0.764, "kcalperc": 0.581}
STYLE = "Tripel"
BASE = "Pils/Lager"
GATE3_LIMIT = {"X2.3.butanedione": 0.564, "DMS": 0.993, "X4VG": 0.1}


def unmojibake(s: str) -> str:
    try:
        return s.encode("latin1").decode("utf8")
    except Exception:
        return s


def main() -> int:
    t0 = time.time()
    out_t = dl.out_dir(3, "tables")
    out_f = dl.out_dir(3, "figures")
    out_r = dl.out_dir(3, "report")

    beer = dl.load_beer()
    corr = dl.load_compound_corr()
    sens = dl.load_sensory()
    chem = [c for c in beer.columns if c not in dl.META_COLS]
    cand = [c for c in chem if c not in DERIVED]
    dims = [c for c in sens.columns if c not in dl.META_COLS]
    Y = sens[dims].to_numpy()
    styles = beer["tasting_category_fine"].to_numpy()
    m_tripel = styles == STYLE
    m_base = styles == BASE
    m_faro = styles == "Faro"
    assert m_tripel.sum() == 28 and m_faro.sum() == 3 and m_base.sum() > 0
    print(f"[1] 口径: Tripel {int(m_tripel.sum())}, Faro {int(m_faro.sum())}, {BASE} {int(m_base.sum())}")

    # ---------- 命名桥（2.csv 化学名 → 1.csv 列名） ----------
    thr = dl.load_excel("8.xlsx", "Sensory thresholds")
    cn = thr["chemical_name"].astype(str).map(unmojibake)
    r2cn = dict(zip(thr["field_name_R"].astype(str), cn))
    cn2r = {}
    for r, c in zip(thr["field_name_R"].astype(str), cn):
        cn2r.setdefault(c, r)
    name_to_cand = {name: r for name, r in cn2r.items() if r in cand}
    derived_cn = {r2cn[d] for d in DERIVED if d in r2cn}

    # ---------- 2. 派生列校准（关1） ----------
    ester, sulf, hop = derived_col_lists(cand, beer)
    rc = recompute_derived(beer, ester, sulf, hop)
    calib = pd.DataFrame([
        {"派生列": c, "重算vs存值corr": round(float(beer.loc[beer[c].notna() & rc[c].notna(), c].corr(rc.loc[beer[c].notna() & rc[c].notna(), c])), 3),
         "基准": CALIB_T[c]} for c in DERIVED])
    calib.to_csv(out_t / "Q3_派生列校准.csv", index=False, encoding="utf-8-sig")
    print(f"[2] 关1 公式校准 corr: {calib['重算vs存值corr'].to_list()}（基准 0.969/0.801/…）")

    # ---------- 3. 模块 + bootstrap 稳定性 ----------
    edges = module_edges(corr, name_to_cand, derived_cn)
    Xc = beer[cand].fillna(beer[cand].median())  # 生成器输入口径：中位数填补（同 an4/an6）
    Xt = Xc[m_tripel].reset_index(drop=True)
    real_ref = edge_real_ref(Xt, edges)
    freq = bootstrap_stability(Xc, edges, B=200)
    stab = pd.DataFrame([{"edge": f"{a}<->{b}", "freq": round(v, 3)} for (a, b), v in freq.items()])
    stab.to_csv(out_t / "Q3_模块稳定性.csv", index=False, encoding="utf-8-sig")
    freq_mean = float(np.mean(list(freq.values())))
    print(f"[3] 模块 {len(edges)} 条边，bootstrap 稳定度均值 {freq_mean:.3f}")

    # ---------- 4. 生成器对照（关2/关3） ----------
    floors = {c: float(beer[c].dropna().value_counts().index[0]) for c in cand
              if len(beer[c].dropna().value_counts()) and beer[c].dropna().value_counts().iloc[0] >= 30
              and beer[c].nunique() > 5}
    gens = {
        "PCA高斯": gen_pca_gaussian(Xc, m_tripel),
        "风格自助+抖动": gen_bootstrap(Xc, m_tripel),
        "独立边缘(负对照)": gen_indep_marginals(Xc, m_tripel),
        "Copula因子(主)": gen_copula_gaussian(Xc, m_tripel),
        "Copula+模块C校正": gen_copula_corrected(Xc, m_tripel, edges, freq),
    }
    gen_rows, proj_cache = [], {}
    for name, gdf in gens.items():
        p = project(gdf, m_tripel, Xc, floors, ester, sulf, hop, "full")
        proj_cache[name] = p
        g3 = gate3_over(p)
        gen_rows.append({"生成器": name, "双乙酰中位": round(float(p["X2.3.butanedione"].median()), 3),
                         "DMS超标": g3.get("DMS", np.nan), "4VG超标": g3.get("X4VG", np.nan),
                         "结构失真|Δρ|": round(struct_fidelity(p, edges, real_ref), 4)})
    gen_tab = pd.DataFrame(gen_rows)
    gen_tab.to_csv(out_t / "Q3_生成器对照.csv", index=False, encoding="utf-8-sig")
    print(f"[4] 生成器对照: 独立边缘|Δρ| {gen_tab.iloc[2]['结构失真|Δρ|']} > PCA {gen_tab.iloc[0]['结构失真|Δρ|']}"
          f"（负对照应最差）；Copula {gen_tab.iloc[3]['结构失真|Δρ|']}")

    # ---------- 5. 投影逐级消融 ----------
    abl_rows = []
    for name in ("PCA高斯", "Copula因子(主)"):
        for stage in ("none", "floors", "envelope", "full"):
            p = project(gens[name], m_tripel, Xc, floors, ester, sulf, hop, stage)
            g3 = gate3_over(p)
            abl_rows.append({"生成器": name, "投影": stage,
                             "双乙酰中位": round(float(p["X2.3.butanedione"].median()), 3),
                             "DMS超标": g3.get("DMS", np.nan),
                             "双乙酰超标": g3.get("X2.3.butanedione", np.nan),
                             "4VG超标": g3.get("X4VG", np.nan)})
    abl_tab = pd.DataFrame(abl_rows)
    abl_tab.to_csv(out_t / "Q3_投影消融.csv", index=False, encoding="utf-8-sig")
    print("[5] 投影消融 2×4 档完成（full 级缺陷封顶应为决定性一级）")

    # ---------- 6. 超参灵敏度（k × λ，PCA 高斯） ----------
    sens_rows = []
    for k in (5, 10, 20):
        for lam in (0.0, 0.5, 1.0):
            g = project(gen_pca_gaussian(Xc, m_tripel, k=k, lam=lam), m_tripel, Xc, floors, ester, sulf, hop, "full")
            g3 = gate3_over(g)
            dev = abs(float(g["ethanol..v.v."].median()) - float(Xc.loc[m_tripel, "ethanol..v.v."].median()))
            pass3 = all(g3[c] <= GATE3_LIMIT[c] for c in g3)
            sens_rows.append({"k": k, "λ": lam, "乙醇偏差": round(dev, 3),
                              "DMS超标": g3.get("DMS", np.nan), "关3达标": pass3})
    sens_tab = pd.DataFrame(sens_rows)
    sens_tab.to_csv(out_t / "Q3_超参灵敏度.csv", index=False, encoding="utf-8-sig")
    print("[6] 超参灵敏度 3×3 完成")

    # ---------- 7. 模块 B：自适应收缩（Faro n=3） ----------
    b_rows = []
    for arm, lam in (("固定 0.7/0.3", 0.7), ("自适应 w_s=n_s/(n_s+12)", 3 / 15)):
        devs_e, devs_d, divs = [], [], []
        for sd in (1, 2, 3):
            g = gen_pca_gaussian(Xc, m_faro, n=200, seed=sd, k=10, lam=lam)
            g = project(g, m_faro, Xc, floors, ester, sulf, hop, "full")  # 口径同 an6：投影后再量偏差
            devs_e.append(abs(float(g["ethanol..v.v."].median()) - float(Xc.loc[m_faro, "ethanol..v.v."].median())))
            devs_d.append(abs(float(g["X2.3.butanedione"].median()) - float(Xc.loc[m_faro, "X2.3.butanedione"].median())))
            divs.append(diversity(g[cand], Xc[cand]))
        b_rows.append({"臂": arm, "w": round(lam, 3), "乙醇中位|Δ|均值": round(float(np.mean(devs_e)), 3),
                       "双乙酰中位|Δ|均值": round(float(np.mean(devs_d)), 3),
                       "多样性均值": round(float(np.mean(divs)), 3)})
    b_tab = pd.DataFrame(b_rows)
    b_tab.to_csv(out_t / "Q3_模块B收缩.csv", index=False, encoding="utf-8-sig")
    print("[7] 模块B 固定 vs 自适应收缩完成")

    # ---------- 8. 模块 C 三门槛（允许负结果，如实报告） ----------
    p_bare = proj_cache["Copula因子(主)"]
    p_corr = proj_cache["Copula+模块C校正"]
    g1_bare = struct_fidelity(p_bare, edges, real_ref)
    g1_corr = struct_fidelity(p_corr, edges, real_ref)
    zmu = Xc[cand].mean()
    zsd = Xc[cand].std() + 1e-9

    def nearest_dist(df):
        Zs = ((df[cand] - zmu) / zsd).fillna(0).to_numpy()
        Zr = ((Xt[cand] - zmu) / zsd).fillna(0).to_numpy()
        d = np.linalg.norm(Zs[:, None, :] - Zr[None, :, :], axis=2)
        return float(d.min(axis=1).mean())

    rep_bare = float((pdist(((p_bare[cand] - zmu) / zsd).fillna(0).to_numpy()) < 1e-4).mean())
    rep_corr = float((pdist(((p_corr[cand] - zmu) / zsd).fillna(0).to_numpy()) < 1e-4).mean())
    nd_bare, nd_corr = nearest_dist(p_bare), nearest_dist(p_corr)
    c_tab = pd.DataFrame([
        {"检验": "① 结构|Δρ| 相对裸生成改善", "校正": round(g1_corr, 4), "裸": round(g1_bare, 4),
         "依据": "校正≤min(裸,0.1697)", "结果": "PASS" if g1_corr <= min(g1_bare, 0.1697) else "FAIL"},
        {"检验": "② 最近真实样本距离不上升", "校正": round(nd_corr, 4), "裸": round(nd_bare, 4),
         "依据": "校正≤裸", "结果": "PASS" if nd_corr <= nd_bare else "FAIL"},
        {"检验": "③ 重复率不上升", "校正": round(rep_corr, 4), "裸": round(rep_bare, 4),
         "依据": "校正≤裸", "结果": "PASS" if rep_corr <= rep_bare else "FAIL"},
    ])
    c_tab.to_csv(out_t / "Q3_模块C检验.csv", index=False, encoding="utf-8-sig")
    c_res = str(c_tab["结果"].to_list())
    print(f"[8] 模块C 三门槛: {c_res}（任一 FAIL 即按方案回退 PCA 基线并如实报告）")

    # ---------- 9. 迁移：Pils/Lager → Tripel（必保 A：联合约束投影） ----------
    base_z = Xc[m_base].median().to_numpy()
    mu_tripel = Xc[m_tripel].mean().to_numpy()
    feat_idx = {c: i for i, c in enumerate(cand)}
    z_after = migrate(base_z, mu_tripel, feat_idx)
    base_df = pd.DataFrame([base_z], columns=cand)
    after_df = pd.DataFrame([z_after], columns=cand)
    after_df[list(DERIVED)] = recompute_derived(after_df, ester, sulf, hop).to_numpy()
    base_df[list(DERIVED)] = recompute_derived(base_df, ester, sulf, hop).to_numpy()
    mig_rows = []
    for c in cand + list(DERIVED):
        is_def = c in DEF_THR or c == "X.E..2.nonenal"
        mig_rows.append({"name": c, "is_defect": is_def,
                         "base": round(float(base_df[c].iloc[0]), 4),
                         "after": round(float(after_df[c].iloc[0]), 4),
                         "delta": round(float(after_df[c].iloc[0] - base_df[c].iloc[0]), 4)})
    mig = pd.DataFrame(mig_rows)
    mig.to_csv(out_t / "Q3_迁移对照.csv", index=False, encoding="utf-8-sig")
    e_base = defect_exceed(base_df)
    e_after = defect_exceed(after_df)
    e_base_s = str({k: round(v, 3) for k, v in e_base.items()})
    e_after_s = str({k: round(v, 3) for k, v in e_after.items()})
    mig_ok = all(e_after.get(k, 0.0) <= e_base.get(k, 0.0) + 1e-9 for k in e_base)
    print(f"[9] 迁移: 基酒缺陷 E {e_base_s} → 迁移后 {e_after_s}；逐项 E≤基酒 达成 = {mig_ok}")

    # ---------- 10. 感官画像（调用 Q1 画像器） ----------
    miss_cols = [c for c in cand if beer[c].isna().any()]
    floor_cols = list(dl.load_clean_floor_cols()["col"])
    X3 = make_blocks(beer, cand, beer, miss_cols, floor_cols)
    scorer = fit_sensory_scorer(X3, Y)

    def to06(z):
        lo, hi = np.percentile(Y, [5, 95], axis=0)
        return np.clip(0.5 + (z - lo) / (hi - lo) * 5.0, 0, 6)

    real_img = to06(scorer.predict(X3.to_numpy())).mean(axis=0)
    gen_blocks = make_blocks(beer, cand, proj_cache["Copula因子(主)"], miss_cols, floor_cols)
    gen_img = to06(scorer.predict(gen_blocks.to_numpy())).mean(axis=0)
    img = pd.DataFrame({"dim": dims, "真实Tripel画像": real_img.round(2), "生成Tripel画像": gen_img.round(2)})
    img.to_csv(out_t / "Q3_感官画像.csv", index=False, encoding="utf-8-sig")
    img_diff = float(np.abs(gen_img - real_img).mean())
    print(f"[10] 感官画像: 50 维，生成与真实平均差 {img_diff:.2f} 分（0–6）")

    # ---------- 11. 生成谱交付 ----------
    gen_deliver = proj_cache["Copula因子(主)"].copy()
    gen_deliver.insert(0, "gen_id", [f"gen_tripel_{i:02d}" for i in range(1, len(gen_deliver) + 1)])
    gen_deliver.insert(0, "style", STYLE)
    gen_deliver.to_csv(out_t / "Q3_生成谱_20条.csv", index=False, encoding="utf-8-sig")

    # ---------- 12. golden 验收 ----------
    ver_rows = [
        {"指标": "负对照|Δρ| > PCA|Δρ|", "我们": f"{gen_tab.iloc[2]['结构失真|Δρ|']} > {gen_tab.iloc[0]['结构失真|Δρ|']}",
         "golden": "0.561 > 0.154", "偏差": str(gen_tab.iloc[2]['结构失真|Δρ|'] > gen_tab.iloc[0]['结构失真|Δρ|'])},
        {"指标": "Copula |Δρ| ≤ PCA+0.02", "我们": gen_tab.iloc[3]['结构失真|Δρ|'],
         "golden": "≤0.174", "偏差": round(float(gen_tab.iloc[3]['结构失真|Δρ|']) - 0.154, 4)},
        {"指标": "λ=1.0 有关3失败", "我们": str(any(not r for r in sens_tab.loc[sens_tab['λ'] == 1.0, '关3达标'])),
         "golden": "True", "偏差": ""},
        {"指标": "λ≤0.5 全达标", "我们": str(bool(all(sens_tab.loc[sens_tab['λ'] <= 0.5, '关3达标']))),
         "golden": "True", "偏差": ""},
        {"指标": "模块C 门①方向", "我们": c_tab.iloc[0]['结果'], "golden": "FAIL(校正不改善)", "偏差": ""},
        {"指标": "模块B 自适应优于固定(乙醇|Δ|)", "我们": f"{b_tab.iloc[1]['乙醇中位|Δ|均值']} vs {b_tab.iloc[0]['乙醇中位|Δ|均值']}",
         "golden": "0.044 vs 0.046", "偏差": str(b_tab.iloc[1]['乙醇中位|Δ|均值'] <= b_tab.iloc[0]['乙醇中位|Δ|均值'])},
        {"指标": "迁移缺陷逐项 E≤基酒", "我们": str(mig_ok), "golden": "True", "偏差": ""},
    ]
    ver = pd.DataFrame(ver_rows)
    ver.to_csv(out_t / "Q3_验收对照.csv", index=False, encoding="utf-8-sig")
    print("[12] golden 验收对照（详见 Q3_验收对照.csv）")

    # ---------- 13. 图 ----------
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    anchors = ["ethanol..v.v.", "X2.3.butanedione", "DMS", "X4VG", "esters_sum", "kcalperc"]
    Xc_full = pd.concat([Xc, recompute_derived(beer, ester, sulf, hop)], axis=1)  # 补回派生列供画像图
    real_m = Xc_full.loc[m_tripel, anchors].median()
    gen_m = proj_cache["Copula因子(主)"][anchors].median()
    x = np.arange(len(anchors))
    axes[0].bar(x - 0.2, real_m, 0.4, label="真实 Tripel 中位", color="#4C72B0")
    axes[0].bar(x + 0.2, gen_m, 0.4, label="生成 Tripel 中位", color="#C44E52")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(anchors, rotation=30, fontsize=8)
    axes[0].legend()
    axes[0].set_title("关2：风格画像锚点（生成 vs 真实）")
    over_cols = ["DMS", "X2.3.butanedione", "X4VG"]
    real_over = gate3_over(Xc[m_tripel])
    gen_over = gate3_over(proj_cache["Copula因子(主)"])
    x2 = np.arange(len(over_cols))
    axes[1].bar(x2 - 0.2, [real_over[c] for c in over_cols], 0.4, label="真实", color="#4C72B0")
    axes[1].bar(x2 + 0.2, [gen_over[c] for c in over_cols], 0.4, label="生成(投影后)", color="#55A868")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(over_cols)
    axes[1].legend()
    axes[1].set_title("关3：缺陷超标率")
    fig.tight_layout()
    fig.savefig(out_f / "Q3_关2风格画像.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    gs = gen_tab.sort_values("结构失真|Δρ|")
    ax.bar(range(len(gs)), gs["结构失真|Δρ|"], color="#8172B2")
    ax.set_xticks(range(len(gs)))
    ax.set_xticklabels(gs["生成器"], rotation=15, fontsize=8)
    ax.set_title("生成器结构保真度（模块边 |Δρ|，越小越好）")
    fig.tight_layout()
    fig.savefig(out_f / "Q3_结构保真度.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    dcols = ["DMS", "X2.3.butanedione", "X4VG", "X.E..2.nonenal"]
    bb = [float(base_df[c].iloc[0]) for c in dcols]
    aa = [float(after_df[c].iloc[0]) for c in dcols]
    x3 = np.arange(len(dcols))
    ax.bar(x3 - 0.2, bb, 0.4, label=f"基酒 {BASE}", color="#4C72B0")
    ax.bar(x3 + 0.2, aa, 0.4, label="迁移后", color="#C44E52")
    ax.set_xticks(x3)
    ax.set_xticklabels(dcols)
    ax.legend()
    ax.set_title("迁移前后缺陷项（迁移后不应升高）")
    fig.tight_layout()
    fig.savefig(out_f / "Q3_迁移前后.png", dpi=150)
    plt.close(fig)

    # ---------- 14. 摘要 ----------
    (out_r / "summary.md").write_text(
        "# 问题3 求解摘要\n\n"
        f"## 摘要（压缩版）\n"
        f"以 tasting_category_fine 为风格标签，建立“Copula 因子生成 + 四级投影 + 联合约束迁移”的风格条件"
        f"生成框架。生成评价四方面：结构保真度（模块 {len(edges)} 条边上 |Δρ|：Copula "
        f"{gen_tab.iloc[3]['结构失真|Δρ|']} vs 独立边缘负对照 {gen_tab.iloc[2]['结构失真|Δρ|']}）、"
        f"缺陷超标（投影 full 后逐项收敛）、目标风格接近（50 维画像平均差 {img_diff:.2f} 分/0–6）、"
        f"多样性与重复。迁移用必保模块 A 联合约束投影（SLSQP 单次求解），{BASE} → {STYLE} 后逐项缺陷"
        f" E≤基酒 达成 = {mig_ok}。模块 B 自适应收缩对 Faro(n=3) 完成对照；模块 C 三门槛 "
        f"{c_res}，按方案如实报告。\n\n"
        f"## 关键数字\n"
        f"- 模块边 {len(edges)} 条，bootstrap 稳定度均值 {freq_mean:.3f}\n"
        f"- 派生列公式校准 corr: {calib['重算vs存值corr'].to_list()}\n"
        f"- 迁移前缺陷: {e_base_s}\n"
        f"- 迁移后缺陷: {e_after_s}\n"
        f"- 总耗时 {time.time() - t0:.1f}s\n",
        encoding="utf-8",
    )
    print(f"[14] 总耗时 {time.time() - t0:.1f}s；产物目录 {out_t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
