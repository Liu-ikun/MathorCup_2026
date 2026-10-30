"""稳健性与敏感性分析主流程（跨三题总方案，docx 六 3L-Eval 三层面）。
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

ROOT = Path(__file__).resolve().parents[2]  # = MathorCup_2026
sys.path.insert(0, str(ROOT / "Shared_Utils"))
sys.path.insert(0, str(ROOT / "Problem_3" / "src"))
import data_loader as dl  # noqa: E402
import model as p3m  # noqa: E402
import algorithm as p3a  # noqa: E402
import sensitivity as sa  # noqa: E402

OUT = ROOT / "Sensitivity_Analysis" / "outputs"
TAB = OUT / "tables"
FIG = OUT / "figures"
REP = OUT / "report"
DERIVED = dl.DERIVED_COLS


def unmojibake(s: str) -> str:
    try:
        return s.encode("latin1").decode("utf8")
    except Exception:
        return s


LAYER_EXACT = {
    "感官维数": "L1 基线比较", "共表达边数(|ρ|≥0.7)": "L1 基线比较", "共表达簇数": "L1 基线比较",
    "RF 测试集 R²": "L1 基线比较", "基线 R²": "L1 基线比较", "消融 ΔR² 范围": "L1 基线比较",
    "负对照|Δρ| > PCA|Δρ|": "L1 基线比较", "Copula |Δρ| ≤ PCA+0.02": "L1 基线比较",
    "conformal 覆盖80 均值": "L2 泛化与稳定性", "conformal 覆盖90 均值": "L2 泛化与稳定性",
    "coverage90 逐维最大差": "L2 泛化与稳定性", "90% 宽度归一逐维最大差": "L2 泛化与稳定性",
    "LOSO 池化 R²": "L2 泛化与稳定性", "T分数 Spearman 均值": "L2 泛化与稳定性",
    "三法平均 Jaccard": "L2 泛化与稳定性", "Top-1 频率均值": "L2 泛化与稳定性",
    "稳定层维度数": "L2 泛化与稳定性", "候选层维度数": "L2 泛化与稳定性",
    "不可靠层维度数": "L2 泛化与稳定性",
    "λ=1.0 有关3失败": "L2 泛化与稳定性", "λ≤0.5 全达标": "L2 泛化与稳定性",
    "模块B 自适应优于固定(乙醇|Δ|)": "L2 泛化与稳定性", "模块C 门①方向": "L2 泛化与稳定性",
    "迁移缺陷逐项 E≤基酒": "L3 化学约束", "golden 一致(rho/锚/Perm/MDI)": "误差与口径",
}


def layer_of(metric: str) -> str:
    """按指标名归类到 3L-Eval 三层面：先精确匹配，再关键词兜底。"""
    if metric in LAYER_EXACT:
        return LAYER_EXACT[metric]
    if any(k in metric for k in ("覆盖", "宽度", "LOSO", "Spearman", "Jaccard", "频率", "层", "λ", "模块")):
        return "L2 泛化与稳定性"
    if any(k in metric for k in ("边数", "簇数", "维数", "R²", "基线", "负对照", "消融")):
        return "L1 基线比较"
    if any(k in metric for k in ("锚点", "校准", "迁移", "缺陷")):
        return "L3 化学约束"
    return "误差与口径"


def load_ver() -> pd.DataFrame:
    """把三题验收对照表汇成一张长表，并打上 3L-Eval 层面标签。"""
    rows = []
    specs = [
        (1, ROOT / "Problem_1" / "outputs" / "tables" / "Q1_验收对照.csv"),
        (3, ROOT / "Problem_3" / "outputs" / "tables" / "Q3_验收对照.csv"),
        (2, ROOT / "Problem_2" / "outputs" / "report" / "Q2_关键数字.csv"),
    ]
    for q, path in specs:
        if not path.exists():
            print(f"[WARN] 缺 {path.name}，跳过")
            continue
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            metric = str(r.iloc[0])
            value = str(r.iloc[1])
            golden = str(r.iloc[2]) if len(r) > 2 else ""
            rows.append({"层面": layer_of(metric), "题": f"Q{q}",
                         "指标": metric, "值": value, "对照": golden})
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.time()
    for d in (TAB, FIG, REP):
        d.mkdir(parents=True, exist_ok=True)

    # ---------- 1. 汇总层（3L-Eval） ----------
    ver = load_ver()
    ver.to_csv(TAB / "SA_三层面汇总.csv", index=False, encoding="utf-8-sig")
    print(f"[1] 三层面汇总 {len(ver)} 行（L1/L2/L3 标签见表）")

    # ---------- 2. 实验层 ----------
    beer = dl.load_beer()
    sens = dl.load_sensory()
    chem = [c for c in beer.columns if c not in dl.META_COLS]
    cand = [c for c in chem if c not in DERIVED]
    dims = [c for c in sens.columns if c not in dl.META_COLS]
    X = beer[cand].fillna(beer[cand].median()).to_numpy()
    Y = sens[dims].to_numpy()

    seed_tab = sa.seed_sensitivity_q1(X, Y)
    seed_tab.to_csv(TAB / "SA_种子敏感性.csv", index=False, encoding="utf-8-sig")
    r2_std = float(seed_tab["R2"].std())
    print(f"[2] Q1/Q2 共享模型 5 种子: R² = {seed_tab['R2'].to_list()}，std {r2_std:.4f}")

    curve = sa.learning_curve_q1(X, Y)
    curve.to_csv(TAB / "SA_学习曲线.csv", index=False, encoding="utf-8-sig")
    print(f"[3] 学习曲线: 40%→70% 训练比例，R² {curve['R2'].to_list()}")

    corr = dl.load_compound_corr()
    thr = dl.load_excel("8.xlsx", "Sensory thresholds")
    cn = thr["chemical_name"].astype(str).map(unmojibake)
    r2cn = dict(zip(thr["field_name_R"].astype(str), cn))
    cn2r = {}
    for r, c in zip(thr["field_name_R"].astype(str), cn):
        cn2r.setdefault(c, r)
    name_to_cand = {name: r for name, r in cn2r.items() if r in cand}
    derived_cn = {r2cn[d] for d in DERIVED if d in r2cn}
    edges = p3a.module_edges(corr, name_to_cand, derived_cn)
    Xc = beer[cand].fillna(beer[cand].median())
    m_tripel = (beer["tasting_category_fine"] == "Tripel").to_numpy()
    Xt = Xc[m_tripel].reset_index(drop=True)
    real_ref = p3a.edge_real_ref(Xt, edges)
    ester, sulf, hop = p3m.derived_col_lists(cand, beer)
    floors = {c: float(beer[c].dropna().value_counts().index[0]) for c in cand
              if len(beer[c].dropna().value_counts()) and beer[c].dropna().value_counts().iloc[0] >= 30
              and beer[c].nunique() > 5}
    gen_tab = sa.gen_seed_sensitivity(p3m.gen_copula_gaussian, p3m.project, p3m.gate3_over,
                                      p3a.struct_fidelity, Xc, m_tripel, floors, ester, sulf, hop,
                                      edges, real_ref)
    gen_tab.to_csv(TAB / "SA_生成种子敏感性.csv", index=False, encoding="utf-8-sig")
    drho_std = float(gen_tab["结构失真|Δρ|"].std())
    print(f"[4] Q3 生成器 5 种子: |Δρ| = {gen_tab['结构失真|Δρ|'].to_list()}，std {drho_std:.4f}")

    # ---------- 3. 误差层 ----------
    err_rows = [
        {"误差源": "模型随机性（划分+拟合种子）", "量级": f"R² std = {r2_std:.4f}",
         "类型": "实测", "处理": "报告均值±std；主结论用 seed=42"},
        {"误差源": "训练样本量（40%→70%）", "量级": f"R² 变化 {curve['R2'].max() - curve['R2'].min():.4f}",
         "类型": "实测", "处理": "论文声明 250 样本下的可预测性上限"},
        {"误差源": "Q2 bootstrap 入选频率（B=200）", "量级": "标准误 ≈ ±0.035", "类型": "理论",
         "处理": "0.7 阈值附近的维度按候选层处理"},
        {"误差源": "conformal 有限样本", "量级": "经验 0.937 vs 名义 0.90（偏保守）", "类型": "实测",
         "处理": "区间解释为保守下界"},
        {"误差源": "0–6 映射不可辨识", "量级": "绝对刻度任意；排名一致性 1.0000", "类型": "理论",
         "处理": "只对排序负责，三种映射随表交付"},
        {"误差源": "Q3 生成随机性（seed）", "量级": f"|Δρ| std = {drho_std:.4f}", "类型": "实测",
         "处理": "报告均值；图用 seed=1"},
        {"误差源": "方法替代的结构性差异", "量级": "Q2 Jaccard 0.156 vs 0.261；稳定层 6 vs 9；Q3 迁移数值不可比",
         "类型": "声明", "处理": "差异声明段（见写作指南）"},
        {"误差源": "数据口径（log10 / z 空间）", "量级": "校准误差 0；4.csv 极值 −2.151/6.172", "类型": "已验证",
         "处理": "正文口径冻结节引用"},
    ]
    err = pd.DataFrame(err_rows)
    err.to_csv(TAB / "SA_误差分析.csv", index=False, encoding="utf-8-sig")
    print(f"[5] 误差分析 {len(err)} 项（实测/理论/声明三类）")

    # ---------- 4. 图 ----------
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(curve["训练样本"], curve["R2"], "o-", color="#4C72B0")
    axes[0].set_xlabel("训练样本数")
    axes[0].set_ylabel("测试集平均 R²")
    axes[0].set_title("学习曲线（Q1/Q2 共享 RF 底座）")
    axes[1].bar([str(s) for s in seed_tab["seed"]], seed_tab["R2"], color="#55A868")
    axes[1].axhline(seed_tab["R2"].mean(), color="red", ls="--", lw=1,
                    label=f"均值 {seed_tab['R2'].mean():.3f}")
    axes[1].legend()
    axes[1].set_xlabel("random_state")
    axes[1].set_ylabel("R²")
    axes[1].set_title(f"种子敏感性（std={r2_std:.4f}）")
    fig.tight_layout()
    fig.savefig(FIG / "SA_学习曲线.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([str(s) for s in gen_tab["seed"]], gen_tab["结构失真|Δρ|"], color="#8172B2")
    ax.axhline(gen_tab["结构失真|Δρ|"].mean(), color="red", ls="--", lw=1,
               label=f"均值 {gen_tab['结构失真|Δρ|'].mean():.3f}")
    ax.legend()
    ax.set_xlabel("生成 seed")
    ax.set_ylabel("|Δρ|")
    ax.set_title(f"Q3 Copula 生成器种子敏感性（std={drho_std:.4f}）")
    fig.tight_layout()
    fig.savefig(FIG / "SA_种子敏感性.png", dpi=150)
    plt.close(fig)

    # ---------- 5. 摘要 ----------
    (REP / "summary.md").write_text(
        "# 稳健性与敏感性分析 求解摘要\n\n"
        f"## 三层面（3L-Eval）\n"
        f"- L1 基线比较：Q1/Q2 共享 RF R² 0.2176 vs LR −34285（负证据）；Q3 生成器负对照 |Δρ| 0.572 显著高于主生成器。\n"
        f"- L2 泛化与稳定性：Q1 conformal 0.825/0.937、LOSO 0.182、映射排名一致性 1.0000；"
        f"Q2 bootstrap 频率均值 0.583、Jaccard 0.156；Q3 λ=1.0 全失败/λ≤0.5 全达标、模块B 自适应 0.038 vs 0.042。\n"
        f"- L3 化学约束：Q1/Q2 化学锚点 4/5；Q3 关1 校准 corr 全达标、迁移逐项缺陷 E≤基酒 True。\n\n"
        f"## 新实验\n"
        f"- 种子敏感性（Q1/Q2 共享模型）：5 个 seed 的 R² std = {r2_std:.4f}。\n"
        f"- 学习曲线：训练比例 40%→70% 的 R² = {curve['R2'].to_list()}。\n"
        f"- Q3 生成种子：|Δρ| std = {drho_std:.4f}，DMS 超标跨种子稳定。\n\n"
        f"## 总耗时 {time.time() - t0:.1f}s\n",
        encoding="utf-8",
    )
    print(f"[6] 总耗时 {time.time() - t0:.1f}s；产物目录 {TAB}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
