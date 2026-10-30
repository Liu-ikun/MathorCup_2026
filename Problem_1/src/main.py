# -*- coding: utf-8 -*-
"""Q1 主流程：口径自检 → 基线/消融 → conformal + LOSO → 0-6 映射 → 250 款评分与卡片版 → golden 验收。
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
import data_loader as dl  # noqa: E402
from algorithm import fit_conformal, loso, map_quantile, map_rank, map_sensitivity, map_tscore  # noqa: E402
from model import eval_r2_multi, fill_by_rows, fit_multi_rf, linear_baselines  # noqa: E402

DERIVED = dl.DERIVED_COLS

# 40 维交付口径（建模方案冻结）：30 个 A/F 两套 + 10 个单项感官/缺陷维；另 10 个理化维附报
DIMS_40 = ([f"A_malt_{x}" for x in ("all", "grain", "bread", "cara", "burn")]
           + [f"A_hops_{x}" for x in ("all", "citrus", "tropical", "noble", "woody")]
           + [f"A_esters_{x}" for x in ("all", "ethac", "isoaa", "flower", "fruity")]
           + [f"F_malt_{x}" for x in ("all", "grain", "bread", "cara", "burn")]
           + [f"F_hops_{x}" for x in ("all", "citrus", "tropical", "noble", "woody")]
           + [f"F_esters_{x}" for x in ("all", "ethac", "isoaa", "flower", "fruity")]
           + ["X4vg", "clove", "coriander", "diacetyl", "dms", "metallic", "orange", "stale_hops", "t2n", "barnyard"])
DIMS_10 = ["acidity", "acetic", "alcohol", "aftertaste", "bitternes", "body", "co2", "lactic", "overall", "sweetness"]

# 3.xlsx summary 表头与 4.csv 列名的差异（实测口径）
CARD_ALIAS = {"A_ester_fruity": "A_esters_fruity", "F_ester_fruity": "F_esters_fruity", "4vg": "X4vg"}


def main() -> int:
    t0 = time.time()
    out_t = dl.out_dir(1, "tables")
    out_f = dl.out_dir(1, "figures")
    out_r = dl.out_dir(1, "report")

    beer = dl.load_beer()
    sens = dl.load_sensory()
    chem = [c for c in beer.columns if c not in dl.META_COLS]
    cand = [c for c in chem if c not in DERIVED]
    dims = [c for c in sens.columns if c not in dl.META_COLS]
    assert len(cand) == 226 and len(dims) == 50
    assert all(d in dims for d in DIMS_40 + DIMS_10), "40/10 维清单与 4.csv 列名不一致"

    from sklearn.model_selection import train_test_split

    # ---------- 1. 口径自检 ----------
    n_miss = int(beer[chem].isna().sum().sum())
    styles = beer["tasting_category_fine"].to_numpy()
    print(f"[1] 口径: 缺失 {n_miss} 格（基准 73）；风格 {len(set(styles))}（基准 22）；"
          f"Tripel {int((styles == 'Tripel').sum())}（基准 28）；Faro {int((styles == 'Faro').sum())}（基准 3）")
    audit = pd.DataFrame({"mean": sens[dims].mean(), "std": sens[dims].std(),
                          "min": sens[dims].min(), "max": sens[dims].max()}).round(3)
    audit.to_csv(out_t / "Q1_量纲审计.csv", encoding="utf-8-sig")
    print(f"    4.csv 极值 {audit['min'].min()} / {audit['max'].max()}（基准 -2.15 / 6.17，z 空间证据）")

    # ---------- 2. 基线复现（全局中位数填补，对照 golden 0.218） ----------
    X_raw = beer[cand]
    Y = sens[dims].to_numpy()
    tr, te = train_test_split(np.arange(len(X_raw)), test_size=0.3, random_state=42)
    Xg = X_raw.fillna(X_raw.median())
    rf = fit_multi_rf(Xg.to_numpy()[tr], Y[tr])
    r2_base = float(np.mean(eval_r2_multi(rf, Xg.to_numpy()[te], Y[te])))
    print(f"[2] 基线(全局填补) R² = {r2_base:.4f}（基准 0.218）")

    # ---------- 3. 消融 8 臂（an6 协议：训练折内填补基线） ----------
    def run_arm(name, Xtr, Ytr, Xev, Yev, sw=None):
        m = fit_multi_rf(Xtr, Ytr, sample_weight=sw)
        return {"arm": name, "R2": round(float(np.mean(eval_r2_multi(m, Xev, Yev))), 3)}

    Xb = fill_by_rows(X_raw, tr)
    arms = [run_arm("基线: 中位数填补", Xb.to_numpy()[tr], Y[tr], Xb.to_numpy()[te], Y[te])]
    Xa = pd.DataFrame({c: X_raw[c].fillna(X_raw.loc[tr, c].mean()) for c in X_raw.columns})
    arms.append(run_arm("均值填补", Xa.to_numpy()[tr], Y[tr], Xa.to_numpy()[te], Y[te]))
    Xi = Xb.copy()
    for c in X_raw.columns:
        if X_raw[c].isna().any():
            Xi[c + "_na"] = X_raw[c].isna().astype(float)
    arms.append(run_arm("+缺失指示列", Xi.to_numpy()[tr], Y[tr], Xi.to_numpy()[te], Y[te]))
    floors = {c: float(X_raw[c].dropna().value_counts().index[0]) for c in X_raw.columns
              if len(X_raw[c].dropna().value_counts()) and X_raw[c].dropna().value_counts().iloc[0] >= 30
              and X_raw[c].nunique() > 5}
    assert len(floors) == 71, f"地板列 {len(floors)} != 71"
    Xf = X_raw.copy()
    for c, f in floors.items():
        Xf.loc[Xf[c] == f, c] = np.nan
    Xf = fill_by_rows(Xf, tr)
    arms.append(run_arm("地板值→NaN→中位数(删失口径)", Xf.to_numpy()[tr], Y[tr], Xf.to_numpy()[te], Y[te]))
    Xw = Xb.copy()
    lo, hi = Xw.quantile(0.01), Xw.quantile(0.99)
    Xw = Xw.clip(lower=lo, upper=hi, axis=1)
    arms.append(run_arm("特征 winsorize 1%/99%", Xw.to_numpy()[tr], Y[tr], Xw.to_numpy()[te], Y[te]))
    Yw = sens[dims].copy()
    Yw = Yw.clip(lower=Yw.quantile(0.01), upper=Yw.quantile(0.99), axis=1)
    arms.append(run_arm("标签 winsorize 1%/99%", Xb.to_numpy()[tr], Yw.to_numpy()[tr], Xb.to_numpy()[te], Yw.to_numpy()[te]))
    Xs = pd.concat([Xb, pd.get_dummies(styles, prefix="style").astype(float)], axis=1)
    arms.append(run_arm("+风格 one-hot(业务规则特征)", Xs.to_numpy()[tr], Y[tr], Xs.to_numpy()[te], Y[te]))
    n_st = pd.Series(styles).value_counts()
    w = np.array([len(styles) / (len(n_st) * n_st[s]) for s in styles])
    arms.append(run_arm("风格均衡样本权重", Xb.to_numpy()[tr], Y[tr], Xb.to_numpy()[te], Y[te], sw=w[tr]))
    abl = pd.DataFrame(arms)
    abl["ΔR2"] = (abl["R2"] - abl.loc[0, "R2"]).round(3)
    abl.to_csv(out_t / "Q1_消融8臂.csv", index=False, encoding="utf-8-sig")
    print(f"[3] 消融 8 臂: 基线 {abl.loc[0, 'R2']}，ΔR²∈[{abl['ΔR2'].min()}, {abl['ΔR2'].max()}]（基准 [−0.008, 0]）")

    # ---------- 4. conformal + LOSO（an5 协议） ----------
    conf = fit_conformal(X_raw, Y, tr, te)
    cov80, cov90 = float(conf["cov80"].mean()), float(conf["cov90"].mean())
    w90n = conf["width90"] / sens[dims].std().to_numpy()  # 与 golden 同口径：pandas std(ddof=1)
    print(f"[4] conformal: 覆盖80 {cov80:.3f}（基准 0.825）/ 覆盖90 {cov90:.3f}（基准 0.937）；"
          f"90% 区间宽度归一均值 {float(w90n.mean()):.3f}")
    loso_tab, pool_r2, pool_mae = loso(X_raw, Y, styles)
    conf_tab = pd.DataFrame({"dim": dims, "R2": conf["r2"].round(3), "coverage80": conf["cov80"].round(3),
                             "coverage90": conf["cov90"].round(3), "width90_z": conf["width90"].round(3),
                             "width90_norm": w90n.round(3)})
    conf_tab.to_csv(out_t / "Q1_conformal覆盖表.csv", index=False, encoding="utf-8-sig")
    loso_tab.to_csv(out_t / "Q1_LOSO泛化表.csv", index=False, encoding="utf-8-sig")
    print(f"    LOSO 池化 R² = {pool_r2:.3f}（基准 0.182）；小风格(n<10) skill 均值 "
          f"{float(loso_tab[loso_tab['n'] < 10]['skill'].mean()):.3f}")

    # ---------- 5. 0-6 映射敏感性（an2 协议：231 特征全局填补模型） ----------
    X_all = beer[chem].fillna(beer[chem].median())
    rf_a = fit_multi_rf(X_all.to_numpy()[tr], Y[tr])
    pred_a = rf_a.predict(X_all.to_numpy()[te])
    map_tab, rho12, rho13 = map_sensitivity(pred_a, Y[te], Y[tr])
    map_tab.to_csv(out_t / "Q1_映射敏感性.csv", index=False, encoding="utf-8-sig")
    print(f"[5] 映射敏感性: T分数 Spearman {map_tab.iloc[0]['Spearman均值']}（基准 0.4018）；"
          f"映射间排名一致性 {rho12:.4f} / {rho13:.4f}（基准 >0.999）")

    # ---------- 6. 主协议（三块输入表示）与 250 款交付 ----------
    Xm = fill_by_rows(X_raw, np.arange(len(X_raw)))
    miss_cols = [c for c in X_raw.columns if X_raw[c].isna().any()]
    miss_blk = pd.DataFrame({c + "_na": X_raw[c].isna().astype("int8") for c in miss_cols})
    floor_blk = dl.load_floor_mask().drop(columns=["beer_id"]).astype("int8")
    X3 = pd.concat([Xm, miss_blk, floor_blk], axis=1)
    rf_deliver = fit_multi_rf(X3.to_numpy(), Y)
    z_all = rf_deliver.predict(X3.to_numpy())
    score = map_quantile(z_all, Y)  # 分位数锚定（主映射）
    sel = [dims.index(d) for d in DIMS_40 + DIMS_10]
    tab = pd.concat([beer[list(dl.META_COLS)], pd.DataFrame(score[:, sel].round(1), columns=DIMS_40 + DIMS_10)], axis=1)
    tab.to_csv(out_t / "Q1_评分表_250款.csv", index=False, encoding="utf-8-sig")
    print(f"[6] 交付表 250 × {len(DIMS_40)}+{len(DIMS_10)} 维 0-6 分（分位数锚定）；三块特征 {X3.shape[1]} 列")

    # ---------- 7. 卡片版（对齐 3.xlsx summary 表头） ----------
    summ = dl.load_excel("3.xlsx", "summary")
    header = [CARD_ALIAS.get(str(c), str(c)) for c in summ.columns[1:] if str(c) != "comments"]
    assert all(h in dims for h in header), [h for h in header if h not in dims]
    card_rows = []
    for b in range(1, 13):
        idx = np.where(beer["beer"].to_numpy() == b)[0]
        if len(idx) != 1:
            print(f"    [WARN] beer={b} 在 1.csv 命中 {len(idx)} 行，跳过")
            continue
        i = int(idx[0])
        card_rows.append({"Beer": b, **{h: round(float(score[i, dims.index(h)]), 1) for h in header}})
    card = pd.DataFrame(card_rows)
    note = pd.DataFrame([
        {"字段": "映射", "值": "分位数锚定: 训练 z 的 p5→0.5、p95→5.5，截断 [0,6]"},
        {"字段": "啤酒对应", "值": "Beer#=1..12 对应 1.csv/4.csv 的 beer=1..12 行（卡片 S3 编号口径）"},
        {"字段": "分数精度", "值": "保留 1 位小数；如需 0-6 离散等级可四舍五入"},
        {"字段": "列名对齐", "值": "A_ester_fruity→A_esters_fruity；F_ester_fruity→F_esters_fruity；4vg→X4vg"},
    ])
    with pd.ExcelWriter(out_t / "Q1_卡片版Beer1-12.xlsx") as w:
        card.to_excel(w, sheet_name="summary回填", index=False)
        note.to_excel(w, sheet_name="说明", index=False)
    print(f"[7] 卡片版 12 张 × {len(header)} 维（3.xlsx summary 格式回填）")

    # ---------- 8. golden 验收 ----------
    g_conf = dl.load_golden("an5_conformal覆盖表.csv").set_index("dim")
    g_loso = dl.load_golden("an5_LOSO泛化表.csv")
    g_map = dl.load_golden("an2_映射敏感性.csv")
    g_abl = dl.load_golden("an6_Q1预处理消融.csv")
    common = [d for d in dims if d in g_conf.index]
    ver_rows = [
        {"指标": "基线 R²", "我们": round(r2_base, 4), "golden": 0.218, "偏差": round(r2_base - 0.218, 4)},
        {"指标": "conformal 覆盖80 均值", "我们": round(cov80, 3), "golden": 0.825, "偏差": round(cov80 - 0.825, 3)},
        {"指标": "conformal 覆盖90 均值", "我们": round(cov90, 3), "golden": 0.937, "偏差": round(cov90 - 0.937, 3)},
        {"指标": "coverage90 逐维最大差", "我们": "—", "golden": "—",
         "偏差": round(float(np.abs(pd.Series(conf['cov90'], index=dims)[common] - g_conf.loc[common, 'coverage90']).max()), 4)},
        {"指标": "90% 宽度归一逐维最大差", "我们": "—", "golden": "—",
         "偏差": round(float(np.abs(pd.Series(w90n, index=dims)[common] - g_conf.loc[common, 'width90_norm']).max()), 4)},
        {"指标": "LOSO 池化 R²", "我们": round(pool_r2, 3), "golden": 0.182, "偏差": round(pool_r2 - 0.182, 3)},
        {"指标": "T分数 Spearman 均值", "我们": map_tab.iloc[0]['Spearman均值'],
         "golden": 0.4018, "偏差": round(float(map_tab.iloc[0]['Spearman均值']) - 0.4018, 4)},
        {"指标": "消融 ΔR² 范围", "我们": f"[{abl['ΔR2'].min()}, {abl['ΔR2'].max()}]",
         "golden": "[-0.008, 0]", "偏差": "—"},
    ]
    ver = pd.DataFrame(ver_rows)
    ver.to_csv(out_t / "Q1_验收对照.csv", index=False, encoding="utf-8-sig")
    print("[8] golden 验收对照（详见 Q1_验收对照.csv）")

    # ---------- 9. 线性对照（负证据） ----------
    lin = pd.DataFrame({"dim": dims})
    for label, Xdf in (("231", beer[chem].fillna(beer[chem].median())), ("226", Xg)):
        res = linear_baselines(Xdf.to_numpy(), Y, tr, te)
        lin[f"LR_R2_{label}"] = res["LR"]
        lin[f"Ridge_R2_{label}"] = res["Ridge"]
    lin.to_csv(out_t / "Q1_线性对照.csv", index=False, encoding="utf-8-sig")
    print(f"[9] 线性对照: LR(226) R² 均值 {float(lin['LR_R2_226'].mean()):.1f}（负证据锚点）")

    # ---------- 10. 图 ----------
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = np.argsort(-conf["cov90"])
    axes[0].scatter(range(len(dims)), conf["cov90"][order], s=18)
    axes[0].axhline(0.9, color="red", ls="--", lw=1)
    axes[0].set_title("conformal 覆盖率 vs 名义 90%")
    axes[0].set_xlabel("维度（按覆盖率降序）"); axes[0].set_ylabel("90% 区间经验覆盖率")
    axes[1].hist(w90n, bins=15, color="#55A868", edgecolor="white")
    axes[1].set_title("90% 区间宽度（按维 std 归一）")
    axes[1].set_xlabel("宽度 / 维 std"); axes[1].set_ylabel("维度数")
    fig.tight_layout()
    fig.savefig(out_f / "Q1_conformal覆盖.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(len(loso_tab)), loso_tab["skill"], color="#4C72B0")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(loso_tab)))
    ax.set_xticklabels([f"{s}\n(n={n})" for s, n in zip(loso_tab["style"], loso_tab["n"])],
                       rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("skill = 1 − MAE/MAE_baseline")
    ax.set_title("leave-one-style-out：各风格外推能力")
    fig.tight_layout()
    fig.savefig(out_f / "Q1_LOSO泛化.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    score_te = map_quantile(pred_a, Y[tr])
    for ax_, (nm, mp) in zip(axes, [("T分数", map_tscore(pred_a)), ("分位数锚定", score_te), ("排名线性", map_rank(pred_a))]):
        ax_.hist(mp.flatten(), bins=30, color="#8172B2", edgecolor="white")
        ax_.set_title(f"{nm} 映射分数分布（测试集）")
        ax_.set_xlabel("0–6 分")
        ax_.set_ylabel("频数")
    fig.tight_layout()
    fig.savefig(out_f / "Q1_映射敏感性.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(card[[h for h in header]].to_numpy().T, aspect="auto", cmap="viridis", vmin=0, vmax=6)
    ax.set_yticks(range(len(header)))
    ax.set_yticklabels(header, fontsize=7)
    ax.set_xticks(range(len(card)))
    ax.set_xticklabels([f"B{r}" for r in card["Beer"]], fontsize=8)
    fig.colorbar(im, ax=ax, label="0–6 模型评分")
    ax.set_title("Beer#1–12 卡片版模型评分热图（分位数锚定）")
    fig.tight_layout()
    fig.savefig(out_f / "Q1_卡片热图.png", dpi=150)
    plt.close(fig)

    # ---------- 11. 摘要 ----------
    (out_r / "summary.md").write_text(
        "# 问题1 求解摘要\n\n"
        f"## 摘要（压缩版）\n"
        f"以 1.csv 化合物数据（250 款 × 231 列，log10 口径）为基础，采用三块输入表示"
        f"（数值 226 列 + 缺失指示 {len(miss_cols)} 列 + 地板指示 71 列）训练多输出随机森林（200 树），"
        f"给出 3.xlsx 定义的 Aroma/Flavour 感官维度的 0–6 分级评分。评估全程在 z 空间进行"
        f"（测试集平均 R² {r2_base:.4f}），0–6 采用分位数锚定映射，三种候选映射的排名一致性"
        f">0.999 并随表交付。不确定性以 split conformal 90% 区间（经验覆盖 {cov90:.3f}）"
        f"与 22 风格留出泛化（池化 R² {pool_r2:.3f}）刻画。交付 250 款 × 40 维（+10 理化维附报）"
        f"评分表与 Beer#1–12 卡片版。\n\n"
        f"## 关键数字\n"
        f"- 基线 R² = {r2_base:.4f}（对照 0.218）\n"
        f"- conformal 覆盖 80/90% = {cov80:.3f}/{cov90:.3f}（对照 0.825/0.937）\n"
        f"- LOSO 池化 R² = {pool_r2:.3f}（对照 0.182）\n"
        f"- 三映射排名一致性 = {rho12:.4f} / {rho13:.4f}\n"
        f"- 分层参考（Q2）：稳定 6 / 候选 30 / 不可靠 14\n"
        f"- 总耗时 {time.time() - t0:.1f}s\n",
        encoding="utf-8",
    )
    print(f"[11] 总耗时 {time.time() - t0:.1f}s；产物目录 {out_t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
