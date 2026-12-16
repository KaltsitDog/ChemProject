# -*- coding: utf-8 -*-
"""四个回归模型等权集成「真量子特征版」在随机五套上的重算，以及与两种占位版的对照。

三条输入（全部是现成折外预测，本脚本不训练任何模型）：
  集成 fill    data/pred/ens4_91/<套>/f<折>.npy + f<折>_row.npy
               124 列 = 120 列 Mordred + 4 列真量子值（max_wbo / C-NO2 / N-NO2 / O-NO2）
  集成 base0   data/pred/ens4_91_120col_placeholder/<套>/...   120 列，完全没有量子列
  集成 base    data/pred/ens4_91_base_nan/<套>/...        124 列，但 4 列全 NaN
               用于隔离「同样是 124 列，填真值 vs 全空」

  图    data/pred/gnn91/<套>/f<折>_s{1,2,3}.npy（三种子先平均）+ f<折>_row.npy
  表格  data/pred/tabpfn_91_20261214/<套>/<套>_f<折>.npz（键 row、pred）

口径：主表 1,424 条；每折只在「该折 test × 主表」上算指标，十折平均，五套再平均。
断言：所有来源的 row 逐折完全相同，并与折表 test 行一致；每套十折主表样本合计 = 1,424；主表分子每套只出现一次。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "verify" / "ensemble_scores_20261215"
GNN = DATA / "pred" / "gnn91"
TAB = DATA / "pred" / "tabpfn_91_20261214"
QFILL = DATA / "pred" / "ens4_91"
QBASE = DATA / "pred" / "ens4_91_base_nan"
Q120 = DATA / "pred" / "ens4_91_120col_placeholder"
SETS = ["random_s114514", "random_s2024", "random_s777", "random_s2025", "random_s2026"]
W_TAB = 0.67
W_GNN = 0.33

COMBOS = ["ens_fill", "ens_base0", "ens_base",
          "g_ens_fill", "g_ens_base0", "g_ens_base",
          "three_fill", "three_base0", "three_base",
          "g_tab", "fused", "gnn", "tab"]


def metrics(t, p):
    e = t - p
    return (float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()),
            float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean())))


def load_arm(root, proto, k):
    p = np.load(root / proto / ("f%d.npy" % k))
    r = np.load(root / proto / ("f%d_row.npy" % k)).astype(int)
    assert len(p) == len(r), (str(root), proto, k, len(p), len(r))
    return r, p


def main():
    z = np.load(DATA / "主口径池_20261130.npz", allow_pickle=True)
    y = np.asarray(z["y"], float)
    main_mask = np.asarray(z["是主表"], bool)
    n = len(y)
    assert int(main_mask.sum()) == 1424

    per_set = {}       # 每套每组合的十折指标
    per_set_mol = {}   # 每套每组合的逐分子折外预测（长度 2471，只在主表位置有值）
    for proto in SETS:
        folds = {c: [] for c in COMBOS}
        per_mol = {c: np.full(n, np.nan) for c in COMBOS}
        seen = np.zeros(n, int)
        tot_main = 0
        for k in range(10):
            re_, e_fill = load_arm(QFILL, proto, k)
            rb_, e_base = load_arm(QBASE, proto, k)
            r0_, e_120 = load_arm(Q120, proto, k)
            gd = GNN / proto
            g = np.mean([np.load(gd / ("f%d_s%d.npy" % (k, s))) for s in (1, 2, 3)], axis=0)
            gr = np.load(gd / ("f%d_row.npy" % k)).astype(int)
            dz = np.load(TAB / proto / ("%s_f%d.npz" % (proto, k)), allow_pickle=True)
            tr_ = np.asarray(dz["row"]).astype(int)
            t = np.asarray(dz["pred"], float)
            fold_df = pd.read_csv(DATA / "folds2471" / proto / ("data_f%d.csv" % k), encoding="utf-8-sig")
            折测行 = fold_df.loc[fold_df["split"] == "test", "row"].to_numpy(int)
            assert np.array_equal(np.sort(折测行), np.sort(gr)), (proto, k, "预测行不等于折表 test 行")

            # 各路预测的逐折行号必须完全相同
            assert np.array_equal(re_, gr), (proto, k, "集成(fill) 与 图 行号不一致")
            assert np.array_equal(rb_, gr), (proto, k, "集成(base) 与 图 行号不一致")
            assert np.array_equal(r0_, gr), (proto, k, "集成(base0) 与 图 行号不一致")
            assert np.array_equal(tr_, gr), (proto, k, "表格 与 图 行号不一致")
            assert len(g) == len(t) == len(e_fill) == len(e_base) == len(e_120) == len(gr)

            keep = main_mask[gr] & np.isfinite(y[gr])
            rows = gr[keep]
            yy = y[rows]
            ef, eb, e0 = e_fill[keep], e_base[keep], e_120[keep]
            gg, tt = g[keep], t[keep]
            for arr in (ef, eb, e0, gg, tt):
                assert np.isfinite(arr).all()
            tot_main += len(rows)

            vals = {
                "ens_fill": ef,
                "ens_base0": e0,
                "ens_base": eb,
                "g_ens_fill": 0.5 * (gg + ef),
                "g_ens_base0": 0.5 * (gg + e0),
                "g_ens_base": 0.5 * (gg + eb),
                "three_fill": (gg + tt + ef) / 3.0,
                "three_base0": (gg + tt + e0) / 3.0,
                "three_base": (gg + tt + eb) / 3.0,
                "g_tab": 0.5 * (gg + tt),
                "fused": W_TAB * tt + W_GNN * gg,
                "gnn": gg,
                "tab": tt,
            }
            for c, v in vals.items():
                folds[c].append(metrics(yy, v))
                per_mol[c][rows] = v
            seen[rows] += 1

        assert tot_main == 1424, (proto, tot_main)
        assert np.all(seen[main_mask & np.isfinite(y)] == 1), (proto, "主表分子重复覆盖或漏掉")
        per_set[proto] = {c: np.array(folds[c]) for c in COMBOS}
        per_set_mol[proto] = per_mol

    result = {}
    print("=" * 88)
    print("一、每条组合逐折平均，再五套平均（主表 1,424 条）")
    print("%-14s %9s %12s %12s %12s" % ("组合", "决定系数", "平均绝对误差", "均方根误差", "套间标准差"))
    for c in COMBOS:
        a = np.array([per_set[s][c].mean(axis=0) for s in SETS])
        result[c] = dict(r2=float(a[:, 0].mean()), mae=float(a[:, 1].mean()), rmse=float(a[:, 2].mean()),
                         sd_set_r2=float(a[:, 0].std(ddof=1)),
                         per_set=[[float(x) for x in row] for row in a])
        print("%-14s %9.4f %12.4f %12.4f %12.4f"
              % (c, a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 0].std(ddof=1)))

    print("=" * 88)
    print("二、那 4 列真值值多少（同一批五套，逐套配对）")
    for a_name, b_name, label in [
        ("ens_fill", "ens_base0", "集成 124 列真值  vs  120 列无量子"),
        ("ens_fill", "ens_base", "集成 124 列真值  vs  124 列全 NaN"),
        ("g_ens_fill", "g_ens_base0", "图＋集成 真值  vs  无量子"),
        ("three_fill", "three_base0", "三路等权 真值  vs  无量子"),
    ]:
        da = np.array([per_set[s][a_name].mean(axis=0) for s in SETS])
        db = np.array([per_set[s][b_name].mean(axis=0) for s in SETS])
        d = da - db
        print("  %-30s Δ决定系数 %+.4f（%d/5 套变好）  Δ平均绝对误差 %+.3f 度（%d/5 套变好）"
              % (label, d[:, 0].mean(), int((d[:, 0] > 0).sum()),
                 d[:, 1].mean(), int((d[:, 1] < 0).sum())))
        result["delta_%s_minus_%s" % (a_name, b_name)] = dict(
            dr2=float(d[:, 0].mean()), dmae=float(d[:, 1].mean()),
            better_r2=int((d[:, 0] > 0).sum()), better_mae=int((d[:, 1] < 0).sum()))

    print("=" * 88)
    print("三、表 11 第 1 行与第 2 行的逐分子配对（换成表格后误差降多少；90% 区间）")
    sel = main_mask & np.isfinite(y)
    yy = y[sel]

    def stack(c):
        acc = np.zeros(n)
        for proto in SETS:
            acc[sel] += per_set_mol[proto][c][sel]
        return acc[sel] / len(SETS)

    p_tab = stack("g_tab")
    e_tab = np.abs(yy - p_tab)
    q90 = 1.6448536269514722
    for c in ["g_ens_fill", "g_ens_base0"]:
        p_c = stack(c)
        d = np.abs(yy - p_c) - e_tab
        se = d.std(ddof=1) / np.sqrt(len(d))
        m_c, m_t = metrics(yy, p_c), metrics(yy, p_tab)
        print("  [%-11s] 逐分子平均 %.4f / %.4f 度；换成表格后平均降 %.4f 度，90%% 区间 [%.4f, %.4f]，表格更好 %d/%d"
              % (c, m_c[0], m_c[1], d.mean(), d.mean() - q90 * se, d.mean() + q90 * se,
                 int((d > 0).sum()), len(d)))
        print("               逐分子平均预测的指标：图＋集成 %.4f / 图＋表格 %.4f 度，两者差 %.4f 度"
              % (m_c[1], m_t[1], m_c[1] - m_t[1]))
        print("               表11逐折均值两行相减：%.4f − %.4f = %.4f 度"
              % (result[c]["mae"], result["g_tab"]["mae"], result[c]["mae"] - result["g_tab"]["mae"]))
        result["pair_%s_vs_gtab" % c] = dict(mean=float(d.mean()),
                                             lo=float(d.mean() - q90 * se),
                                             hi=float(d.mean() + q90 * se),
                                             better=int((d > 0).sum()), n=int(len(d)),
                                             mae_of_means=float(result[c]["mae"] - result["g_tab"]["mae"]))

    print("=" * 88)
    print("四、表 11 第 3 行相对第 2 行（三条路线等权 减 图＋表格各半；第 2 行更好则差为正）")
    for c in ["three_fill", "three_base0"]:
        print("  [%-11s] 决定系数差 %.4f，平均绝对误差差 %.2f 度"
              % (c, result["g_tab"]["r2"] - result[c]["r2"],
                 result[c]["mae"] - result["g_tab"]["mae"]))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "集成真量子五套_91.json").write_text(
        json.dumps(dict(w_tab=W_TAB, w_gnn=W_GNN, fold_sets=SETS, result=result),
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("落盘", OUT / "集成真量子五套_91.json")


if __name__ == "__main__":
    main()
