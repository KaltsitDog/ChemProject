# -*- coding: utf-8 -*-
"""复算随机五套逐分子误差、近邻分档和方差分解。

读取本目录的逐分子 CSV 和对照表，写分析 CSV 与 JSON 到 analysis_20261215/ch5_outputs/。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")

TMP = Path(__file__).resolve().parent
ROOT = TMP.parents[1]
OUT = ROOT / "analysis_20261215" / "ch5_outputs"
OUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(TMP / "逐分子_随机五套.csv", encoding="utf-8-sig")
assert len(d) == 1424
y = d["真值"].to_numpy(float)
p = d["预测_随机五套均值"].to_numpy(float)
nmed = d["邻居数_随机五套中位"].to_numpy(int)
resid = y - p
e2 = resid ** 2
out = {}


def murcko(s):
    m = Chem.MolFromSmiles(str(s))
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=True) if m is not None else None


def mae(a, b):
    return float(np.abs(a - b).mean())


def r2(a, b):
    return float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())


print("== 0. 总量")
overall = dict(n=int(len(d)), mae=mae(y, p), r2=r2(y, p), rmse=float(np.sqrt(e2.mean())),
               mse=float(e2.mean()), big_gt40=int((np.abs(resid) > 40).sum()),
               big_rate=float(100 * (np.abs(resid) > 40).mean()))
print(overall)
assert abs(overall["r2"] - 0.7779945602292243) < 1e-10
assert abs(overall["mae"] - 22.85961800310322) < 1e-9
assert overall["big_gt40"] == 224
out["总体"] = overall

# ---------------- A1a 三项分解（按真值三档） ----------------
print("\n== A1a 三档残差平方的三项分解")
bins = [(-np.inf, 150), (150, 250), (250, np.inf)]
idx = [np.flatnonzero((y > lo) & (y <= hi)) for lo, hi in bins]
assert [len(ix) for ix in idx] == [424, 710, 290]
rbar = resid.mean()
global_term = rbar ** 2
between = sum(len(ix) / len(y) * (resid[ix].mean() - rbar) ** 2 for ix in idx)
within = sum(len(ix) / len(y) * resid[ix].var() for ix in idx)
total = e2.mean()
closure = abs(global_term + between + within - total)
assert closure < 1e-9
A1a = dict(total_mse=float(total), global_term=float(global_term), global_pct=float(100 * global_term / total),
          between=float(between), between_pct=float(100 * between / total),
          within=float(within), within_pct=float(100 * within / total), closure=float(closure),
          bins=["(150] 及以下", "(150,250]", "(250] 以上"], counts=[int(len(ix)) for ix in idx],
          means=[float(resid[ix].mean()) for ix in idx], variances=[float(resid[ix].var()) for ix in idx])
print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in A1a.items() if k not in ("bins",)})
assert abs(A1a["within_pct"] - 79.41) < 0.011, A1a["within_pct"]

# 用单套对照核验三项分解公式
old = pd.read_csv(TMP / "既有_permol2471.csv", encoding="utf-8-sig")
old = old[old["proto"] == "random_s114514"].copy()
assert len(old) == 1424
yo = old["y"].to_numpy(float)
po = old["gnn_tab"].to_numpy(float)
ro = yo - po
old_total = (ro ** 2).mean()
old_glob = ro.mean() ** 2
old_idx = [np.flatnonzero((yo > lo) & (yo <= hi)) for lo, hi in bins]
old_between = sum(len(ix) / len(yo) * (ro[ix].mean() - ro.mean()) ** 2 for ix in old_idx)
old_within = sum(len(ix) / len(yo) * ro[ix].var() for ix in old_idx)
assert abs(100 * old_within / old_total - 76.71) < 0.011
assert abs(100 * old_glob / old_total - 0.22) < 0.011
assert abs(100 * old_between / old_total - 23.07) < 0.011
print("单套对照：全局 %.2f%% 档间 %.2f%% 档内 %.2f%%" % (100 * old_glob / old_total, 100 * old_between / old_total, 100 * old_within / old_total))
A1a["old_E596"] = dict(global_pct=float(100 * old_glob / old_total), between_pct=float(100 * old_between / old_total),
                        within_pct=float(100 * old_within / old_total), total_mse=float(old_total))
out["A1a_三档三项分解"] = A1a

# ---------------- A1b/A1c 骨架分解 ----------------
print("\n== A1b/A1c 骨架分解（成员>=3 的骨架）")
d["骨架"] = d["smiles"].map(murcko)
assert d["骨架"].notna().all()
sizes = d.groupby("骨架").size()
big_scaf = sizes[sizes >= 3].index
sub = d[d["骨架"].isin(big_scaf)].reset_index(drop=True)
assert len(sub) == 864 and sub["骨架"].nunique() == 116, (len(sub), sub["骨架"].nunique())


def group_decomp(vals, groups):
    ser = pd.Series(vals)
    g = ser.groupby(groups)
    n = len(ser)
    tot = float(ser.var(ddof=0))
    gm = float(ser.mean())
    wvar = 0.0
    bvar = 0.0
    for _, idxs in g.indices.items():
        v = vals[idxs]
        w = len(idxs) / n
        wvar += w * float(v.var(ddof=0))
        bvar += w * (float(v.mean()) - gm) ** 2
    assert abs(wvar + bvar - tot) < 1e-9
    return dict(total_var=tot, within=float(wvar), between=float(bvar),
                within_pct=float(100 * wvar / tot), between_pct=float(100 * bvar / tot),
                n=int(n), n_groups=int(len(g.indices)))


A1b = group_decomp((sub["真值"] - sub["预测_随机五套均值"]).to_numpy(float), sub["骨架"].to_numpy())
print("残差骨架分解：", {k: round(v, 4) if isinstance(v, float) else v for k, v in A1b.items()})
assert abs(A1b["within_pct"] - 87.86) < 0.011 and abs(A1b["between_pct"] - 12.14) < 0.011
A1c = group_decomp(sub["真值"].to_numpy(float), sub["骨架"].to_numpy())
print("实测温度骨架分解：", {k: round(v, 4) if isinstance(v, float) else v for k, v in A1c.items()})
assert abs(A1c["between_pct"] - 43.79) < 0.011 and abs(A1c["within_pct"] - 56.21) < 0.011
sd_within = sub.groupby("骨架")["真值"].std(ddof=0)
A1c["median_within_scaffold_sd"] = float(np.median(sd_within.to_numpy()))
A1c["overall_truth_sd"] = float(np.std(y))
A1c["median_within_sd_over_overall_sd"] = float(np.median(sd_within.to_numpy()) / np.std(y))
print("骨架内温度标准差中位 %.4f，全体真值标准差 %.4f，占比 %.2f%%" % (
        A1c["median_within_scaffold_sd"], A1c["overall_truth_sd"], 100 * A1c["median_within_sd_over_overall_sd"]))
out["A1b_残差骨架分解"] = A1b
out["A1c_实测温度骨架分解"] = A1c

# 单套对照的骨架残差分解
nbr_old = pd.read_csv(TMP / "既有_nbr2471_s114514.csv", encoding="utf-8-sig")
mo = old.merge(nbr_old[["row", "fold"]], on=["row", "fold"], how="inner")
assert len(mo) == 1424
mo["骨架"] = mo["smiles"].map(murcko)
sz = mo.groupby("骨架").size()
subo = mo[mo["骨架"].isin(sz[sz >= 3].index)].reset_index(drop=True)
assert len(subo) == 864 and subo["骨架"].nunique() == 116
old_sc = group_decomp((subo["y"] - subo["gnn_tab"]).to_numpy(float), subo["骨架"].to_numpy())
assert abs(old_sc["within_pct"] - 87.08) < 0.011 and abs(old_sc["between_pct"] - 12.92) < 0.011
print("单套对照的骨架残差分解：内 %.2f%% 间 %.2f%%" % (old_sc["within_pct"], old_sc["between_pct"]))
A1b["old_E596"] = old_sc
out["A1b_残差骨架分解"] = A1b
out["A1c_实测温度骨架分解"] = A1c

# ---------------- A2 表 14 / 图 5 / 图 6 ----------------
print("\n== A2 近邻四档")
bins_n = [("0 个", nmed == 0), ("1 到 2 个", (nmed >= 1) & (nmed <= 2)),
          ("3 到 5 个", (nmed >= 3) & (nmed <= 5)), ("6 到 10 个", (nmed >= 6) & (nmed <= 10))]
assert sum(int(m.sum()) for _, m in bins_n) == 1424
rows = []
for label, m in bins_n:
    ee = resid[m]
    rows.append(dict(档=label, 条数=int(m.sum()), 占比=float(100 * m.mean()),
                     平均绝对误差=float(np.abs(ee).mean()),
                     大误差率=float(100 * (np.abs(ee) > 40).mean()),
                     平方误差份额=float(100 * (ee ** 2).sum() / e2.sum()),
                     组均平方误差=float((ee ** 2).mean())))
t14 = pd.DataFrame(rows)
print(t14.round(4).to_string(index=False))
exp_n = [883, 436, 98, 7]
exp_mae = [25.56, 19.26, 15.96, 2.40]
exp_rate = [19.1, 11.0, 7.1, 0.0]
exp_share = [74.36, 22.60, 3.03, 0.004]
for i in range(4):
    assert rows[i]["条数"] == exp_n[i], rows[i]
    assert abs(rows[i]["平均绝对误差"] - exp_mae[i]) < 0.006, rows[i]
    assert abs(rows[i]["大误差率"] - exp_rate[i]) < 0.051, rows[i]
    assert abs(rows[i]["平方误差份额"] - exp_share[i]) < (0.006 if i < 3 else 0.0006), rows[i]
zero_m = nmed == 0
pos_m = nmed > 0
zero_stats = dict(zero_n=int(zero_m.sum()), zero_share=float(100 * zero_m.mean()),
                  zero_mse=float(e2[zero_m].mean()), nonzero_mse=float(e2[pos_m].mean()),
                  ratio=float(e2[zero_m].mean() / e2[pos_m].mean()),
                  zero_error_share=float(100 * e2[zero_m].sum() / e2.sum()),
                  diff_pp=float(100 * e2[zero_m].sum() / e2.sum() - 100 * zero_m.mean()),
                  max_neighbors=int(nmed.max()))
print(zero_stats)
assert abs(zero_stats["zero_mse"] - 1175.4) < 0.06 and abs(zero_stats["nonzero_mse"] - 661.6) < 0.06
assert abs(zero_stats["ratio"] - 1.78) < 0.006
assert abs(zero_stats["diff_pp"] - 12.4) < 0.051
t14.to_csv(OUT / "表14_近邻分档_随机五套.csv", index=False, encoding="utf-8-sig")
out["A2_表14"] = rows
out["A2_零邻居"] = zero_stats

# ---------------- A3 5.3 第 1 小节 ----------------
print("\n== A3 高温排序")
order = np.argsort(-p, kind="stable")
assert len(np.unique(p)) == 1424
top = order[:20]
top_true = y[top]
assert all(p[top[i]] >= p[top[i + 1]] for i in range(19))
ge300 = y >= 300
ge250 = y >= 250
assert int(ge300.sum()) == 115
assert int((y > 300).sum()) != 115
rho300 = float(spearmanr(p[ge300], y[ge300]).statistic)
rho250 = float(spearmanr(p[ge250], y[ge250]).statistic)
rhoall = float(spearmanr(p, y).statistic)
A3 = dict(top20_true_median=float(np.median(top_true)), top20_true_ge300=int((top_true >= 300).sum()),
          top20_true_gt300=int((top_true > 300).sum()), top20_cutoff_pred=float(p[top[19]]),
          top20_lowest_true=float(top_true.min()), top20_highest_true=float(top_true.max()),
          n_true_ge300=int(ge300.sum()), n_true_gt300=int((y > 300).sum()), n_true_ge250=int(ge250.sum()),
          spearman_ge300=rho300, spearman_ge250=rho250, spearman_all=rhoall,
          max_pred=float(p.max()), max_true=float(y.max()),
          n_true_ge300_pct=float(100 * ge300.mean()))
print(A3)
assert abs(A3["top20_true_median"] - 348.5) < 1e-9 and A3["top20_true_ge300"] == 18
assert abs(rho300 - 0.268) < 0.00051 and abs(rho250 - 0.552) < 0.00051 and abs(rhoall - 0.883) < 0.00051
assert abs(A3["max_pred"] - 368.3) < 0.051
pd.DataFrame({"名次": np.arange(1, 21), "池行号": d["池行号"].to_numpy(int)[top],
              "预测": p[top], "真值": y[top], "绝对误差": np.abs(y[top] - p[top])}).to_csv(
    OUT / "高温_预测前20名_随机五套.csv", index=False, encoding="utf-8-sig")
out["A3_高温"] = A3

# ---------------- A4 图 7 残差 ------------------------------------------------
print("\n== A4a 图 7 残差分档")
band_t = [0, 150, 200, 250, 300, 350, 999]
band_p = [0, 150, 200, 250, 300, 999]
lab_t = ["<150", "150–200", "200–250", "250–300", "300–350", "≥350"]
lab_p = ["<150", "150–200", "200–250", "250–300", "≥300"]
rows_band = []
for scheme, x, cuts, labs in [("truth", y, band_t, lab_t), ("pred", p, band_p, lab_p)]:
    g = pd.Series(resid).groupby(pd.cut(pd.Series(x), cuts), observed=True)
    st = g.agg(["count", "mean"])
    assert len(st) == len(labs)
    for i, lab in enumerate(labs):
        rows_band.append(dict(分档依据=scheme, 档=lab, 条数=int(st.iloc[i]["count"]),
                              残差均值=float(st.iloc[i]["mean"])))
band_df = pd.DataFrame(rows_band)
print(band_df.round(4).to_string(index=False))
tband = band_df[band_df["分档依据"] == "truth"].reset_index(drop=True)
pband = band_df[band_df["分档依据"] == "pred"].reset_index(drop=True)
assert abs(tband.loc[0, "残差均值"] - (-16.8)) < 0.051 and abs(tband.iloc[-1]["残差均值"] - 63.6) < 0.051
assert abs(pband["残差均值"].min() - (-2.19)) < 0.006 and abs(pband["残差均值"].max() - 7.55) < 0.006
span_pred = float(pband["残差均值"].max() - pband["残差均值"].min())
assert abs(span_pred - 9.74) < 0.006
band_df.to_csv(OUT / "图7_残差分档_随机五套.csv", index=False, encoding="utf-8-sig")
out["A4a_图7"] = dict(truth=tband.to_dict("records"), pred=pband.to_dict("records"),
                      pred_span=span_pred, truth_first=float(tband.loc[0, "残差均值"]),
                      truth_last=float(tband.iloc[-1]["残差均值"]))

# ---------------- A4 图 8 / 表 15 --------------------------------------------
print("\n== A4b 图 8 / 表 15 相邻真值档 ROC 与自助 2000 次")


def auc_table(truth, pred, seed=20261207, nboot=2000):
    rng = np.random.default_rng(seed)
    rows = []
    bands_cut = [0, 150, 200, 250, 300, 350, 999]
    for i in range(len(bands_cut) - 2):
        lo, hi, nxt = bands_cut[i], bands_cut[i + 1], bands_cut[i + 2]
        a = pred[(truth >= lo) & (truth < hi)]
        b = pred[(truth >= hi) & (truth < nxt)]
        if len(a) < 5 or len(b) < 5:
            continue
        lab = np.r_[np.zeros(len(a)), np.ones(len(b))]
        score = np.r_[a, b]
        point = float(roc_auc_score(lab, score))
        boots = []
        for _ in range(nboot):
            ia = rng.integers(0, len(a), len(a))
            ib = rng.integers(0, len(b), len(b))
            bl = np.r_[np.zeros(len(ia)), np.ones(len(ib))]
            bs = np.r_[a[ia], b[ib]]
            if bl.sum() == 0 or bl.sum() == len(bl):
                continue
            boots.append(roc_auc_score(bl, bs))
        boots = np.array(boots)
        rows.append(dict(low=f"{lo}-{hi}", high=f"{hi}-{nxt}", n_low=int(len(a)), n_high=int(len(b)),
                         auc=point, lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                         n_boot=int(len(boots))))
    return rows


new_auc = auc_table(y, p)
for r in new_auc:
    print("%-9s vs %-9s n=%d/%d AUC %.4f [%.4f, %.4f] (%d 次)" % (
        r["low"], r["high"], r["n_low"], r["n_high"], r["auc"], r["lo"], r["hi"], r["n_boot"]))
exp_auc = [0.854, 0.863, 0.826, 0.792, 0.633]
exp_lo = [0.0, 0.0, 0.0, 0.0, 0.511]
exp_hi = [1.0, 1.0, 1.0, 1.0, 0.756]
for i, r in enumerate(new_auc):
    assert abs(r["auc"] - exp_auc[i]) < 0.00051, (i, r)
    if i == 4:
        assert abs(r["lo"] - exp_lo[i]) < 0.00051 and abs(r["hi"] - exp_hi[i]) < 0.00051, r
    assert r["n_boot"] == 2000
roca = pd.DataFrame(new_auc)
roca.to_csv(OUT / "表15_相邻真值档ROC_随机五套.csv", index=False, encoding="utf-8-sig")
out["A4b_表15_随机五套"] = new_auc

# 可选的跨划分 ROC 回归检查使用单独生成的逐分子预测。
old11_path = TMP.parent / "neighbor" / "近邻_逐分子_91.csv"
if old11_path.is_file():
    old11 = pd.read_csv(old11_path, encoding="utf-8-sig")
    old11_auc = auc_table(old11["真值"].to_numpy(float), old11["预测_十一套均值"].to_numpy(float))
    print("十一套对照的 ROC 自助区间：")
    for r in old11_auc:
        print("  AUC %.4f [%.4f, %.4f]" % (r["auc"], r["lo"], r["hi"]))
    exp_old = [(0.848, 0.822, 0.874), (0.857, 0.829, 0.884), (0.819, 0.780, 0.856), (0.791, 0.728, 0.850), (0.619, 0.494, 0.744)]
    for r, (a, l, h) in zip(old11_auc, exp_old):
        assert abs(round(r["auc"], 3) - a) < 1e-9 and abs(round(r["lo"], 3) - l) < 1e-9 and abs(round(r["hi"], 3) - h) < 1e-9, (r, (a, l, h))
    out["A4b_旧十一套验证"] = old11_auc
else:
    print("未提供十一套逐分子预测，跳过该项 ROC 对照。")
out["A4b_自助参数"] = dict(seed=20261207, nboot=2000, method="每一对：低档内有放回抽 n_low 个、高档内抽 n_high 个；rng 一次初始化按五对顺序复用；sklearn roc_auc_score；np.percentile 2.5/97.5")

# ---------------- B 第 406 行（当前 425 行）逐数拆解 ----------------
print("\n== B 大误差段：单套对照")
old549 = pd.read_csv(TMP / "旧E549_四类分群_逐分子.csv", encoding="utf-8-sig")
assert len(old549) == 1424
y9 = old549["真值"].to_numpy(float)
p9 = old549["预测"].to_numpy(float)
m9 = old549["邻域温度均值"].to_numpy(float)
big9 = np.abs(p9 - y9) > 40
assert int(big9.sum()) == 252
cls9 = old549["类别"].to_numpy(object)
names = ["真无近邻", "两头被拉向中间", "中段邻居打架", "模型自偏"]
old_rows = []
for c in names:
    s = old549[cls9 == c]
    a = s["预测"].to_numpy(float) - s["邻域温度均值"].to_numpy(float)
    b = s["邻域温度均值"].to_numpy(float) - s["真值"].to_numpy(float)
    old_rows.append(dict(组=c, n=int(len(s)), 模型偏离均方=float((a ** 2).mean()), 邻居偏差均方=float((b ** 2).mean()),
                         邻居偏差均方根=float(np.sqrt((b ** 2).mean())), 模型偏离均方根=float(np.sqrt((a ** 2).mean())),
                         均方比=float((b ** 2).mean() / (a ** 2).mean()), 真值离邻均绝对中位=float(np.median(np.abs(b)))))
ord9 = old549[cls9 == "未分类"]
b_ord9 = ord9["邻域温度均值"].to_numpy(float) - ord9["真值"].to_numpy(float)
old_ord_med = float(np.median(np.abs(b_ord9)))
print("单套对照（252 条大误差）：")
for r in old_rows:
    print("  %-14s n=%3d 邻居偏差均方 %.2f (sqrt %.2f°) 模型偏离均方 %.2f (sqrt %.2f°) 均方比 %.2f 中位|b| %.2f" % (
        r["组"], r["n"], r["邻居偏差均方"], r["邻居偏差均方根"], r["模型偏离均方"], r["模型偏离均方根"], r["均方比"], r["真值离邻均绝对中位"]))
print("  未分类普通分子 %d 条，中位|b| %.4f" % (len(ord9), old_ord_med))
assert abs(old_rows[0]["邻居偏差均方"] - 6613.77) < 0.02 and abs(old_rows[1]["模型偏离均方"] - 906.57) < 0.02
assert abs(old_ord_med - 20.925) < 0.001
out["B_旧E549复现"] = dict(rows=old_rows, ordinary_n=int(len(ord9)), ordinary_median_abs_b=old_ord_med,
                            big_n=int(big9.sum()),
                            neighbor_sqrt_range=[float(min(r["邻居偏差均方根"] for r in old_rows)), float(max(r["邻居偏差均方根"] for r in old_rows))],
                            model_sqrt_range=[float(min(r["模型偏离均方根"] for r in old_rows)), float(max(r["模型偏离均方根"] for r in old_rows))],
                            squared_ratio_range=[float(min(r["均方比"] for r in old_rows)), float(max(r["均方比"] for r in old_rows))],
                            median_abs_b_range=[float(min(r["真值离邻均绝对中位"] for r in old_rows)), float(max(r["真值离邻均绝对中位"] for r in old_rows))])

print("\n== B 新口径：随机五套平均预测 + 五套平均最近五邻参照")
mb = d["前五邻均值_五套均值"].to_numpy(float)
sdb = d["前五邻标准差_五套均值"].to_numpy(float)
msb = d["最高相似度_五套均值"].to_numpy(float)
big = np.abs(p - y) > 40
assert int(big.sum()) == 224
cls = np.array(["未分类"] * len(d), dtype=object)
wu = big & (msb < 0.50)
cls[wu] = "真无近邻"
duan = big & (cls == "未分类") & (((y < 150) & (mb > y)) | ((y > 250) & (mb < y)))
cls[duan] = "两头被拉向中间"
med_sd_big = float(np.median(sdb[big]))
jia = big & (cls == "未分类") & (sdb > med_sd_big)
cls[jia] = "中段邻居打架"
zi = big & (cls == "未分类")
cls[zi] = "模型自偏"
assert int((cls != "未分类").sum()) == int(big.sum())
new_rows = []
for c in names:
    sel = cls == c
    a = p[sel] - mb[sel]
    b = mb[sel] - y[sel]
    assert len(a) > 0
    new_rows.append(dict(组=c, n=int(sel.sum()), 模型偏离均方=float((a ** 2).mean()), 邻居偏差均方=float((b ** 2).mean()),
                         邻居偏差均方根=float(np.sqrt((b ** 2).mean())), 模型偏离均方根=float(np.sqrt((a ** 2).mean())),
                         均方比=float((b ** 2).mean() / (a ** 2).mean()), 均方比开方=float(np.sqrt((b ** 2).mean() / (a ** 2).mean())),
                         真值离邻均绝对中位=float(np.median(np.abs(b))), 模型偏离绝对中位=float(np.median(np.abs(a)))))
print("大误差 |e|>40：%d 条；邻居打架门槛（大误差内 五套平均前五邻标准差中位）=%.4f 度" % (int(big.sum()), med_sd_big))
for r in new_rows:
    print("  %-14s n=%3d 邻居偏差均方 %8.2f (sqrt %5.2f°) 模型偏离均方 %8.2f (sqrt %5.2f°) 均方比 %5.2f (开方 %4.2f) 中位|b| %5.2f" % (
        r["组"], r["n"], r["邻居偏差均方"], r["邻居偏差均方根"], r["模型偏离均方"], r["模型偏离均方根"], r["均方比"], r["均方比开方"], r["真值离邻均绝对中位"]))
ordinary = ~big
b_ord = mb[ordinary] - y[ordinary]
new_ord_med = float(np.median(np.abs(b_ord)))
print("  未分类普通分子 %d 条，中位|b| %.4f" % (int(ordinary.sum()), new_ord_med))
# 全 224 条大误差的总体两分量（不分类，辅助看量级）
a_big = p[big] - mb[big]
b_big = mb[big] - y[big]
print("  全部 224 条大误差：邻居偏差均方 %.2f (sqrt %.2f°)，模型偏离均方 %.2f (sqrt %.2f°)，均方比 %.2f；交叉项均值 %.2f；合计均方 %.2f" % (
    (b_big ** 2).mean(), np.sqrt((b_big ** 2).mean()), (a_big ** 2).mean(), np.sqrt((a_big ** 2).mean()),
    (b_big ** 2).mean() / (a_big ** 2).mean(), 2 * (a_big * b_big).mean(), ((a_big + b_big) ** 2).mean()))
Bnew = dict(big_n=int(big.sum()), big_rate=float(100 * big.mean()), rows=new_rows, ordinary_n=int(ordinary.sum()),
            ordinary_median_abs_b=new_ord_med,
            neighbor_sqrt_range=[float(min(r["邻居偏差均方根"] for r in new_rows)), float(max(r["邻居偏差均方根"] for r in new_rows))],
            model_sqrt_range=[float(min(r["模型偏离均方根"] for r in new_rows)), float(max(r["模型偏离均方根"] for r in new_rows))],
            squared_ratio_range=[float(min(r["均方比"] for r in new_rows)), float(max(r["均方比"] for r in new_rows))],
            amplitude_ratio_range=[float(min(r["均方比开方"] for r in new_rows)), float(max(r["均方比开方"] for r in new_rows))],
            median_abs_b_range=[float(min(r["真值离邻均绝对中位"] for r in new_rows)), float(max(r["真值离邻均绝对中位"] for r in new_rows))],
            med_sd_big=med_sd_big,
            all_big_neighbor_mse=float((b_big ** 2).mean()), all_big_model_mse=float((a_big ** 2).mean()),
            all_big_neighbor_rmse=float(np.sqrt((b_big ** 2).mean())), all_big_model_rmse=float(np.sqrt((a_big ** 2).mean())),
            all_big_ratio=float((b_big ** 2).mean() / (a_big ** 2).mean()),
            all_big_cross=float(2 * (a_big * b_big).mean()), all_big_total_mse=float(((a_big + b_big) ** 2).mean()),
            ordinary_median_abs_a=float(np.median(np.abs(p[ordinary] - mb[ordinary]))))
print("新口径范围：邻居偏差均方根 %.2f 到 %.2f；模型偏离均方根 %.2f 到 %.2f；均方比 %.2f 到 %.2f；幅度比 %.2f 到 %.2f；中位|b| %.2f 到 %.2f；普通 %.2f" % (
    *Bnew["neighbor_sqrt_range"], *Bnew["model_sqrt_range"], *Bnew["squared_ratio_range"], *Bnew["amplitude_ratio_range"], *Bnew["median_abs_b_range"], new_ord_med))
out["B_新口径_四类"] = Bnew

# 逐分子表便于复核
btab = pd.DataFrame({"池行号": d["池行号"], "smiles": d["smiles"], "真值": y, "预测_五套均值": p,
                     "前五邻均值_五套均值": mb, "前五邻标准差_五套均值": sdb, "最高相似度_五套均值": msb,
                     "绝对误差": np.abs(resid), "模型偏离": p - mb, "邻居偏差": mb - y,
                     "大误差>40": big, "四类分组_新口径": cls})
btab.to_csv(OUT / "偏差拆解_逐分子_随机五套.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(new_rows).to_csv(OUT / "偏差拆解_四类_随机五套.csv", index=False, encoding="utf-8-sig")

# A1 tables
pd.DataFrame([
    dict(分解="档内/档间/全局（残差平方，三档）", 项="全局平均残差平方", 数值=A1a["global_term"], 占总体均方百分比=A1a["global_pct"]),
    dict(分解="档内/档间/全局（残差平方，三档）", 项="档间偏移", 数值=A1a["between"], 占总体均方百分比=A1a["between_pct"]),
    dict(分解="档内/档间/全局（残差平方，三档）", 项="档内残差方差", 数值=A1a["within"], 占总体均方百分比=A1a["within_pct"]),
    dict(分解="骨架残差（864条/116骨架）", 项="骨架间偏移", 数值=A1b["between"], 占总体均方百分比=A1b["between_pct"]),
    dict(分解="骨架残差（864条/116骨架）", 项="骨架内残差方差", 数值=A1b["within"], 占总体均方百分比=A1b["within_pct"]),
    dict(分解="实测温度（864条/116骨架）", 项="骨架间", 数值=A1c["between"], 占总体均方百分比=A1c["between_pct"]),
    dict(分解="实测温度（864条/116骨架）", 项="骨架内", 数值=A1c["within"], 占总体均方百分比=A1c["within_pct"]),
]).to_csv(OUT / "方差分解_随机五套.csv", index=False, encoding="utf-8-sig")

(OUT / "复算汇总_随机五套.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n写出：", OUT / "复算汇总_随机五套.json")
