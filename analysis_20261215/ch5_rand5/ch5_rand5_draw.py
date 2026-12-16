# -*- coding: utf-8 -*-
"""从随机五套逐分子结果和统计表重画图 5–8。

先运行 ch5_rand5_stats.py，再将图和绘图数值写至 analysis_20261215/ch5_outputs/。
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TMP = Path(__file__).resolve().parent
OUT = ROOT / "analysis_20261215" / "ch5_outputs"
RES = json.loads((OUT / "复算汇总_随机五套.json").read_text(encoding="utf-8"))
d = pd.read_csv(TMP / "逐分子_随机五套.csv", encoding="utf-8-sig")
t14 = pd.read_csv(OUT / "表14_近邻分档_随机五套.csv", encoding="utf-8-sig")
assert len(d) == 1424 and len(t14) == 4
manifest = {"图5": {}, "图6": {}, "图7": {}, "图8": {}}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------- 图 5 / 图 6 ----------------
红 = "#C0392B"
蓝 = "#2C6FAF"


def bar_plot(表, 标题, 纵标, 色, kind, 路径, 特殊小数=False):
    x = np.arange(len(表))
    值 = [r["平方误差份额"] if kind == "pct" else r["平均绝对误差"] for _, r in 表.iterrows()]
    fig, ax = plt.subplots(figsize=(6.7, 4), dpi=300)
    ax.bar(x, 值, width=0.55, color=色)
    for xi, v in zip(x, 值):
        if kind == "pct":
            fmt = "%.3f%%" if (特殊小数 and v < 0.01) else "%.2f%%"
            文 = fmt % v
        else:
            文 = "%.2f 度" % v
        ax.text(xi, v + max(值) * 0.03, 文, ha="center", va="bottom", color=色, fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n%d 条" % (r["档"], r["条数"]) for _, r in 表.iterrows()], fontsize=10)
    ax.set_ylabel(纵标, fontsize=11)
    ax.set_title(标题, fontsize=12)
    ax.set_ylim(0, max(值) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    fig.savefig(路径)
    plt.close(fig)
    return 值


零条 = int(t14.loc[0, "条数"])
零占 = float(t14.loc[0, "占比"])
图5题 = "零邻居的 %.1f%% 扛了 %.2f%% 的平方误差" % (零占, t14.loc[0, "平方误差份额"])
assert 图5题 == "零邻居的 62.0% 扛了 74.36% 的平方误差", 图5题
图5值 = bar_plot(t14, 图5题, "占总体平方误差的份额（%）", 红, "pct", OUT / "图5_近邻误差份额.png", 特殊小数=True)
manifest["图5"] = dict(标题=图5题, 柱值=[float(v) for v in 图5值], 柱顶标注=["74.36%", "22.60%", "3.03%", "0.004%"],
                     x档标签=["0 个\n883 条", "1 到 2 个\n436 条", "3 到 5 个\n98 条", "6 到 10 个\n7 条"])

图6题 = "有邻居就降到 %.0f 度附近，六个以上只剩 %.0f 度" % (t14.loc[1, "平均绝对误差"], round(t14.loc[3, "平均绝对误差"]))
if t14.loc[3, "平均绝对误差"] < 3:
    图6题 = "有邻居就降到 %.0f 度附近，六个以上只剩 %.1f 度" % (t14.loc[1, "平均绝对误差"], t14.loc[3, "平均绝对误差"])
assert 图6题 == "有邻居就降到 19 度附近，六个以上只剩 2.4 度", 图6题
图6值 = bar_plot(t14, 图6题, "平均绝对误差（度）", 蓝, "deg", OUT / "图6_近邻平均误差.png")
manifest["图6"] = dict(标题=图6题, 柱值=[float(v) for v in 图6值], 柱顶标注=["25.56 度", "19.26 度", "15.96 度", "2.40 度"],
                     x档标签=["0 个\n883 条", "1 到 2 个\n436 条", "3 到 5 个\n98 条", "6 到 10 个\n7 条"])
print("图5题：", 图5题)
print("图6题：", 图6题)

# ---------------- 图 7（draw_fig7_new 样式） ----------------
d["残差"] = d["真值"] - d["预测_随机五套均值"]
band_t = [0, 150, 200, 250, 300, 350, 999]
band_p = [0, 150, 200, 250, 300, 999]
lab_t = ["<150", "150–200", "200–250", "250–300", "300–350", "≥350"]
lab_p = ["<150", "150–200", "200–250", "250–300", "≥300"]
g1 = d.groupby(pd.cut(d["真值"], band_t), observed=True)["残差"].agg(["count", "mean"])
g2 = d.groupby(pd.cut(d["预测_随机五套均值"], band_p), observed=True)["残差"].agg(["count", "mean"])
for lab, v in zip(lab_t, g1["mean"].to_numpy(float)):
    r = [x for x in RES["A4a_图7"]["truth"] if x["档"] == lab][0]
    assert abs(v - r["残差均值"]) < 1e-10
for lab, v in zip(lab_p, g2["mean"].to_numpy(float)):
    r = [x for x in RES["A4a_图7"]["pred"] if x["档"] == lab][0]
    assert abs(v - r["残差均值"]) < 1e-10

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=300, sharey=True)
for ax, g, lab, color, title in [
    (axes[0], g1, lab_t, "#c0392b", "按真值分档（部署时拿不到真值）"),
    (axes[1], g2, lab_p, "#2c6fb5", "按预测值分档（部署时的真实情形）")]:
    x = np.arange(len(g))
    ax.axhline(0, color="#666666", lw=1.0)
    ax.plot(x, g["mean"], "o-", color=color, ms=8, lw=2.2)
    for i, v in enumerate(g["mean"]):
        ax.text(i, v + (4 if v >= 0 else -8), f"{v:+.1f}", ha="center", fontsize=9, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(lab, fontsize=8.6, rotation=30, ha="right")
    ax.set_title(title, fontsize=10.5, pad=8)
    ax.set_xlabel("温度档（度）", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
axes[0].set_ylabel("残差均值（真值减预测，度）", fontsize=10.5)
axes[0].set_ylim(-26, 78)
末档 = float(g1["mean"].iloc[-1])
预最大 = float(g2["mean"].max())
图7题 = "同一批预测、两种分档：末档低估从 %.0f 度缩到 %.0f 度" % (round(abs(末档)), round(预最大))
assert 图7题 == "同一批预测、两种分档：末档低估从 64 度缩到 8 度", 图7题
fig.suptitle(图7题, fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(OUT / "图7_两套分档对比.png", dpi=300, bbox_inches="tight")
plt.close(fig)
manifest["图7"] = dict(标题=图7题, 按真值分档标签=[f"{v:+.1f}" for v in g1["mean"]],
                     按预测分档标签=[f"{v:+.1f}" for v in g2["mean"]],
                     按真值条数=[int(v) for v in g1["count"]], 按预测条数=[int(v) for v in g2["count"]])
print("图7题：", 图7题)
print("按真值：", g1.round(4).to_string())
print("按预测：", g2.round(4).to_string())

# ---------------- 图 8（draw_fig8_new 样式） ----------------
rows = RES["A4b_表15_随机五套"]
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def draw8(outpath):
    labels9 = ["0–150\n对 150–200", "150–200\n对 200–250", "200–250\n对 250–300",
               "250–300\n对 300–350", "300–350\n对 350 以上"]
    area = np.array([r["auc"] for r in rows])
    lo = np.array([r["lo"] for r in rows])
    hi = np.array([r["hi"] for r in rows])
    n9 = ["%d / %d" % (r["n_low"], r["n_high"]) for r in rows]
    assert len(area) == 5
    x9 = np.arange(len(area))
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)
    ax.axhspan(0.45, 0.55, color="#e6e6e6", alpha=0.8, zorder=0)
    ax.axhline(0.5, color="#666666", lw=1.0, ls="--", zorder=1)
    ax.text(-0.42, 0.503, "随机线 0.5", fontsize=9, color="#444444", va="bottom")
    for i in range(len(area)):
        color = "#c0392b" if i == len(area) - 1 else "#2c6fb5"
        ax.errorbar(x9[i], area[i], yerr=[[area[i] - lo[i]], [hi[i] - area[i]]],
                    fmt="o", ms=9, color=color, ecolor=color,
                    elinewidth=2.2, capsize=7, capthick=2.2, zorder=3)
        ax.text(x9[i], hi[i] + 0.022, f"{area[i]:.3f}", ha="center", fontsize=10,
                color=color, fontweight="bold")
        ax.text(x9[i], 0.455, n9[i], ha="center", fontsize=8.2, color="#555555")
    ax.set_xticks(x9)
    ax.set_xticklabels(labels9, fontsize=9.5)
    ax.set_xlim(-0.6, len(area) - 0.4)
    ax.set_ylim(0.44, 0.95)
    ax.set_ylabel("受试者工作特征曲线下面积\n（1 完全分得开，0.5 纯随机）", fontsize=10.5)
    ax.set_title("模型用预测值区分相邻真值档的能力：越往高温越差，最后一对落入随机区间",
                 fontsize=11, pad=12)
    ax.annotate(f"区间下界 {lo[-1]:.3f}\n跨过随机线", xy=(x9[-1], lo[-1]), xytext=(x9[-1] - 0.85, 0.60),
                fontsize=9, color="#c0392b",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2))
    clean(ax)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


draw8(OUT / "图8_相邻档可区分性.png")
manifest["图8"] = dict(标题="模型用预测值区分相邻真值档的能力：越往高温越差，最后一对落入随机区间",
                     ROC点标注=[f"{r['auc']:.3f}" for r in rows],
                     误差棒=[f"[{r['lo']:.3f}, {r['hi']:.3f}]" for r in rows],
                     注释=f"区间下界 {rows[-1]['lo']:.3f}\n跨过随机线",
                     对间条数=[f"{r['n_low']} / {r['n_high']}" for r in rows])
print("图8 ROC：", manifest["图8"]["ROC点标注"])
print("图8 区间：", manifest["图8"]["误差棒"])
print("图8 注释：", manifest["图8"]["注释"])
(OUT / "作图数字_随机五套.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
print("写出四张图和绘图数值 JSON 到", OUT)
