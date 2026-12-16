# -*- coding: utf-8 -*-
"""在非主表 1,044 条上五折学融合权重：p = w × 表格 ＋ (1 − w) × 图，网格 0.01，最小化绝对误差和。

算法
----
  校准集：池里「非主表且温度有效」的 1,044 条。主表 1,424 条全程不参与定这个常数。
  输入：表格那一路 `data/pred/tabpfn_91_20261214/<套>/<套>_f<折>.npz` 的 `pred`，
        图那一路 `data/pred/gnn91/<套>/f<折>_s<种子>.npy` 三种子逐样本平均。
  拼法：随机五套各自十折，按行号把折外预测取算术平均（一行只出现一次）。
  五折：把这 1,044 条按行号确定性地切成五份（`numpy.array_split`，不洗牌）。
        逐折：训练侧 ＝ 另外四份，验证侧 ＝ 这一份。
  搜 w：网格 w ∈ {0.00, 0.01, …, 1.00}，取**训练侧绝对误差之和**最小的那个 w
        （不是最小二乘解析解，也不是均方误差）。
  合并：五折各得一个 w，取**中位**作为最终权重。
  评估：在主表 1,424 条上计算指标。主表标签未用于确定融合权重；
        逐折训练基模型时仍使用对应训练侧的主表标签。

冻结的五折权重为 0.67 / 0.66 / 0.77 / 0.70 / 0.67，中位数 0.67。

用法
----
  python code/server/学权重_91.py                    # 用包内 data/，结果写到 verify/融合权重_九比一.json
  python code/server/学权重_91.py --出 verify/重训/融合权重_重训.json   # --出 也可以给 json 文件路径
  python code/server/学权重_91.py --help             # 只看参数，不读数据
  python code/server/学权重_91.py --不写文件         # 只打印，不落盘

本脚本不训练任何模型：它只读包里现成的折外预测，把 101 个 w 各算一遍绝对误差和。
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          #<包根>/code/server
PKG = os.path.dirname(os.path.dirname(HERE))               #<包根>

默认池 = os.path.join(PKG, "data", "主口径池_20261130.npz")
默认表根 = os.path.join(PKG, "data", "pred", "tabpfn_91_20261214")
默认图根 = os.path.join(PKG, "data", "pred", "gnn91")
默认出 = os.path.join(PKG, "verify")
默认随机五 = "random_s114514,random_s2024,random_s777,random_s2025,random_s2026"

网格 = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def 读两路(池文件, 表根, 图根, 随机五):
    """按行号把五套十折的两路折外预测收起来，一行一个算术平均。"""
    z = np.load(池文件, allow_pickle = True)
    y = np.asarray(z["y"], float)
    是主 = np.asarray(z["是主表"], bool)
    可训 = np.isfinite(y)

    行表, 行图 = {}, {}
    for 套 in 随机五:
        d表 = os.path.join(表根, 套)
        文件们 = sorted(glob.glob(os.path.join(d表, "%s_f*.npz" % 套)))
        assert len(文件们) == 10, ("%s 的表格折文件 %d 个，应为 10" % (套, len(文件们)))
        for p in 文件们:
            k = int(os.path.basename(p).split("_f")[1].split(".")[0])
            z1 = np.load(p, allow_pickle = True)
            row = np.asarray(z1["row"], int)
            预 = np.asarray(z1["pred"], float).reshape(-1)
            图们 = []
            for sd in (1, 2, 3):
                q = os.path.join(图根, 套, ("f%d_s%d.npy" % (k, sd)))
                assert os.path.exists(q), ("缺图预测文件：%s" % q)
                图们.append(np.load(q))
            图行 = np.load(os.path.join(图根, 套, ("f%d_row.npy" % k)))
            图预 = np.mean(图们, axis = 0)
            assert row.shape == 预.shape == 图预.shape, (套, k)
            assert np.array_equal(图行, row), ("%s f%d 表图行号不一致" % (套, k))
            assert np.isfinite(预).all() and np.isfinite(图预).all(), (套, k)
            for r, a, b in zip(row.tolist(), 预.tolist(), 图预.tolist()):
                行表.setdefault(r, []).append(a)
                行图.setdefault(r, []).append(b)

    行号 = np.array(sorted(set(行表) & set(行图)), int)
    行号 = 行号[可训[行号]]
    assert len(行号) == 2468, len(行号)
    assert all(len(行表[r]) == 5 and len(行图[r]) == 5 for r in 行号.tolist()), \
        "有行不是五套各出现一次"
    表预 = np.array([np.mean(行表[r]) for r in 行号.tolist()], float)
    图预 = np.array([np.mean(行图[r]) for r in 行号.tolist()], float)
    真 = y[行号]
    return y, 是主, 行号, 表预, 图预, 真


def 学五折(非主, 表预, 图预, 真):
    """在非主表上做五折交叉学权重（按行号确定性地切成五份）。"""
    子号 = np.where(非主)[0]
    步 = len(子号) // 5          #原脚本这一行算出来没用上，照原样留着
    份们 = np.array_split(子号, 5)

    折权, 折误差 = [], []
    for i, 验 in enumerate(份们):
        训 = np.concatenate([份 for j, 份 in enumerate(份们) if j != i])
        最好的 = min(网格, key = lambda w: np.abs(w * 表预[训] + (1 - w) * 图预[训] - 真[训]).sum())
        折权.append(float(最好的))
        折误差.append(float(np.abs(最好的 * 表预[验] + (1 - 最好的) * 图预[验] - 真[验]).mean()))
    return 折权, 折误差, float(np.median(折权))


def 主表成绩(池文件, 表根, 图根, 随机五, w):
    """用学到的 w 在主表上算成绩（这一层只是报告，不参与定权重）。"""
    z = np.load(池文件, allow_pickle = True)
    y = np.asarray(z["y"], float)
    是主 = np.asarray(z["是主表"], bool)
    各套主 = {}
    for 套 in 随机五:
        各折 = []
        d表 = os.path.join(表根, 套)
        for p in sorted(glob.glob(os.path.join(d表, "%s_f*.npz" % 套))):
            k = int(os.path.basename(p).split("_f")[1].split(".")[0])
            z1 = np.load(p, allow_pickle = True)
            row = np.asarray(z1["row"], int)
            预 = np.asarray(z1["pred"], float).reshape(-1)
            图们 = [np.load(os.path.join(图根, 套, ("f%d_s%d.npy" % (k, sd))))
                   for sd in (1, 2, 3)]
            图行 = np.load(os.path.join(图根, 套, ("f%d_row.npy" % k)))
            assert np.array_equal(图行, row), (套, k)
            图预折 = np.mean(图们, axis = 0)
            掩 = 是主[row] & np.isfinite(y[row])
            真折 = y[row][掩]
            混 = w * 预[掩] + (1 - w) * 图预折[掩]
            e = 混 - 真折
            ss = ((真折 - 真折.mean()) ** 2).sum()
            各折.append((float(1 - (e ** 2).sum() / ss), float(np.abs(e).mean())))
        各套主[套] = (float(np.mean([x[0] for x in 各折])),
                     float(np.mean([x[1] for x in 各折])), len(各折))
    return 各套主


def 主():
    ap = argparse.ArgumentParser(
        description = "在非主表 1,044 条上五折学两路融合权重（网格 0.01、绝对误差和最小、取中位）。"
                      "不训练，只读包内现成折外预测。")
    ap.add_argument("--池", default = 默认池, help = "主口径池 npz，默认包内 data/主口径池_20261130.npz")
    ap.add_argument("--表根", default = 默认表根, help = "表格那一路产物根，默认包内 data/pred/tabpfn_91_20261214")
    ap.add_argument("--图根", default = 默认图根, help = "图那一路产物根，默认包内 data/pred/gnn91")
    ap.add_argument("--出", default = 默认出,
                    help = "结果 json 写到哪个目录或 .json 文件；目录时写 融合权重_九比一.json，默认包内 verify/")
    ap.add_argument("--随机五", default = 默认随机五, help = "逗号分隔的随机十折套名")
    ap.add_argument("--不写文件", action = "store_true", help = "只打印，不落盘")
    a = ap.parse_args()

    随机五 = [x for x in a.随机五.split(",") if x != ""]
    assert 随机五, "至少要给一套"
    assert os.path.exists(a.池), "池不存在：%s" % a.池
    for 套 in 随机五:
        assert os.path.isdir(os.path.join(a.表根, 套)), "缺表格那一路目录：%s" % os.path.join(a.表根, 套)
        assert os.path.isdir(os.path.join(a.图根, 套)), "缺图那一路目录：%s" % os.path.join(a.图根, 套)

    y, 是主, 行号, 表预, 图预, 真 = 读两路(a.池, a.表根, a.图根, 随机五)
    非主 = ~是主[行号]
    assert int(非主.sum()) == 1044, int(非主.sum())
    print("可训行数 %d ｜ 主表 %d ｜ 非主表 %d" % (行号.size, int((~非主).sum()), int(非主.sum())))

    折权, 折误差, w最终 = 学五折(非主, 表预, 图预, 真)
    print("五折学到的权重:", [round(x, 2) for x in 折权], "｜ 中位", w最终)
    print("五折验证集上的平均绝对误差:", [round(x, 2) for x in 折误差],
          "｜ 中位", round(float(np.median(折误差)), 2))

    各套主 = 主表成绩(a.池, a.表根, a.图根, 随机五, w最终)
    print()
    print("=== 用 w = %.2f 在主表上的成绩 ===" % w最终)
    for 套, v in 各套主.items():
        print("%-16s %2d 折  R2 %.4f  MAE %.2f" % (套, v[2], v[0], v[1]))
    汇总 = (float(np.mean([v[0] for v in 各套主.values()])),
            float(np.mean([v[1] for v in 各套主.values()])))
    print("随机五套平均：R2 %.4f ｜ MAE %.2f" % 汇总)

    if a.不写文件:
        print("（--不写文件：结果没落盘）")
        return 0
    if a.出.lower().endswith(".json"):
        出文件 = a.出
        父 = os.path.dirname(出文件)
        if 父:
            os.makedirs(父, exist_ok = True)
    else:
        os.makedirs(a.出, exist_ok = True)
        出文件 = os.path.join(a.出, "融合权重_九比一.json")
    with open(出文件, "w", encoding = "utf-8") as f:
        json.dump({
            "w_表格": w最终, "五折": 折权, "五折验证误差": 折误差,
            "非主表条数": int(非主.sum()), "主表条数": int((~非主).sum()),
            "主表成绩": {k: {"R2": v[0], "MAE": v[1], "折数": v[2]} for k, v in 各套主.items()},
            "随机五套平均": {"R2": 汇总[0], "MAE": 汇总[1]},
        }, f, ensure_ascii = False, indent = 1)
    print("结果写到 %s" % 出文件)
    return 0


if __name__ == "__main__":
    raise SystemExit(主())
