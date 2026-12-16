# -*- coding: utf-8 -*-
"""复算重训或异地产物：表格先验网络 0.67 + 图神经网络 0.33，十一套。

与复算成绩.py 的算法相同，但允许把表根/图根/池/输出显式指向新目录；
默认仍读包内冻结预测，不会改原复算脚本或它的结果文件。
期望输出：
  随机五套  逐折决定系数 0.7714、逐折平均绝对误差 23.09 度、逐折均方根误差 31.56 度
  十一套    逐折决定系数 0.7586、逐折平均绝对误差 23.88 度、逐折均方根误差 32.40 度
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
DATA = os.path.join(PKG, "data")
PRED = os.path.join(DATA, "pred")

W = 0.67                 #表格那一路的权重，在非主表 1044 条上五折学出，2026-12-14 冻结
表根 = os.path.join(PRED, "tabpfn_91_20261214")
图根 = os.path.join(PRED, "gnn91")

随机五 = ["random_s114514", "random_s2024", "random_s777", "random_s2025", "random_s2026"]
骨架三 = ["scaffold", "scaffold_s2", "scaffold_s3"]
分子式三 = ["formula", "formula_s2", "formula_s3"]

期望 = {
    "随机五套": dict(逐折R2 = 0.7714, 逐折MAE = 23.09, 逐折RMSE = 31.56),
    "骨架三套": dict(逐折R2 = 0.7235, 逐折MAE = 25.93, 逐折RMSE = 34.54),
    "分子式三套": dict(逐折R2 = 0.7508, 逐折MAE = 24.47, 逐折RMSE = 33.07),
    "十一套": dict(逐折R2 = 0.7586, 逐折MAE = 23.88, 逐折RMSE = 32.40),
}


def 期望折数(套):
    return 10 if 套 in 随机五 else 5


def 一套成绩(套):
    """把该套每一折的两路预测拼起来，图那一路取三种子平均。"""
    rows, gp, tp, folds = [], [], [], []
    文件们 = sorted(p for p in os.listdir(os.path.join(表根, 套)) if p.endswith(".npz"))
    assert len(文件们) == 期望折数(套), ("%s 折文件 %d 个，应为 %d" % (套, len(文件们), 期望折数(套)))
    for p in 文件们:
        f = int(p.split("_f")[1].split(".")[0])
        dt = np.load(os.path.join(表根, 套, p), allow_pickle = True)
        预们 = []
        for sd in (1, 2, 3):
            q = os.path.join(图根, 套, "f%d_s%d.npy" % (f, sd))
            if not os.path.exists(q):
                raise FileNotFoundError(q)
            预们.append(np.load(q))
        图 = np.mean(预们, axis = 0)
        表 = np.asarray(dt["pred"], float).reshape(-1)
        r = np.asarray(dt["row"], int)
        assert r.shape == 表.shape == 图.shape, "%s 第 %d 折形状不一致" % (套, f)
        图行 = np.load(os.path.join(图根, 套, "f%d_row.npy" % f))
        assert np.array_equal(图行, r), "%s 第 %d 折表图行号不一致" % (套, f)
        assert np.isfinite(表).all() and np.isfinite(图).all(), "%s 第 %d 折预测有非有限值" % (套, f)
        assert np.unique(r).size == r.size, "%s 第 %d 折预测行号有重复" % (套, f)
        rows.append(r)
        gp.append(图)
        tp.append(表)
        folds.append(np.full(len(r), f, int))
    assert sorted(set(np.concatenate(folds).tolist())) == list(range(期望折数(套))), \
        "%s 折号不是 0 到 %d" % (套, 期望折数(套) - 1)
    return (np.concatenate(rows), np.concatenate(gp), np.concatenate(tp), np.concatenate(folds))


def 算(套们, y, 是主):
    各套 = {}
    for 套 in 套们:
        row, g, t, fold = 一套成绩(套)
        assert len(row) == len(set(row.tolist())), "%s 预测行号有重复" % 套
        assert np.array_equal(np.sort(row), np.flatnonzero(np.isfinite(y))), \
            "%s 预测行号集合不等于池里可训练行" % 套
        选 = 是主[row] & np.isfinite(y[row])
        assert int(选.sum()) == 1424, "%s 主表打分行 %d 条，应为 1424" % (套, int(选.sum()))
        assert np.array_equal(np.sort(row[选]), np.flatnonzero(是主)), "%s 主表行号覆盖不全" % 套
        yv, p, fo = y[row][选], (W * t + (1 - W) * g)[选], fold[选]
        assert np.isfinite(yv).all() and np.isfinite(p).all()
        r2, mae, rmse = [], [], []
        for f in sorted(set(fo.tolist())):
            s = fo == f
            e = yv[s] - p[s]
            r2.append(1 - (e ** 2).sum() / ((yv[s] - yv[s].mean()) ** 2).sum())
            mae.append(np.abs(e).mean())
            rmse.append(np.sqrt((e ** 2).mean()))
        各套[套] = dict(折数 = len(r2), n = int(len(yv)),
                        逐折R2 = float(np.mean(r2)), 逐折MAE = float(np.mean(mae)),
                        逐折RMSE = float(np.mean(rmse)),
                        拼接R2 = float(1 - ((yv - p) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()),
                        拼接MAE = float(np.abs(yv - p).mean()),
                        拼接RMSE = float(np.sqrt(((yv - p) ** 2).mean())))
    return 各套


def main(argv = None):
    global 表根, 图根
    ap = argparse.ArgumentParser(description = "复算两路重训产物")
    ap.add_argument("--表根", default = 表根, help = "表格那一路产物根")
    ap.add_argument("--图根", default = 图根, help = "图那一路产物根")
    ap.add_argument("--池", default = os.path.join(DATA, "主口径池_20261130.npz"), help = "主口径池 npz")
    ap.add_argument("--出", default = os.path.join(HERE, "复算重训结果.json"), help = "输出 json")
    a = ap.parse_args(argv)
    表根, 图根 = a.表根, a.图根

    z = np.load(a.池, allow_pickle = True)
    y = np.asarray(z["y"], float)
    是主 = np.asarray(z["是主表"]).astype(bool)
    assert len(y) == 2471 and int(np.isfinite(y).sum()) == 2468 and int(是主.sum()) == 1424, \
        "主口径池条数不对"

    print("融合权重：表格 %.2f ＋ 图 %.2f（非主表 1044 条五折学出）" % (W, 1 - W))
    print()
    print("%-16s %4s %8s %8s %8s %8s %8s %8s"
          % ("套", "折数", "逐折R2", "逐折MAE", "逐折RMSE", "拼接R2", "拼接MAE", "拼接RMSE"))

    全体 = {}
    分块 = {}
    for 名, 套们 in (("随机五套", 随机五), ("骨架三套", 骨架三), ("分子式三套", 分子式三)):
        各套 = 算(套们, y, 是主)
        全体.update(各套)
        for 套, v in 各套.items():
            print("%-16s %4d %8.4f %8.2f %8.2f %8.4f %8.2f %8.2f"
                  % (套, v["折数"], v["逐折R2"], v["逐折MAE"], v["逐折RMSE"],
                     v["拼接R2"], v["拼接MAE"], v["拼接RMSE"]))
        分块[名] = {k: float(np.mean([v[k] for v in 各套.values()]))
                    for k in ("逐折R2", "逐折MAE", "逐折RMSE")}
    #十一套按折数加权：项目规矩是逐折平均，不是各套等权
    总折 = sum(v["折数"] for v in 全体.values())
    分块["十一套"] = {k: float(sum(v[k] * v["折数"] for v in 全体.values()) / 总折)
                      for k in ("逐折R2", "逐折MAE", "逐折RMSE")}

    print()
    对不上 = []
    for 名, e in 期望.items():
        got = 分块[名]
        print("%-10s 逐折：决定系数 %.4f ｜ 平均绝对误差 %.2f 度 ｜ 均方根误差 %.2f 度"
              % (名, got["逐折R2"], got["逐折MAE"], got["逐折RMSE"]))
        for k, 值 in e.items():
            if abs(got[k] - 值) > 5e-3:
                对不上.append("%s %s 期望 %.4f 实得 %.4f" % (名, k, 值, got[k]))
    print()
    if 对不上:
        print("与登记值对不上：")
        for x in 对不上:
            print("  " + x)
    else:
        print("与登记值对照：全部对上")

    with open(a.出, "w", encoding = "utf-8") as f:
        json.dump({"权重": W, "分块": 分块, "逐套": 全体, "对不上": 对不上},
                  f, ensure_ascii = False, indent = 1)
    print("明细写到 %s" % a.出)
    return 1 if 对不上 else 0


if __name__ == "__main__":
    raise SystemExit(main())
