# -*- coding: utf-8 -*-
"""复算「四个回归模型等权集成（真量子特征版）」的重训产物（随机五套、十折）。

默认读 code/server/ens4_91.py 的输出根：
  p2413/_tmp_ens4_91_20261216/runs/fill
每个 <根>/<套>/f<折>.npy 与 f<折>_row.npy 一对，按池 row 对齐。
逐折核对：行号与折表 test 有效行一致、无重复、覆盖 2,468 条可训练行、
主表 1,424 条每套每分子出现一次、预测都是有限值。
只看主表 1,424 条，逐折算决定系数、平均绝对误差、均方根误差，再十折平均、五套平均。
登记值（五套）：0.7319 / 25.2525 度 / 34.1380 度。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
DATA = PKG / "data"
默认根 = PKG / "p2413" / "_tmp_ens4_91_20261216" / "runs" / "fill"
默认出 = HERE / "复算重训集成结果.json"

随机五 = ["random_s114514", "random_s2024", "random_s777",
          "random_s2025", "random_s2026"]
期望 = {"逐折R2": 0.7319, "逐折MAE": 25.2525, "逐折RMSE": 34.1380}


def 一套成绩(根, 套, y, 是主):
    fold_files = sorted((DATA / "folds2471" / 套).glob("data_f*.csv"))
    assert len(fold_files) == 10, "%s 折表不是 10 张：%d" % (套, len(fold_files))
    rows, preds, folds = [], [], []
    for k in range(10):
        pp = Path(根) / 套 / ("f%d.npy" % k)
        rp = Path(根) / 套 / ("f%d_row.npy" % k)
        assert pp.is_file(), "缺预测文件：%s" % pp
        assert rp.is_file(), "缺行号文件：%s" % rp
        p = np.load(pp).reshape(-1)
        r = np.load(rp).astype(int).reshape(-1)
        assert len(p) == len(r), "%s 第 %d 折预测与行号长度不等" % (套, k)
        assert np.isfinite(p).all(), "%s 第 %d 折预测有非有限值" % (套, k)
        assert np.unique(r).size == r.size, "%s 第 %d 折行号有重复" % (套, k)

        df = pd.read_csv(DATA / "folds2471" / 套 / ("data_f%d.csv" % k), encoding = "utf-8-sig")
        te = df.loc[df["split"] == "test", "row"].to_numpy(int)
        te = te[np.isfinite(y[te])]
        assert np.array_equal(np.sort(r), np.sort(te)), "%s 第 %d 折预测行不等于折表 test 有效行" % (套, k)

        keep = 是主[r] & np.isfinite(y[r])
        assert int(keep.sum()) > 0
        rows.append(r[keep])
        preds.append(p[keep])
        folds.append(np.full(int(keep.sum()), k, int))

    r_all = np.concatenate(rows)
    p_all = np.concatenate(preds)
    f_all = np.concatenate(folds)
    assert r_all.size == int(是主.sum()) == 1424, "%s 主表打分条数是 %d，应为 1424" % (套, r_all.size)
    assert np.unique(r_all).size == r_all.size, "%s 主表有重复打分分子" % 套
    assert np.array_equal(np.sort(r_all), np.flatnonzero(是主)), "%s 主表覆盖不全" % 套
    assert sorted(set(f_all.tolist())) == list(range(10)), "%s 主表没有覆盖所有 10 折" % 套

    yy = y[r_all]
    r2, mae, rmse = [], [], []
    for k in range(10):
        s = f_all == k
        e = yy[s] - p_all[s]
        r2.append(1 - (e ** 2).sum() / ((yy[s] - yy[s].mean()) ** 2).sum())
        mae.append(np.abs(e).mean())
        rmse.append(np.sqrt((e ** 2).mean()))
    return dict(折数 = 10, n = int(r_all.size),
                逐折R2 = float(np.mean(r2)), 逐折MAE = float(np.mean(mae)),
                逐折RMSE = float(np.mean(rmse)),
                逐折 = {"R2": [float(x) for x in r2],
                      "MAE": [float(x) for x in mae],
                      "RMSE": [float(x) for x in rmse]})


def main(argv = None):
    ap = argparse.ArgumentParser(description = "复算四个回归模型等权集成的重训产物")
    ap.add_argument("--根", default = str(默认根), help = "重训产物根（下面直接是各套目录）")
    ap.add_argument("--套", default = ",".join(随机五), help = "逗号分隔的套名")
    ap.add_argument("--池", default = str(DATA / "主口径池_20261130.npz"))
    ap.add_argument("--出", default = str(默认出), help = "输出 json")
    a = ap.parse_args(argv)

    z = np.load(a.池, allow_pickle = True)
    y = np.asarray(z["y"], float)
    是主 = np.asarray(z["是主表"]).astype(bool)
    assert len(y) == 2471 and int(np.isfinite(y).sum()) == 2468 and int(是主.sum()) == 1424, \
        "主口径池条数不对"

    套们 = [x.strip() for x in a.套.split(",") if x.strip()]
    assert 套们, "至少要给一套"
    print("重训产物根：%s" % a.根)
    print("%-16s %8s %10s %10s" % ("套", "逐折R2", "逐折MAE", "逐折RMSE"))
    各套 = {}
    for 套 in 套们:
        各套[套] = 一套成绩(a.根, 套, y, 是主)
        v = 各套[套]
        print("%-16s %8.4f %10.4f %10.4f" % (套, v["逐折R2"], v["逐折MAE"], v["逐折RMSE"]))

    汇总 = None
    对不上 = []
    if set(套们) == set(随机五):
        汇总 = {k: float(np.mean([各套[s][k] for s in 随机五])) for k in ("逐折R2", "逐折MAE", "逐折RMSE")}
        print()
        print("随机五套均值：决定系数 %.6f ｜ 平均绝对误差 %.4f 度 ｜ 均方根误差 %.4f 度"
              % (汇总["逐折R2"], 汇总["逐折MAE"], 汇总["逐折RMSE"]))
        for k, 值 in 期望.items():
            if abs(汇总[k] - 值) > 5e-3:
                对不上.append("%s 期望 %.4f 实得 %.4f" % (k, 值, 汇总[k]))
        print("与登记值对照：" + ("全部对上" if not 对不上 else "对不上 " + "；".join(对不上)))
    else:
        print("只复算了部分套，未做五套总均值对照。")

    出 = Path(a.出)
    出.parent.mkdir(parents = True, exist_ok = True)
    出.write_text(json.dumps({"根": str(a.根), "套": 套们, "逐套": 各套,
                               "汇总": 汇总, "期望": 期望, "对不上": 对不上},
                              ensure_ascii = False, indent = 1), encoding = "utf-8")
    print("明细写到 %s" % 出)
    return 1 if 对不上 else 0


if __name__ == "__main__":
    raise SystemExit(main())
