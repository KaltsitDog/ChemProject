# -*- coding: utf-8 -*-
"""重训「四个回归模型等权集成（真量子特征版）」。

输入（默认全部在包内）
----------------------
池      data/主口径池_20261130.npz
折表    data/folds2471/<套>/data_f<折号>.csv
量子列  data/q4_2471.csv：按池行号 0..2470 排的 max_wbo / C-NO2_BDE /
        N-NO2_BDE / O-NO2_BDE 四列。它们是原项目算好的真值；本脚本
        不做任何量化计算。
算法
----
1. 每折只用训练侧：Mordred 后 1334 列做方差>0、相关>0.9 去重，
   再用 XGBoost 重要度取前 120 列。
2. 120 列加 4 列量子值 = 124 列。
3. 四个回归模型等权：XGBoost 800 棵、ExtraTrees 500 棵、
   HistGradientBoosting 500 轮、MLP(64, 32)。
4. 模型种子 114514 / 2024 / 777 各训一遍，预测取平均。
5. 输出按池 row 对齐；每个 test 分子恰好出现一次。

输出（默认）
------------
p2413/_tmp_ens4_91_20261216/runs/fill/<套>/f<折>.npy 与 f<折>_row.npy
包内冻结的现行预测在 data/pred/ens4_91/，此脚本不会改写它们。
重训后用 verify/复算重训集成.py 覆盖全部五套 50 折复算。

用法
----
单折冒烟：
  python code/server/ens4_91.py --sets random_s114514 --folds 0 --workers 1 --threads 8
随机五套 50 折：
  python code/server/ens4_91.py --workers 4 --threads 8
"""
import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")

包根 = Path(__file__).resolve().parents[2]
根 = Path(os.environ.get("ENS4_BASE", str(包根)))
折表根 = 根 / "data" / "folds2471"
池文件 = 根 / "data" / "主口径池_20261130.npz"
默认q4 = 根 / "data" / "q4_2471.csv"
默认出根 = 根 / "p2413" / "_tmp_ens4_91_20261216" / "runs"

随机五套 = ["random_s114514", "random_s2024", "random_s777",
            "random_s2025", "random_s2026"]
模型种子 = [114514, 2024, 777]
量子列 = ["max_wbo", "C-NO2_BDE", "N-NO2_BDE", "O-NO2_BDE"]


def 读池(池路径):
    z = np.load(池路径, allow_pickle = True)
    A = np.asarray(z["A"], dtype = np.float64)
    y = np.asarray(z["y"], dtype = np.float64)
    assert A.shape[0] == 2471, A.shape
    assert y.shape == (2471,), y.shape
    assert 188 <= A.shape[1], A.shape
    # 池 npz 的 A 前 188 列是 RDKit 描述符，后 1334 列是 Mordred
    return A[:, 188:], y


def 读量子列(csv路径):
    """读 2471 行的 4 列量子真值，顺序按池行号 0..2470。"""
    d = pd.read_csv(csv路径, encoding = "utf-8-sig")
    assert len(d) == 2471, len(d)
    assert d["行号"].is_unique and d["行号"].min() == 0 and d["行号"].max() == 2470
    assert list(np.sort(d["行号"].to_numpy())) == list(range(2471))
    d = d.sort_values("行号")
    Q = d[量子列].apply(pd.to_numeric, errors = "coerce").to_numpy(np.float64)
    assert Q.shape == (2471, 4), Q.shape
    return Q


def 筛特征(M, y):
    """四模型集成的特征筛选：方差>0 → 相关>0.9 去重 → XGB 重要度前 120。只许传训练折。"""
    import xgboost as xgb
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        keep = np.flatnonzero(np.nanvar(M, axis = 0) > 0)
    a = M[:, keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corr = pd.DataFrame(a).corr().abs().to_numpy()
    corr = np.nan_to_num(corr, nan = 0.0)
    drop = set()
    for j in range(len(keep)):
        if j in drop:
            continue
        drop.update(i for i in range(j) if corr[i, j] > 0.9)
    keep = np.array([k for j, k in enumerate(keep) if j not in drop])
    rk = xgb.XGBRegressor(n_estimators = 100, learning_rate = .05, max_depth = 6, reg_lambda = 1,
                          random_state = 114514, n_jobs = 8).fit(M[:, keep], y)
    return keep[np.argsort(-rk.feature_importances_, kind = "stable")[:120]]


def 训预测树(a, b, ytr, seed):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    p1 = XGBRegressor(n_estimators = 800, learning_rate = .05, max_depth = 6, reg_lambda = 3,
                      min_child_weight = 1, subsample = .7, colsample_bytree = .6,
                      random_state = seed, n_jobs = 8).fit(a, ytr).predict(b)
    p2 = ExtraTreesRegressor(n_estimators = 500, random_state = seed, n_jobs = 8).fit(a, ytr).predict(b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(a, axis = 0)
    med = np.where(np.isfinite(med), med, 0)
    aa = np.where(np.isfinite(a), a, med)
    bb = np.where(np.isfinite(b), b, med)
    p3 = HistGradientBoostingRegressor(max_iter = 500, learning_rate = .05, max_leaf_nodes = 31,
                                       l2_regularization = 1, random_state = seed).fit(aa, ytr).predict(bb)
    net = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes = (64, 32), max_iter = 3000,
                                                       alpha = 1e-3, early_stopping = False,
                                                       random_state = seed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        p4 = net.fit(aa, ytr).predict(bb)
    out = np.mean([p1, p2, p3, p4], axis = 0)
    assert np.isfinite(out).all()
    return out


def 折号们(套, 要哪些 = None):
    """清单套的折号；不写就用该套全部折表。"""
    文件们 = sorted((折表根 / 套).glob("data_f*.csv"))
    assert 文件们, "折表目录不存在或为空：%s" % (折表根 / 套)
    号们 = sorted(int(p.stem.split("_f")[-1]) for p in 文件们)
    assert 号们 == list(range(len(号们))), ("%s 折号不是 0..N-1：%s" % (套, 号们))
    if not 要哪些:
        return 号们
    出 = []
    for x in 要哪些.split(","):
        k = int(x)
        assert 0 <= k < len(号们), "折号 %d 超出 %s 的范围" % (k, 套)
        出.append(k)
    return sorted(set(出))


def 一折(任务):
    (套, k, 线程, 臂, q4路径, 出根, 池路径, 折路径, 已存在就覆盖) = 任务
    出目录 = Path(出根) / 臂 / 套
    出预测 = 出目录 / ("f%d.npy" % k)
    出行号 = 出目录 / ("f%d_row.npy" % k)
    if 出预测.exists() and 出行号.exists() and not 已存在就覆盖:
        return k, -1.0, True
    出目录.mkdir(parents = True, exist_ok = True)
    os.environ["OMP_NUM_THREADS"] = str(线程)
    os.environ["MKL_NUM_THREADS"] = str(线程)
    os.environ["OPENBLAS_NUM_THREADS"] = str(线程)

    M, y = 读池(池路径)
    if q4路径 == "none":
        Q = np.full((2471, 4), np.nan)
    else:
        Q = 读量子列(q4路径)
    df = pd.read_csv(Path(折路径) / ("data_f%d.csv" % k), encoding = "utf-8-sig")
    tr = df.loc[df["split"] != "test", "row"].to_numpy(int)
    te = df.loc[df["split"] == "test", "row"].to_numpy(int)
    tr = tr[np.isfinite(y[tr])]
    te = te[np.isfinite(y[te])]
    assert len(set(tr) & set(te)) == 0
    assert len(tr) + len(te) == int(np.isfinite(y).sum()) == 2468

    t0 = time.time()
    cols = 筛特征(M[tr], y[tr])
    assert len(cols) == 120, len(cols)
    A = np.column_stack([M[tr][:, cols], Q[tr]])
    B = np.column_stack([M[te][:, cols], Q[te]])
    assert A.shape[1] == B.shape[1] == 124, (A.shape, B.shape)
    ps = [训预测树(A, B, y[tr], s) for s in 模型种子]
    p = np.mean(ps, axis = 0)
    assert np.isfinite(p).all()
    np.save(出预测, p)
    np.save(出行号, te)
    return k, time.time() - t0, False


def main(argv = None):
    ap = argparse.ArgumentParser(description = "重训四个回归模型等权集成（真量子特征版）")
    ap.add_argument("--sets", default = ",".join(随机五套),
                    help = "逗号分隔的折表套名；默认现行随机五套")
    ap.add_argument("--folds", default = "",
                    help = "逗号分隔的折号；留空 = 每套全部折")
    ap.add_argument("--workers", type = int, default = 4, help = "同时跑的折数")
    ap.add_argument("--threads", type = int, default = 8, help = "每折内部 BLAS/OMP 线程数")
    ap.add_argument("--out", default = str(默认出根), help = "重训输出根目录")
    ap.add_argument("--q4", default = str(默认q4),
                    help = "四列量子特征 CSV；none 表示全 NaN 对照")
    ap.add_argument("--arm", default = "fill", help = "输出根下的子目录名")
    ap.add_argument("--force", action = "store_true", help = "已有折也覆盖重写")
    a = ap.parse_args(argv)

    assert a.workers >= 1 and a.threads >= 1
    sets = [x.strip() for x in a.sets.split(",") if x.strip()]
    assert sets, "至少要给一套"
    q4路径 = a.q4
    if q4路径 != "none":
        q4路径 = str(Path(q4路径).resolve())
        assert Path(q4路径).is_file(), "量子特征文件不存在：%s" % q4路径
    出根 = Path(a.out).resolve()
    出根.mkdir(parents = True, exist_ok = True)
    log路径 = 出根 / "ens4_91.log"

    def log(msg):
        line = "[%s] %s" % (time.strftime("%m-%d %H:%M:%S"), msg)
        print(line, flush = True)
        with open(log路径, "a", encoding = "utf-8") as f:
            f.write(line + "\n")

    tasks = []
    for 套 in sets:
        fs = 折号们(套, a.folds)
        for k in fs:
            tasks.append((套, k, a.threads, a.arm, q4路径, str(出根), str(池文件),
                          str(折表根 / 套), bool(a.force)))
    assert tasks, "没有可跑的折"
    log("四个回归模型等权集成：%d 折，并发 %d × %d 线程，q4=%s，输出=%s"
        % (len(tasks), a.workers, a.threads, q4路径, 出根))
    t0 = time.time()
    失败 = []
    with ProcessPoolExecutor(max_workers = a.workers) as ex:
        futs = {ex.submit(一折, t): t for t in tasks}
        for fu in as_completed(futs):
            t = futs[fu]
            try:
                k, sec, skipped = fu.result()
                if skipped:
                    log("  %s fold %d 已有输出，跳过" % (t[0], k))
                else:
                    log("  %s fold %d 完成 %.1f 分，累计 %.1f 分"
                        % (t[0], k, sec / 60, (time.time() - t0) / 60))
            except Exception as e:
                失败.append((t[0], t[1], repr(e)))
                log("  失败 %s fold %d：%r" % (t[0], t[1], e))
    log("结束：%d 折，失败 %d 折，总用时 %.1f 分" % (len(tasks), len(失败), (time.time() - t0) / 60))
    if 失败:
        for x in 失败:
            print("  失败", x)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
