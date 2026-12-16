# -*- coding: utf-8 -*-
"""表格先验网络（CPU）。十一套 80 折，逐折选列、逐折预测。

口径
----
池：data/主口径池_20261130.npz。A 是特征矩阵（1,522 列）、y 是温度、
    是主表是打分掩码、用于训练是可训练掩码。
划分：data/folds2471/<折种子>/data_f<折号>.csv。每折 2,468 行，切
    train / val / valid / test 四类。训练侧使用除 test 外的全部行。
    随机十折的单折测试侧有 235 到 262 条，训练侧有 2,206 到 2,233 条。
特征：只用池里的 A，不加立体特征、不加量子特征。
选列：每折只在训练侧拟合。零方差剔除 → Spearman 绝对秩相关取秩 +
    梯度提升树 gain 重要性取秩 → 两秩平均 → 前 500 列。
    测试侧既不参与选列，也不参与中位数。
缺失值：训练侧中位数，测试侧沿用同一组中位数与同一批列。
模型：TabPFNRegressor(model_path = 本地 v3.5 权重, device = cpu,
    ignore_pretraining_limits = True, random_state = 0)。
评估：主表 1,424 条折外预测，逐折算指标再平均（汇总在评分脚本）。

关于选列算法
-----------
双重 argsort 产生顺序秩；标准 Spearman 对并列数据取平均秩。
训练侧由 split != "test" 选出。

用法
  python tabpfn_91.py --seed random_s114514 --folds 0   # 冒烟一折
  python tabpfn_91.py --seed random_s114514             # 随机十折套整套（--folds 默认就是 0 到 9）
  python tabpfn_91.py --seed scaffold --folds 0,1,2,3,4 # 骨架／分子式五折套：折号必须显式给，否则停在缺折表断言
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# 默认在仓库的 weights/ 中查找权重，也可用 TAB_WEIGHTS 指定。
根 = Path(os.environ.get("TAB_BASE", str(Path(__file__).resolve().parents[2])))
池文件 = 根 / "data" / "主口径池_20261130.npz"
折表根 = 根 / "data" / "folds2471"
权重 = os.environ.get("TAB_WEIGHTS", str(根 / "weights" / "tabpfn-v3.5.safetensors"))
出根 = 根 / "p2413" / "cells" / "pred" / "tabpfn_91_20261214"

折总行 = 2468
选列上限 = 500
#训练侧与测试侧的合理区间：按折表实际值挡明显错的情况，不写死具体数。
#随机十折训练侧约 2,220、测试约 248；骨架与分子式五折训练侧约 1,970、测试约 495
训练区间 = (1500, 2400)
测试区间 = (200, 700)
主表条数 = 1424


def 指标(真值, 预测):
    assert 真值.ndim == 1 and 预测.ndim == 1, (真值.shape, 预测.shape)
    assert 真值.shape == 预测.shape, (真值.shape, 预测.shape)
    assert 真值.size >= 2
    assert np.isfinite(真值).all() and np.isfinite(预测).all()
    e = 预测 - 真值
    ss = ((真值 - 真值.mean()) ** 2).sum()
    return dict(
        n = int(len(真值)),
        R2 = float(1 - (e ** 2).sum() / ss) if ss > 0 else float("nan"),
        MAE = float(np.abs(e).mean()),
        RMSE = float(np.sqrt((e ** 2).mean())),
    )


def 秩(阵):
    #双重 argsort 的顺序秩，与现行选列实现一致（不是平均秩）
    return np.argsort(np.argsort(阵, axis = 0), axis = 0).astype(float)


def 绝对秩相关(阵, 目标):
    xr = 秩(阵)
    yr = 秩(目标.reshape(-1, 1)).ravel()
    xr = xr - xr.mean(axis = 0)
    yr = yr - yr.mean()
    a = (xr * yr[:, None]).sum(axis = 0)
    b = np.sqrt((xr ** 2).sum(axis = 0) * (yr ** 2).sum())
    return np.abs(a / np.maximum(b, 1e-12))


def 选列(特征, 目标, 个数, 线程):
    """只在训练侧拟合。返回（中位数, 选中的列号）。"""
    import xgboost as xgb

    #正负无穷先当缺失，再按训练侧中位数填补
    特征 = np.where(np.isfinite(特征), 特征, np.nan)
    中位 = np.nanmedian(特征, axis = 0)
    中位 = np.where(np.isfinite(中位), 中位, 0.0)
    填 = np.clip(np.where(np.isfinite(特征), 特征, 中位), -1e8, 1e8)
    可用 = 填.std(axis = 0) > 1e-9
    assert 可用.sum() >= 个数, ("零方差剔除后只剩 %d 列，不够选 %d 列" % (可用.sum(), 个数))

    相关 = np.zeros(特征.shape[1])
    相关[可用] = 绝对秩相关(填[:, 可用], 目标)
    相关 = np.nan_to_num(相关, nan = 0.0)
    秩1 = np.argsort(np.argsort(-相关))

    m = xgb.XGBRegressor(
        n_estimators = 300, learning_rate = 0.06, max_depth = 6,
        subsample = 0.8, colsample_bytree = 0.5, reg_lambda = 2.0,
        random_state = 42, n_jobs = 线程, importance_type = "gain",
    )
    m.fit(填, 目标, verbose = False)
    秩2 = np.argsort(np.argsort(-m.feature_importances_))

    综合 = (秩1 + 秩2) / 2.0
    综合[~可用] = 1e9
    列 = np.argsort(综合, kind = "stable")[:个数]
    assert len(列) == 个数 and 可用[列].all()
    return 中位, 列


def 变换(特征, 中位, 列):
    特征 = np.where(np.isfinite(特征), 特征, np.nan)
    return np.clip(np.where(np.isfinite(特征), 特征, 中位), -1e8, 1e8)[:, 列]


def 读池():
    z = np.load(池文件, allow_pickle = True)
    A = np.asarray(z["A"], float)
    y = np.asarray(z["y"], float)
    是主 = np.asarray(z["是主表"], bool)
    用于训练 = np.asarray(z["用于训练"], bool)
    assert A.shape == (2471, 1522), A.shape
    assert y.shape == (2471,) and 是主.shape == (2471,) and 用于训练.shape == (2471,)
    assert int(是主.sum()) == 主表条数, int(是主.sum())
    assert int(np.isfinite(y).sum()) == 2468, int(np.isfinite(y).sum())
    assert np.isfinite(y[是主]).all(), "主表里有缺温度的行"
    assert np.array_equal(用于训练, np.isfinite(y)), "用于训练掩码与有温度的行不一致"
    return A, y, 是主


def 核折表(表, y, 是主):
    """每折开工前统一核身份：行号、行集合、标签、主表掩码。"""
    assert len(表) == 折总行, ("折表 %d 行，应该是 %d" % (len(表), 折总行))
    row = 表["row"].to_numpy(int)
    split = 表["split"].astype(str).to_numpy()
    assert np.unique(row).size == 折总行, "折表行号有重复"
    assert row.min() >= 0 and row.max() < 2471, "折表行号越界"
    assert set(split) <= {"train", "val", "valid", "test"}, ("出现未知 split：%s"
                                                             % sorted(set(split)))
    assert "train" in set(split) and "test" in set(split), "缺 train 或 test"
    assert np.array_equal(np.sort(row), np.flatnonzero(np.isfinite(y))), (
        "折表行集合不等于池里可训练的行")
    差 = np.abs(表["td"].to_numpy(float) - y[row])
    assert 差.max() <= 1e-8, ("折表标签与池不一致：%d 行，最大差 %.6f"
                              % (int((差 > 1e-8).sum()), float(差.max())))
    assert np.array_equal(表["is_main"].to_numpy(int), 是主[row].astype(int)), (
        "折表主表掩码与池不一致")
    return row, split


def 检查选列(A, y, 折种子, 折号, 线程):
    """仅使用 train 行重算选列，与采用同一训练侧的历史产物逐列比对。"""
    旧目录 = Path(__file__).resolve().parents[2] / "data" / "pred" / "tabpfn_pool_v318_20261207" / 折种子
    旧 = 旧目录 / ("%s_f%d.npz" % (折种子, 折号))
    if not 旧.exists():
        候选 = sorted(旧目录.glob("%s_f*.npz" % 折种子)) if 旧目录.exists() else []
        assert 候选, "旧产物一个都没有，无法比对：%s" % 旧目录
        旧 = 候选[0]
        print("指定折没有旧产物，改用 %s 比对" % 旧.name, flush = True)
    折号 = int(旧.stem.rsplit("_f", 1)[1])

    表 = pd.read_csv(折表根 / 折种子 / ("data_f%d.csv" % 折号), encoding = "utf-8-sig")
    row = 表["row"].to_numpy(int)
    split = 表["split"].astype(str).to_numpy()
    训 = row[split == "train"]
    中位, 列 = 选列(A[训], y[训], 选列上限, 线程)

    z = np.load(旧, allow_pickle = True)
    旧列 = np.asarray(z["选中列"], int)
    旧训 = int(z["训练行数"])
    print("比对对象 %s ｜ 训练行数 本次 %d ｜ 旧 %d" % (旧.name, len(训), 旧训), flush = True)
    assert len(训) == 旧训, "训练行数对不上，先别跑"
    assert np.array_equal(列, 旧列), (
        "选中列不一致：本次 %d 个、旧 %d 个，前十个本次 %s、旧 %s"
        % (len(列), len(旧列), 列[:10].tolist(), 旧列[:10].tolist()))
    print("选中列与旧产物完全一致（%d 列），选列实现没问题" % len(列), flush = True)


def 跑一折(A, y, 是主, 折种子, 折号, 线程, 列数):
    表 = pd.read_csv(折表根 / 折种子 / ("data_f%d.csv" % 折号), encoding = "utf-8-sig")
    row, split = 核折表(表, y, 是主)
    训 = row[split != "test"]
    测 = row[split == "test"]
    assert 训练区间[0] <= len(训) <= 训练区间[1], ("训练侧 %d 条，超出合理区间" % len(训))
    assert 测试区间[0] <= len(测) <= 测试区间[1], ("测试 %d 条，超出合理区间" % len(测))

    存 = 出根 / 折种子 / ("%s_f%d.npz" % (折种子, 折号))
    if 存.exists():
        #断点续跑也要核内容，不能只看文件在不在
        旧 = np.load(存, allow_pickle = True)
        assert np.array_equal(np.asarray(旧["row"], int), 测), (
            "%s f%d 已有产物的行号与本次折表不符，不能跳过" % (折种子, 折号))
        assert int(旧["训练行数"]) == len(训), (
            "%s f%d 已有产物的训练行数 %d 与本次 %d 不符"
            % (折种子, 折号, int(旧["训练行数"]), len(训)))
        assert len(np.asarray(旧["选中列"])) == 列数, "%s f%d 选列数不符" % (折种子, 折号)
        print("  [%s] 折%d 已有且核对通过，跳过" % (折种子, 折号), flush = True)
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from tabpfn import TabPFNRegressor

    起 = time.time()
    中位, 列 = 选列(A[训], y[训], 列数, 线程)
    训阵 = 变换(A[训], 中位, 列)
    测阵 = 变换(A[测], 中位, 列)
    模型 = TabPFNRegressor(model_path = 权重, device = "cpu",
                           ignore_pretraining_limits = True, random_state = 0)
    模型.fit(训阵, y[训])
    预测 = np.asarray(模型.predict(测阵), float).reshape(-1)
    assert 预测.shape == (len(测),), ("预测形状 %s，应该是 (%d,)"
                                      % (预测.shape, len(测)))
    assert np.isfinite(预测).all(), "预测里有非有限值"

    主测 = 是主[测]
    成绩 = 指标(y[测][主测], 预测[主测])
    存.parent.mkdir(parents = True, exist_ok = True)
    np.savez_compressed(
        存, row = 测, pred = 预测, 选中列 = np.asarray(列, int),
        训练行数 = np.int32(len(训)), 测试行数 = np.int32(len(测)),
        折种子 = 折种子, 折号 = np.int32(折号),
        R2主表 = np.float64(成绩["R2"]), MAE主表 = np.float64(成绩["MAE"]),
        RMSE主表 = np.float64(成绩["RMSE"]), n主表 = np.int32(成绩["n"]),
        用时秒 = np.float64(time.time() - 起),
    )
    print("  [%s] 折%d 训练 %d ｜ 选列 %d ｜ 测试 %d（主表 %d）R2 %.4f MAE %.2f ｜ %.1f 秒"
          % (折种子, 折号, len(训), len(列), len(测), 成绩["n"], 成绩["R2"],
             成绩["MAE"], time.time() - 起), flush = True)


def 核整套覆盖(折种子, 是主):
    出目录 = 出根 / 折种子
    全 = [np.asarray(np.load(p, allow_pickle = True)["row"], int)
          for p in sorted(出目录.glob("*.npz"))]
    assert 全, "没有产物"
    并 = np.concatenate(全)
    次 = np.bincount(并, minlength = 2471)
    assert int((次[是主] == 1).sum()) == 主表条数, (
        "%s 主表覆盖不全：%d / %d" % (折种子, int((次[是主] == 1).sum()), 主表条数))
    assert int(((次 != 0) & (次 != 1)).sum()) == 0, "%s 有重复预测的行" % 折种子
    return int(并.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default = "random_s114514", help = "折种子目录名")
    ap.add_argument("--folds", default = "0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--threads", type = int, default = 10, help = "单折线程数")
    ap.add_argument("--cols", type = int, default = 选列上限)
    ap.add_argument("--check-cols", action = "store_true", help = "历史选列回归检查，需要另行提供历史预测文件")
    a = ap.parse_args()

    #线程数必须在读池、起 numpy、起 torch 之前定死，否则它们各自按满核开池子，
    #6 个进程会把 32 核压成几十倍超载
    for 变量 in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[变量] = str(a.threads)
    import torch
    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass          #已经被别的代码设过就跳过，不影响

    折们 = [int(x) for x in a.folds.split(",") if x != ""]
    assert len(set(折们)) == len(折们), "折号有重复"
    assert (折表根 / a.seed).is_dir(), "折表目录不存在：%s" % (折表根 / a.seed)
    for f in 折们:
        assert (折表根 / a.seed / ("data_f%d.csv" % f)).exists(), ("缺折表 %s f%d"
                                                                  % (a.seed, f))
    assert Path(权重).exists(), "模型权重不存在：%s" % 权重

    A, y, 是主 = 读池()
    print("池 A %s ｜ 主表 %d ｜ 有效温度 %d" % (A.shape, int(是主.sum()),
                                               int(np.isfinite(y).sum())), flush = True)

    if a.check_cols:
        检查选列(A, y, a.seed, 折们[0], a.threads)
        return

    for f in 折们:
        跑一折(A, y, 是主, a.seed, f, a.threads, a.cols)

    if 折们 == list(range(10)):
        总 = 核整套覆盖(a.seed, 是主)
        print("%s 十折覆盖核对通过：%d 条测试预测，主表 1,424 各一次" % (a.seed, 总),
              flush = True)


if __name__ == "__main__":
    main()
