# -*- coding: utf-8 -*-
"""图神经网络：固定 8 轮训练，十一套 80 折，每折三个种子平均。

口径
----
数据：data/folds2471/<折种子>/data_f<折号>.csv。每折 2,468 行，切成
    train / val / valid / test 四类。训练侧使用除 test 外的全部行。
    随机十折的单折测试侧有 235 到 262 条，训练侧有 2,206 到 2,233 条。
    训练侧全部标成 train；val 另复制一份作占位（见下）；test 照原样。
预训练：默认在 weights/ 中查找 pool_pe2_8852_model_0_best.pt。
训练：chemprop 2.2.1，8 轮、patience 也取 8（在 8 轮内攒不满，等于不早停）、
    batch 64、隐藏层 300 × 2、dropout 0.1、指标 r2、每折三个 pytorch 种子。
预测：取 model_0/checkpoints/last.ckpt（第 8 轮那份），不取 best.pt。
评估：主表 1,424 条折外预测；三种子先逐样本平均，再逐折算指标（汇总在评分脚本）。

为什么挂一份验证集副本
--------------------
chemprop 训练流程无条件构造验证集，一份都没有会崩在 parsing.py 的 make_dataset。
将折表中的 val 行并入训练侧，并保留一份副本供 Chemprop 构造验证集。
这份副本不参与早停（patience 已取成总轮数），也不参与选模型（预测取 last.ckpt）。

关于数据里的 test 行
------------------
data.csv 里仍保留 test 行（带真值），chemprop 会在训练结束后对它做一次内部评估。
那份成绩只进日志，不作任何正式结果，也不参与梯度、早停或选模型。
正式成绩一律由本脚本在外部用池里的标签算。

用法
  python gnn_91.py --seed random_s114514 --folds 0     # 冒烟一折
  python gnn_91.py --seed random_s114514               # 该套整套：--folds 留空＝按实际折表数全跑（十折套 10 折、五折套 5 折）
  python gnn_91.py --seeds random_s114514,scaffold     # 多套一起：各自按自己的折数跑，不用写折号
  python gnn_91.py --seed scaffold --folds 0,1,2,3,4   # 只想跑其中几折时才显式给 --folds
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# 默认在仓库的 weights/ 中查找权重，也可用 GNN_PRETRAIN 指定。
根 = Path(os.environ.get("GNN_BASE", str(Path(__file__).resolve().parents[2])))
池文件 = 根 / "data" / "主口径池_20261130.npz"
折表根 = 根 / "data" / "folds2471"
预训练 = os.environ.get("GNN_PRETRAIN", str(根 / "weights" / "pool_pe2_8852_model_0_best.pt"))
chemprop = os.environ.get("GNN_CHEMPROP") or shutil.which("chemprop") or "chemprop"
work根 = 根 / "p2413" / "_tmp_91_20261214" / "work"
出根 = 根 / "p2413" / "_tmp_91_20261214" / "runs" / "gnn91"

折总行 = 2468
轮数 = 8
种子们 = [1, 2, 3]
# 每个 Chemprop 进程的线程数。
每进程线程 = 4
#训练侧的合理区间：随机十折约 2,220，骨架与分子式五折约 1,970；只挡明显错的情况，不写死具体数
训练区间 = (1500, 2400)
测试区间 = (200, 700)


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


def 读池():
    z = np.load(池文件, allow_pickle = True)
    A = np.asarray(z["A"], float)
    y = np.asarray(z["y"], float)
    是主 = np.asarray(z["是主表"], bool)
    用于训练 = np.asarray(z["用于训练"], bool)
    assert A.shape == (2471, 1522), A.shape
    assert y.shape == (2471,) and 是主.shape == (2471,) and 用于训练.shape == (2471,)
    assert int(是主.sum()) == 1424, int(是主.sum())
    assert int(np.isfinite(y).sum()) == 2468, int(np.isfinite(y).sum())
    assert np.isfinite(y[是主]).all(), "主表里有缺温度的行"
    assert np.array_equal(用于训练, np.isfinite(y)), "用于训练掩码与有温度的行不一致"
    return y, 是主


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
    td = 表["td"].to_numpy(float)
    差 = np.abs(td - y[row])
    assert 差.max() <= 1e-8, ("折表标签与池不一致：%d 行，最大差 %.6f"
                              % (int((差 > 1e-8).sum()), float(差.max())))
    assert np.array_equal(表["is_main"].to_numpy(int), 是主[row].astype(int)), (
        "折表主表掩码与池不一致")
    return row, split


def 备数据(表, row, split):
    训 = split != "test"
    测 = split == "test"
    assert int(训.sum()) + int(测.sum()) == 折总行
    assert 训练区间[0] <= int(训.sum()) <= 训练区间[1], ("训练侧 %d 条，超出合理区间"
                                                        % int(训.sum()))
    assert 测试区间[0] <= int(测.sum()) <= 测试区间[1], ("测试 %d 条，超出合理区间"
                                                        % int(测.sum()))

    训练 = 表.loc[训, ["smiles", "td"]].copy()
    训练["split"] = "train"
    测试 = 表.loc[测, ["smiles", "td"]].copy()
    测试["split"] = "test"
    #验证集占位：复制折表原本那批 val，只为让 chemprop 的流程不崩
    占位 = 表.loc[表["split"] == "val", ["smiles", "td"]].copy()
    占位["split"] = "val"

    数据 = pd.concat([训练, 占位, 测试], ignore_index = True)
    return 数据, 测试, int(训.sum()), int(占位.shape[0]), int(测.sum())


def 抓停因(文本):
    for 行 in 文本.splitlines():
        if "Trainer.fit` stopped" in 行 or "Trainer.fit stopped" in 行:
            #Lightning 写的是 `max_epochs=8` reached，数字后面带反引号，先去掉再比
            return 行.strip().replace("`", "")
    return None


def 跑一个种子(表, row, split, 折种子, 折号, 种子):
    目录 = work根 / ("%s_f%d_s%d_%s" % (折种子, 折号, 种子, uuid.uuid4().hex[:8]))
    目录.mkdir(parents = True, exist_ok = False)
    数据, 测试, 训数, 占位数, 测数 = 备数据(表, row, split)
    数据.to_csv(目录 / "data.csv", index = False, encoding = "utf-8-sig")
    测试[["smiles"]].to_csv(目录 / "test.csv", index = False, encoding = "utf-8-sig")

    命令 = [
        chemprop, "train",
        "--data-path", str(目录 / "data.csv"),
        "--task-type", "regression",
        "--splits-column", "split",
        "--target-columns", "td",
        "--smiles-columns", "smiles",
        "--from-foundation", 预训练,
        "--epochs", str(轮数),
        "--patience", str(轮数),
        "--batch-size", "64",
        "--num-workers", "0",
        "--metrics", "r2",
        "--pytorch-seed", str(种子),
        "--output-dir", str(目录),
        "--ffn-hidden-dim", "300",
        "--ffn-num-layers", "2",
        "--dropout", "0.1",
    ]
    # 为每个训练进程设置线程上限。
    环境 = os.environ.copy()
    环境["OMP_NUM_THREADS"] = str(每进程线程)
    环境["MKL_NUM_THREADS"] = str(每进程线程)
    环境["OPENBLAS_NUM_THREADS"] = str(每进程线程)
    环境["NUMEXPR_NUM_THREADS"] = str(每进程线程)

    起 = time.time()
    结果 = subprocess.run(命令, capture_output = True, text = True, errors = "replace", env = 环境)
    用时 = time.time() - 起
    文本 = (结果.stdout or "") + "\n" + (结果.stderr or "")
    (目录 / "train.log").write_text(文本, encoding = "utf-8")
    if 结果.returncode != 0:
        raise RuntimeError("chemprop train 返回 %d，日志 %s，末尾：%s"
                           % (结果.returncode, 目录 / "train.log", 文本[-600:]))

    停因 = 抓停因(文本)
    assert 停因 is not None and ("max_epochs=%d reached" % 轮数) in 停因, (
        "没有跑满 %d 轮：%s" % (轮数, 停因))
    尺寸 = re.search(r"split_0 sizes: \[(\d+), (\d+), (\d+)\]", 文本)
    assert 尺寸 is not None, "日志里没有 split 尺寸"
    报尺寸 = tuple(int(x) for x in 尺寸.groups())
    assert 报尺寸 == (训数, 占位数, 测数), (
        "chemprop 报的 split 尺寸 %s 与脚本算的 (%d, %d, %d) 不符"
        % (报尺寸, 训数, 占位数, 测数))

    权重 = 目录 / "model_0" / "checkpoints" / "last.ckpt"
    assert 权重.exists(), "没有 last.ckpt：%s" % 权重

    板 = 目录 / "pred.csv"
    if 板.exists():
        板.unlink()          #绝不复用上一次的预测文件
    预测结果 = subprocess.run([
        chemprop, "predict",
        "--test-path", str(目录 / "test.csv"),
        "--model-paths", str(权重),
        "--smiles-columns", "smiles",
        "--preds-path", str(板),
    ], capture_output = True, text = True, errors = "replace", env = 环境)
    预测文本 = (预测结果.stdout or "") + "\n" + (预测结果.stderr or "")
    (目录 / "predict.log").write_text(预测文本, encoding = "utf-8")
    if 预测结果.returncode != 0 or not 板.exists():
        raise RuntimeError("chemprop predict 返回 %d，日志 %s，末尾：%s"
                           % (预测结果.returncode, 目录 / "predict.log", 预测文本[-600:]))

    出 = pd.read_csv(板, encoding = "utf-8-sig")
    预列 = [c for c in 出.columns if c.strip().lower() != "smiles"]
    assert len(预列) == 1, "预测文件不是一列预测：%s" % 出.columns.tolist()
    assert len(出) == len(测试), ("预测 %d 行，测试 %d 行" % (len(出), len(测试)))
    assert 测试["smiles"].is_unique and 出["smiles"].is_unique, "SMILES 有重复"
    assert set(测试["smiles"]) == set(出["smiles"]), "预测的 SMILES 集合与测试不一致"

    合并 = 测试[["smiles"]].merge(出[["smiles"] + 预列], on = "smiles",
                                  how = "left", validate = "one_to_one")
    值 = 合并[预列[0]].to_numpy(float)
    assert 值.shape == (len(测试),), ("预测形状 %s，应该是 (%d,)" % (值.shape, len(测试)))
    assert np.isfinite(值).all(), "预测里有非有限值"

    诊断 = {"种子": 种子, "训练行": 训数, "验证占位行": 占位数, "测试行": 测数,
            "chemprop报尺寸": list(报尺寸), "停因": 停因,
            "训练秒": round(用时, 1), "目录": str(目录)}

    return 值, 诊断, 目录


def 跑一折(折种子, 折号, y, 是主, 保留):
    表 = pd.read_csv(折表根 / 折种子 / ("data_f%d.csv" % 折号), encoding = "utf-8-sig")
    row, split = 核折表(表, y, 是主)
    row测 = row[split == "test"]
    主测 = 是主[row测]

    出目录 = 出根 / 折种子
    存行 = 出目录 / ("f%d_row.npy" % 折号)
    存们 = [出目录 / ("f%d_s%d.npy" % (折号, s)) for s in 种子们]
    if 存行.exists() and all(p.exists() for p in 存们):
        #断点续跑也要核内容，不能只看文件在不在
        存的行 = np.load(存行)
        assert np.array_equal(存的行, row测), ("%s f%d 已有产物的行号与本次折表不符，"
                                              "不能跳过" % (折种子, 折号))
        return 折种子, 折号, True, "已有且核对通过，跳过"

    各, 诊断, 目录们, 用时 = {}, [], [], {}
    for s in 种子们:
        值, 记, 目录 = 跑一个种子(表, row, split, 折种子, 折号, s)
        各[s] = 值
        诊断.append(记)
        目录们.append(目录)
        用时[s] = 记["训练秒"]

    出目录.mkdir(parents = True, exist_ok = True)
    for s in 种子们:
        np.save(出目录 / ("f%d_s%d.npy" % (折号, s)), 各[s])
    np.save(存行, row测)

    平均 = np.mean([各[s] for s in 种子们], axis = 0)
    真 = y[row测]
    成绩 = 指标(真[主测], 平均[主测])

    (出目录 / ("f%d_meta.json" % 折号)).write_text(json.dumps({
        "折种子": 折种子, "折号": int(折号), "轮数": 轮数, "早停": "关（patience 取总轮数）",
        "测试条数_折表": int(len(row测)), "主表测试条数": int(主测.sum()),
        "种子诊断": 诊断, "预训练": 预训练,
        "R2主表": 成绩["R2"], "MAE主表": 成绩["MAE"], "RMSE主表": 成绩["RMSE"],
        "n主表": 成绩["n"],
    }, ensure_ascii = False, indent = 1), encoding = "utf-8")

    if not 保留:
        for 目录 in 目录们:
            shutil.rmtree(目录, ignore_errors = True)

    return 折种子, 折号, True, ("主表 %d 条 ｜ 训练 %d ｜ 测试 %d ｜ R2 %.4f MAE %.2f ｜ "
                                "单种子 %.1f 分"
                                % (成绩["n"], 诊断[0]["训练行"], len(row测),
                                   成绩["R2"], 成绩["MAE"],
                                   np.mean(list(用时.values())) / 60))


def 核整套覆盖(折种子, y, 是主):
    """一套十折跑完，检查每条主表分子恰好被预测一次。"""
    出目录 = 出根 / 折种子
    全 = []
    for 行文件 in sorted(出目录.glob("f*_row.npy")):
        全.append(np.load(行文件))
    并 = np.concatenate(全)
    次 = np.bincount(并, minlength = 2471)
    assert int((次[是主] == 1).sum()) == int(是主.sum()), (
        "%s 主表覆盖不全：%d / %d" % (折种子, int((次[是主] == 1).sum()), int(是主.sum())))
    assert int(((次 != 0) & (次 != 1)).sum()) == 0, "%s 有重复预测的行" % 折种子
    return int(并.size)


def main():
    global 每进程线程
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default = "random_s114514", help = "逗号分隔的折种子目录名")
    ap.add_argument("--seed", default = None, help = "单个折种子（与 --seeds 互斥）")
    ap.add_argument("--folds", default = "", help = "逗号分隔；留空表示每套按自己实际的折数全跑")
    ap.add_argument("--workers", type = int, default = 4, help = "并发折数，按可用显存与内存调整")
    ap.add_argument("--keep-work", action = "store_true", help = "保留每折模型文件（默认删）")
    ap.add_argument("--cpus-per-proc", type = int, default = 4, help = "每个 chemprop 进程的线程数")
    a = ap.parse_args()

    assert not (a.seed and a.seeds != "random_s114514"), "--seed 与 --seeds 只能给一个"
    折种子们 = [x for x in (a.seed or a.seeds).split(",") if x != ""]
    指定折 = [int(x) for x in a.folds.split(",") if x != ""] if a.folds else []

    def 该套折号(s):
        #随机十折有十张折表；骨架与分子式各五张。没显式指定折号就按实际文件数来
        if 指定折:
            return 指定折
        return sorted(int(p.stem.replace("data_f", ""))
                      for p in (折表根 / s).glob("data_f*.csv"))

    #上限按显存除以单条约 2.7 GB 再留余量，这里给 12 当硬顶
    assert 1 <= a.workers <= 12, "并发必须在 1 到 12 之间"
    assert 1 <= a.cpus_per_proc <= 16, "每进程线程数必须在 1 到 16 之间"
    每进程线程 = a.cpus_per_proc
    assert len(set(折种子们)) == len(折种子们), "折种子有重复"
    assert len(set(指定折)) == len(指定折), "折号有重复"
    for s in 折种子们:
        assert (折表根 / s).is_dir(), "折表目录不存在：%s" % (折表根 / s)
        折们_s = 该套折号(s)
        assert 折们_s, "套 %s 里一张折表都没有" % s
        for f in 折们_s:
            assert (折表根 / s / ("data_f%d.csv" % f)).exists(), "缺折表 %s f%d" % (s, f)
    assert Path(预训练).exists(), "预训练权重不存在：%s" % 预训练
    assert Path(chemprop).exists(), "chemprop 不存在：%s" % chemprop

    y, 是主 = 读池()
    任务 = [(s, f) for s in 折种子们 for f in 该套折号(s)]
    print("9:1 图神经网络：%d 个折任务 ｜ 固定 %d 轮不早停 ｜ 每折种子 %s ｜ 并发 %d"
          % (len(任务), 轮数, 种子们, a.workers), flush = True)

    坏, 完成, 起 = [], 0, time.time()
    with ThreadPoolExecutor(max_workers = a.workers) as ex:
        任务表 = {ex.submit(跑一折, s, f, y, 是主, a.keep_work): (s, f) for s, f in 任务}
        for 结果 in as_completed(任务表):
            种子, 折号 = 任务表[结果]
            try:
                _, _, 好, 说明 = 结果.result()
            except Exception as 异常:
                坏.append((种子, 折号, repr(异常)))
                print("  失败 %s f%d：%r" % (种子, 折号, 异常), flush = True)
                traceback.print_exc()
                完成 += 1
                continue
            完成 += 1
            print("  %s f%d 完成：%s" % (种子, 折号, 说明), flush = True)
            if 完成 % 5 == 0:
                已用 = (time.time() - 起) / 60
                print("  %d/%d ｜ 已用 %.1f 分 ｜ 预计还剩 %.0f 分"
                      % (完成, len(任务), 已用, 已用 / 完成 * (len(任务) - 完成)), flush = True)

    for s in 折种子们:
        折们_s = 该套折号(s)
        #只有在没显式指定折号、也就是整批跑完的情况下才做覆盖核对；
        #冒烟只跑一折时做这个必然报「覆盖不全」
        if (not 指定折) and 折们_s == list(range(len(折们_s))):
            try:
                总数 = 核整套覆盖(s, y, 是主)
                print("  %s 十折覆盖核对通过：%d 条测试预测，主表 1,424 各一次" % (s, 总数),
                      flush = True)
            except AssertionError as 异常:
                坏.append((s, "覆盖", repr(异常)))
                print("  覆盖核对失败 %s：%s" % (s, 异常), flush = True)

    print("结束：失败 %d 个 %s ｜ 总用时 %.1f 分"
          % (len(坏), 坏[:5], (time.time() - 起) / 60), flush = True)
    if 坏:
        sys.exit(1)


if __name__ == "__main__":
    main()
