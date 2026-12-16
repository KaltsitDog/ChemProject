# -*- coding: utf-8 -*-
"""包完整性自检：只读、不训练、不联网。

判据（与 docs/数据清单.md 一致）：
  现行口径十一套折表：随机五套各 10 折 + 骨架三套各 5 折 + 分子式三套各 5 折 = 80 张 data_f*.csv
  折外预测：表格那一路 80 个 npz、图那一路 80 折 × 3 种子 = 240 个 npy 加 80 个 row
  主口径池 2471 行 / 可训 2468 / 主表 1424

"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
DATA = os.path.join(PKG, "data")

随机五 = ["random_s114514", "random_s2024", "random_s777", "random_s2025", "random_s2026"]
骨架三 = ["scaffold", "scaffold_s2", "scaffold_s3"]
分子式三 = ["formula", "formula_s2", "formula_s3"]
十一套 = 随机五 + 骨架三 + 分子式三

问题 = []


def check(cond, msg):
    print(("  OK   " if cond else "  失败 ") + msg)
    if not cond:
        问题.append(msg)


print("== 折表（现行十一套）==")
总折 = 0
缺 = []
for 套 in 十一套:
    d = os.path.join(DATA, "folds2471", 套)
    n = len(glob.glob(os.path.join(d, "data_f*.csv")))
    期望 = 10 if 套 in 随机五 else 5
    if n != 期望:
        缺.append("%s 有 %d 折，应 %d" % (套, n, 期望))
    总折 += n
print("  十一套合计 %d 张（随机五套 ×10 ＋ 骨架/分子式各三套 ×5）" % 总折)
check(总折 == 80, "现行十一套折文件应为 80 张")
for x in 缺:
    print("    " + x)
check(not 缺, "十一套折表齐全")

print("== 折外预测：表格那一路 ==")
表 = glob.glob(os.path.join(DATA, "pred", "tabpfn_91_20261214", "*", "*.npz"))
套有 = sorted({os.path.basename(os.path.dirname(p)) for p in 表})
print("  表格 %d 个 npz，覆盖 %d 套" % (len(表), len(套有)))
check(len(表) == 80, "表格那一路应有 80 个 npz")
check(套有 == sorted(十一套), "表格那一路的套名应与十一套一致")

print("== 折外预测：图那一路 ==")
图 = glob.glob(os.path.join(DATA, "pred", "gnn91", "*", "*.npy"))
种子 = [p for p in 图 if "_s" in os.path.basename(p)]
行 = [p for p in 图 if os.path.basename(p).endswith("_row.npy")]
print("  图那一路：种子预测 %d 个、行号 %d 个，合计 %d 个 npy" % (len(种子), len(行), len(图)))
check(len(种子) == 240, "图那一路的种子预测应有 240 个（80 折 × 3 种子）")
check(len(行) == 80, "图那一路的行号应有 80 个（每折一个）")

print("== 主口径池 ==")
z = np.load(os.path.join(DATA, "主口径池_20261130.npz"), allow_pickle = True)
y = np.asarray(z["y"], float)
是主 = np.asarray(z["是主表"]).astype(bool)
print("  行数 %d ｜ 可训 %d ｜ 主表 %d" % (len(y), int(np.isfinite(y).sum()), int(是主.sum())))
check(len(y) == 2471, "池应为 2471 行")
check(int(np.isfinite(y).sum()) == 2468, "可训应为 2468 条")
check(int(是主.sum()) == 1424, "主表应为 1424 条")
check(int((是主 & ~np.isfinite(y)).sum()) == 0, "主表里不应有无效标签")

print("== 两路行号逐折一致（表格 npz 的 row 与图 npy 的 row）==")
不一致 = []
for 套 in 十一套:
    for p in glob.glob(os.path.join(DATA, "pred", "tabpfn_91_20261214", 套, "*.npz")):
        f = os.path.basename(p).split("_f")[1].split(".")[0]
        表行 = np.asarray(np.load(p, allow_pickle = True)["row"], int)
        图行路径 = os.path.join(DATA, "pred", "gnn91", 套, "f%s_row.npy" % f)
        if not os.path.exists(图行路径):
            不一致.append("%s f%s 缺图行号" % (套, f))
            continue
        图行 = np.asarray(np.load(图行路径), int)
        if not np.array_equal(表行, 图行):
            不一致.append("%s f%s 行号不一致" % (套, f))
for x in 不一致[:8]:
    print("    " + x)
check(not 不一致, "80 折的两路行号应逐折完全相同")

print("== 折表 test 行 / td / is_main 与预测、池一致 ==")
折表问题 = []
for 套 in 十一套:
    for f in range(10 if 套 in 随机五 else 5):
        d = pd.read_csv(os.path.join(DATA, "folds2471", 套, "data_f%d.csv" % f),
                        encoding = "utf-8-sig")
        rr = d["row"].to_numpy(int)
        if len(d) != 2468 or len(set(rr.tolist())) != len(rr):
            折表问题.append("%s f%d 行数或行号重复异常" % (套, f))
            continue
        if abs(d["td"].to_numpy(float) - y[rr]).max() > 1e-8:
            折表问题.append("%s f%d 折表 td 与池 y 不一致" % (套, f))
        if not np.array_equal(d["is_main"].to_numpy(int), 是主[rr].astype(int)):
            折表问题.append("%s f%d 折表 is_main 与池不一致" % (套, f))
        测 = rr[d["split"].astype(str).to_numpy() == "test"]
        p = os.path.join(DATA, "pred", "tabpfn_91_20261214", 套, "%s_f%d.npz" % (套, f))
        预行 = np.asarray(np.load(p, allow_pickle = True)["row"], int)
        if not np.array_equal(np.sort(测), np.sort(预行)):
            折表问题.append("%s f%d 折表 test 行与预测行不一致" % (套, f))
for x in 折表问题[:8]:
    print("    " + x)
check(not 折表问题, "80 折的折表 td、is_main、test 行应与池及预测一致")

print()
if 问题:
    print("自检未通过，%d 项：" % len(问题))
    for x in 问题:
        print("  - " + x)
    raise SystemExit(1)
print("自检通过：十一套 80 折、两路产物齐、行号一致、池条数正确")
