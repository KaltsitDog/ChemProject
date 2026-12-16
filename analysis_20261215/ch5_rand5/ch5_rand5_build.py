# -*- coding: utf-8 -*-
"""第五章统一口径：随机五套、按分子平均预测、固定融合权重 0.67。

用冻结折外预测与折表计算每个主表分子的
  - 每套预测：0.67 * 表格先验网络 + 0.33 * 图神经网络三个训练种子平均
  - 每套近邻：该折训练集（split != "test" 且 y 有限）Morgan r=2/2048、Tanimoto >= 0.70 的个数
  - 每套最近五个邻居的实测温度均值、总体标准差、最高相似度（供 5.2 偏差拆解用）
  - 汇总：预测取五套算术平均；邻居数取五套中位；最近五邻统计取五套算术平均

冒烟：--smoke 20 只算主表前 20 条走完整流程，不写正式产物；全量才落盘。
产物：本目录 逐分子_随机五套.csv、汇总_随机五套.json。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

P = Path(__file__).resolve().parents[2] / "data"
OUT = Path(__file__).resolve().parent
SETS = ["random_s114514", "random_s2024", "random_s777", "random_s2025", "random_s2026"]
W_TAB = 0.67
W_GNN = 0.33
THRESH = 0.70
K_NN = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="只算主表前 N 条，不落正式产物")
    args = ap.parse_args()
    n_use = args.smoke if args.smoke > 0 else None

    z = np.load(P / "主口径池_20261130.npz", allow_pickle=True)
    y_all = np.asarray(z["y"], float)
    main_mask = np.asarray(z["是主表"], bool)
    smiles_all = np.asarray(z["smiles"]).astype(str)
    rows = np.where(main_mask)[0]
    assert len(rows) == 1424, len(rows)
    assert np.isfinite(y_all[rows]).all()
    y = y_all[rows]
    pos = {int(r): k for k, r in enumerate(rows)}
    n_total = len(rows) if n_use is None else n_use
    assert 1 <= n_total <= len(rows)
    print("池 %d 行，主表 %d 条；本次处理主表前 %d 条" % (len(y_all), len(rows), n_total))

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for s in smiles_all:
        m = Chem.MolFromSmiles(s)
        assert m is not None, s
        fp = gen.GetFingerprint(m)
        assert fp is not None
        fps.append(fp)
    print("指纹就绪 %d 个" % len(fps))

    pred = {s: np.full(len(rows), np.nan) for s in SETS}
    nbr = {s: np.full(len(rows), -1, int) for s in SETS}
    nn_mean = {s: np.full(len(rows), np.nan) for s in SETS}
    nn_std = {s: np.full(len(rows), np.nan) for s in SETS}
    max_sim = {s: np.full(len(rows), np.nan) for s in SETS}
    per_set = []

    tab_dir = P / "pred" / "tabpfn_91_20261214"
    gnn_dir = P / "pred" / "gnn91"

    for s in SETS:
        tab_files = sorted(tab_dir.joinpath(s).glob("%s_f*.npz" % s))
        folds_tab = sorted(int(p.stem.split("_f")[1]) for p in tab_files)
        folds_gnn = sorted(int(p.name.split("_")[0][1:]) for p in gnn_dir.joinpath(s).glob("f*_row.npy"))
        assert folds_tab == list(range(10)), (s, folds_tab)
        assert folds_gnn == list(range(10)), (s, folds_gnn)
        for k in range(10):
            zt = np.load(tab_dir / s / ("%s_f%d.npz" % (s, k)), allow_pickle=True)
            tr = np.asarray(zt["row"], int)
            tp = np.asarray(zt["pred"], float).reshape(-1)
            gr = np.asarray(np.load(gnn_dir / s / ("f%d_row.npy" % k)), int)
            assert np.array_equal(tr, gr), (s, k, "表格与图行号不一致")
            gp = np.mean([np.asarray(np.load(gnn_dir / s / ("f%d_s%d.npy" % (k, sd))), float).reshape(-1)
                          for sd in (1, 2, 3)], axis=0)
            assert len(gp) == len(tr) and len(tp) == len(tr)
            assert np.isfinite(tp).all() and np.isfinite(gp).all()
            fused = W_TAB * tp + W_GNN * gp

            fold = pd.read_csv(P / "folds2471" / s / ("data_f%d.csv" % k), encoding="utf-8-sig")
            test_rows = fold.loc[fold["split"] == "test", "row"].to_numpy(int)
            assert len(test_rows) == len(set(test_rows.tolist()))
            assert set(tr.tolist()) <= set(test_rows.tolist()), (s, k, "预测行不在测试集")
            train_rows = fold.loc[fold["split"] != "test", "row"].to_numpy(int)
            train_rows = train_rows[np.isfinite(y_all[train_rows])]
            assert len(train_rows) >= 1900, (s, k, len(train_rows))
            train_fps = [fps[r] for r in train_rows]
            train_y = y_all[train_rows]

            for r, pv in zip(tr, fused):
                if not main_mask[r]:
                    continue
                kp = pos[int(r)]
                if kp >= n_total:
                    continue
                assert nbr[s][kp] < 0, (s, int(r), "同一套内被测试两次")
                sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[r], train_fps), float)
                order = np.argsort(-sims)[:K_NN]
                nbr[s][kp] = int((sims >= THRESH).sum())
                pred[s][kp] = float(pv)
                nn_mean[s][kp] = float(train_y[order].mean())
                nn_std[s][kp] = float(train_y[order].std(ddof=0))
                max_sim[s][kp] = float(sims[order[0]])
        assert (nbr[s][:n_total] >= 0).all(), (s, "覆盖不全")
        assert np.isfinite(pred[s][:n_total]).all()
        e = y[:n_total] - pred[s][:n_total]
        rec = dict(套=s, 折数=10, 覆盖=int((nbr[s][:n_total] >= 0).sum()),
                   MAE=float(np.abs(e).mean()),
                   R2=float(1 - (e ** 2).sum() / ((y[:n_total] - y[:n_total].mean()) ** 2).sum()),
                   零邻居=int((nbr[s][:n_total] == 0).sum()))
        per_set.append(rec)
        print("  %-16s 覆盖 %4d MAE %.4f 零邻居 %d" % (s, rec["覆盖"], rec["MAE"], rec["零邻居"]))

    p5 = np.mean(np.stack([pred[s][:n_total] for s in SETS]), axis=0)
    nmed = np.median(np.stack([nbr[s][:n_total] for s in SETS]), axis=0)
    assert np.allclose(nmed, np.round(nmed)), "五套邻居数中位应为整数"
    nmed = nmed.astype(int)
    mn5 = np.mean(np.stack([nn_mean[s][:n_total] for s in SETS]), axis=0)
    sd5 = np.mean(np.stack([nn_std[s][:n_total] for s in SETS]), axis=0)
    ms5 = np.mean(np.stack([max_sim[s][:n_total] for s in SETS]), axis=0)
    assert np.isfinite(p5).all() and np.isfinite(mn5).all() and np.isfinite(sd5).all() and np.isfinite(ms5).all()
    yy = y[:n_total]
    e = p5 - yy
    mae = float(np.abs(e).mean())
    r2 = float(1 - (e ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
    rmse = float(np.sqrt((e ** 2).mean()))
    big = int((np.abs(e) > 40).sum())
    print("\n五套按分子平均：n=%d R2 %.6f MAE %.6f RMSE %.6f |e|>40: %d" % (n_total, r2, mae, rmse, big))
    print("零邻居(中位) %d (%.2f%%)" % (int((nmed == 0).sum()), 100 * (nmed == 0).mean()))

    res = dict(fold_sets=SETS, w_tab=W_TAB, w_gnn=W_GNN, threshold=THRESH, k_nn=K_NN,
               n=n_total, r2=r2, mae=mae, rmse=rmse, big_err_gt40=big,
               zero_nbr=int((nmed == 0).sum()), per_set=per_set,
               neighbor_train_rule='fold split != "test" and pool y finite')
    if n_use is not None:
        print("冒烟模式：不落正式产物")
        return

    existing = pd.read_csv(Path(__file__).resolve().parent / "既有_permol_5seed_random.csv", encoding="utf-8-sig")
    assert len(existing) == 1424
    assert np.array_equal(existing["row"].to_numpy(int), rows), "既有逐分子表行号与本脚本不一致"
    assert np.allclose(existing["预测"].to_numpy(float), p5, atol=1e-9, rtol=1e-12), "与既有图3逐分子预测不一致"
    assert np.allclose(existing["实测"].to_numpy(float), yy, atol=1e-12)
    assert abs(r2 - 0.7779945602292243) < 1e-12 and abs(mae - 22.85961800310322) < 1e-10
    assert abs(rmse - 31.30806711150115) < 1e-10
    res["crosscheck"] = dict(file="既有_permol_5seed_random.csv",
                             pred_max_abs_diff=float(np.abs(existing["预测"].to_numpy(float) - p5).max()),
                             rows_equal=True)

    df = pd.DataFrame({"池行号": rows, "smiles": smiles_all[rows], "真值": y})
    for s in SETS:
        df["预测_" + s] = pred[s]
        df["邻居数_" + s] = nbr[s]
        df["前五邻均值_" + s] = nn_mean[s]
        df["前五邻标准差_" + s] = nn_std[s]
        df["最高相似度_" + s] = max_sim[s]
    df["预测_随机五套均值"] = p5
    df["邻居数_随机五套中位"] = nmed
    df["前五邻均值_五套均值"] = mn5
    df["前五邻标准差_五套均值"] = sd5
    df["最高相似度_五套均值"] = ms5
    df["残差_真值减预测"] = y - p5
    assert len(df) == 1424 and df.notna().sum().min() == 1424
    df.to_csv(OUT / "逐分子_随机五套.csv", index=False, encoding="utf-8-sig")
    (OUT / "汇总_随机五套.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写出", OUT / "逐分子_随机五套.csv")
    print("写出", OUT / "汇总_随机五套.json")


if __name__ == "__main__":
    main()
