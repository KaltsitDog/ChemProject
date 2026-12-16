# -*- coding: utf-8 -*-
"""复算图 3：按分子平均随机五套的折外预测。

每套每折：0.67 * 表格 + 0.33 * 图（三训练种子平均），按行号填进 2471 长向量；
每套每分子恰好出现一次；五套取平均后，在主表 1,424 条上算指标。
输出重算_permol_5seed_random.csv（row、实测、预测、残差）与 JSON。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data"
SETS = ["random_s114514", "random_s2024", "random_s777", "random_s2025", "random_s2026"]
W_TAB = 0.67

z = np.load(P / "主口径池_20261130.npz", allow_pickle=True)
y = np.asarray(z["y"], float)
main = np.asarray(z["是主表"], bool)
n = len(y)

acc = np.zeros(n)
cnt = np.zeros(n)

for s in SETS:
    one = np.full(n, np.nan)
    seen = np.zeros(n, int)
    for k in range(10):
        dt = np.load(P / "pred" / "tabpfn_91_20261214" / s / ("%s_f%d.npz" % (s, k)), allow_pickle=True)
        tr = np.asarray(dt["row"]).astype(int)
        tp = np.asarray(dt["pred"], float)
        gd = P / "pred" / "gnn91" / s
        gr = np.load(gd / ("f%d_row.npy" % k)).astype(int)
        assert np.array_equal(tr, gr), (s, k, "row 不一致")
        g = np.mean([np.load(gd / ("f%d_s%d.npy" % (k, sd))) for sd in (1, 2, 3)], axis=0)
        f = W_TAB * tp + (1 - W_TAB) * g
        assert np.isfinite(f).all()
        assert np.all(seen[tr] == 0), (s, k, "重复行")
        one[tr] = f
        seen[tr] += 1
    assert np.all(seen[main] == 1), (s, "主表覆盖不是恰好一次")
    acc[main] += one[main]
    cnt[main] += 1

assert np.all(cnt[main] == len(SETS))
sel = main & np.isfinite(y) & np.isfinite(acc)
pred = acc[sel] / cnt[sel]
yy = y[sel]
e = pred - yy
r2 = float(1 - (e ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
mae = float(np.abs(e).mean())
rmse = float(np.sqrt((e ** 2).mean()))

print("n =", int(sel.sum()))
print("随机五套按分子平均：R2 %.4f  MAE %.4f  RMSE %.4f" % (r2, mae, rmse))

df = pd.DataFrame({"row": np.flatnonzero(sel), "实测": yy, "预测": pred, "残差": e})
out_csv = Path(__file__).resolve().parent / "重算_permol_5seed_random.csv"
out_csv.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_csv, index=False, encoding="utf-8-sig")
out_json = Path(__file__).resolve().parent / "重算_permol_5seed_random.json"
out_json.write_text(json.dumps(dict(fold_sets=SETS, w_tab=W_TAB, n=int(sel.sum()),
                                    r2=r2, mae=mae, rmse=rmse), ensure_ascii=False, indent=1),
                    encoding="utf-8")
print("落盘", out_csv, out_json)
