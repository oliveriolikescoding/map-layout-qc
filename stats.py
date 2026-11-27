# -*- coding: utf-8 -*-
"""汇总数据集统计到 docs/data_stats.csv。"""
import glob
import json
import os
from collections import Counter

CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]

rows = []
for split in ("train", "val", "test"):
    metas = sorted(glob.glob(os.path.join("data", "meta", f"{split}_*.json")))
    n = len(metas)
    pres, inst = Counter(), Counter()
    for mp in metas:
        m = json.load(open(mp, encoding="utf-8"))
        for c, v in m["presence"].items():
            pres[c] += int(v)
        for a in m["instances"]:
            inst[a["category"]] += 1
    for c in CLASSES:
        rows.append([split, c, n, pres[c], round(pres[c] / n * 100, 1), inst[c]])

os.makedirs("docs", exist_ok=True)
with open("docs/data_stats.csv", "w", encoding="utf-8-sig") as fh:
    fh.write("split,category,images,present,present_pct,instances\n")
    for r in rows:
        fh.write(",".join(str(x) for x in r) + "\n")
print("写出 docs/data_stats.csv", len(rows), "行")
