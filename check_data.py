# -*- coding: utf-8 -*-
"""数据集自检：COCO 合法性、框在画幅内、类别计数、要素缺失率。"""
import glob
import json
import os
import sys
from collections import Counter

CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]


def main(data_dir="data", split="train"):
    metas = sorted(glob.glob(os.path.join(data_dir, "meta", f"{split}_*.json")))
    if not metas:
        sys.exit("无 meta")
    bad = []
    cnt = Counter()
    inst_cnt = Counter()
    for mp in metas:
        m = json.load(open(mp, encoding="utf-8"))
        W, H = m["width"], m["height"]
        for inst in m["instances"]:
            inst_cnt[inst["category"]] += 1
            x, y, w, h = inst["bbox"]
            if w <= 0 or h <= 0 or x < -2 or y < -2 or x + w > W + 2 or y + h > H + 2:
                bad.append((m["id"], inst["category"], inst["bbox"]))
        for c, present in m["presence"].items():
            if present:
                cnt[c] += 1
    n = len(metas)
    print(f"{split}: {n} 图")
    for c in CLASSES:
        print(f"  {c:9s} 出现 {cnt[c]:3d}/{n} ({cnt[c]/n*100:5.1f}%)  实例 {inst_cnt[c]:3d}")
    if bad:
        print(f"越界或零面积框 {len(bad)} 个：", bad[:5])
    else:
        print("框全部落在画幅内")
    coco = json.load(open(os.path.join(data_dir, "annotations", f"{split}.json"), encoding="utf-8"))
    assert len(coco["images"]) == n, "图像数与 meta 不一致"
    print(f"COCO: {len(coco['images'])} 图 / {len(coco['annotations'])} 框 / {len(coco['categories'])} 类")
    return len(bad)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    main(split=split)
