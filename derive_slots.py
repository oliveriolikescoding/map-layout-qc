# -*- coding: utf-8 -*-
"""从渲染真值统计三种版式的槽位（中位框），写成 slots.json 供规则法使用。

只统计训练集；槽位本身由渲染脚本的布局参数决定，这里取实测中位数以抵消字号与文本长度差异。
"""
import json
from collections import defaultdict

import numpy as np

CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]

coco = json.load(open("data/annotations/train.json", encoding="utf-8"))
imgs = {im["id"]: im for im in coco["images"]}
by_img = defaultdict(lambda: defaultdict(list))
for a in coco["annotations"]:
    by_img[a["image_id"]][CLASSES[a["category_id"]]].append(a["bbox"])


def style_of(leg):
    if leg is None:
        return "right"
    x = leg[0]
    return "right" if x > 0.6 * 1169 else ("inside" if x < 0.15 * 1169 else "below")


slots = defaultdict(lambda: defaultdict(list))
for iid, items in by_img.items():
    st = style_of(items["legend"][0] if items["legend"] else None)
    for c in CLASSES:
        for b in items.get(c, []):
            slots[st][c].append(b)

out = {}
for st, per in slots.items():
    out[st] = {}
    for c, boxes in per.items():
        med = np.median(np.array(boxes), axis=0)
        out[st][c] = [round(float(v), 1) for v in med]

with open("slots.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
for st, per in out.items():
    print(st, {c: per.get(c) for c in CLASSES})
