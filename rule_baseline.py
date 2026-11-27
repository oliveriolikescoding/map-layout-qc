# -*- coding: utf-8 -*-
"""规则法基线：先由图廓线判定版式，再按槽位取框，用槽位内像素结构判定要素有无。

槽位来自 `slots.json`；本脚本不读取标注。
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]


def longest_run(mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return 0
    groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    return max(len(g) for g in groups)


def detect_style(img):
    g = img.mean(axis=2)
    dark = g < 120
    H, W = g.shape
    rows = [y for y in range(H) if longest_run(dark[y]) >= 0.5 * W]
    cols = [x for x in range(W) if longest_run(dark[:, x]) >= 0.5 * H]
    if not rows or not cols:
        return "right"
    x0, x1 = min(cols), max(cols)
    y1 = max(rows)
    if (x1 - x0) < 0.75 * W:
        return "right"
    return "below" if y1 < 0.845 * H else "inside"


def evidence(patch, kind):
    if patch.size == 0:
        return 0.0
    g = patch.mean(axis=2)
    sat = patch.max(axis=2) - patch.min(axis=2)
    dark = g < 120
    if kind == "text":
        return float(dark.mean())
    if kind == "scalebar":
        best = max((longest_run(dark[y]) for y in range(g.shape[0])), default=0)
        return 1.0 if best >= 0.55 * g.shape[1] else 0.0
    if kind == "colorbar":
        col = g[:, g.shape[1] // 2]
        return 1.0 if float(col.std()) > 18 else 0.0
    if kind == "legend":
        lab, n = ndimage.label(sat > 30)
        good = 0
        for sl in ndimage.find_objects(lab):
            h = sl[0].stop - sl[0].start
            w = sl[1].stop - sl[1].start
            if 8 <= w <= 60 and 3 <= h <= 22:
                good += 1
        return 1.0 if good >= 4 else 0.0
    if kind == "north":
        return min(1.0, float(dark.mean()) * 1.8)
    return 0.0


KIND = {"caption": "text", "note": "text", "legend": "legend",
        "scalebar": "scalebar", "north": "north", "colorbar": "colorbar"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data")
    ap.add_argument("--slots", default="slots.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    slots = json.load(open(args.slots, encoding="utf-8"))
    imgs = sorted(glob.glob(os.path.join(args.data, "images", f"{args.split}_*.jpg")))
    if not imgs:
        raise SystemExit("无图像")

    preds = []
    styles = {k: 0 for k in slots}
    for p in imgs:
        iid = int(os.path.basename(p).replace(".jpg", "").split("_")[-1])
        iid += 100000 if args.split == "val" else 200000 if args.split == "test" else 0
        img = np.asarray(Image.open(p).convert("RGB")).astype(np.int16)
        st = detect_style(img)
        styles[st] = styles.get(st, 0) + 1
        for c in CLASSES:
            if c not in slots[st]:
                continue
            x, y, w, h = [int(round(v)) for v in slots[st][c]]
            patch = img[max(0, y):max(0, y) + max(1, h), max(0, x):max(0, x) + max(1, w)]
            e = evidence(patch, KIND[c])
            if e <= 0.0:
                continue
            preds.append({"image_id": iid, "category_id": CLASSES.index(c),
                          "bbox": slots[st][c], "score": round(min(0.95, 0.4 + 0.5 * e), 3)})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(preds, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{args.split}: {len(imgs)} 图，{len(preds)} 个预测；版式判定 {styles} → {args.out}")


if __name__ == "__main__":
    main()
