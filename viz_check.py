# -*- coding: utf-8 -*-
"""把规则法与真值框画在同一张图上，核对偏差。"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties

FP = FontProperties(fname=r"C:\Windows\Fonts\STSONG.TTF")
CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]

split = sys.argv[1] if len(sys.argv) > 1 else "test"
pred_path = sys.argv[2] if len(sys.argv) > 2 else "build/preds_rule_test.json"
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 3

coco = json.load(open(f"data/annotations/{split}.json", encoding="utf-8"))
preds = json.load(open(pred_path, encoding="utf-8"))
by_img = {}
for a in coco["annotations"]:
    by_img.setdefault(a["image_id"], []).append(a)
for p in preds:
    by_img.setdefault(p["image_id"], []).append(p)

images = sorted(coco["images"], key=lambda im: im["id"])[:limit]
fig, axes = plt.subplots(len(images), 1, figsize=(10, 5.2 * len(images)), dpi=90)
if len(images) == 1:
    axes = [axes]
for ax, im in zip(axes, images):
    ax.imshow(mpimg.imread(os.path.join("data", im["file_name"])))
    for a in by_img.get(im["id"], []):
        c = "#d62728" if "category_id" in a and "score" not in a else "#1f77b4"
        x, y, w, h = a["bbox"]
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=c, linewidth=1.3,
                               linestyle="-" if c == "#d62728" else ":"))
    ax.set_title(f"{im['file_name']}  红=真值  蓝=规则法", fontproperties=FP, fontsize=9)
    ax.axis("off")
fig.tight_layout()
os.makedirs("docs", exist_ok=True)
fig.savefig("docs/_rule_vs_gt.png", dpi=90)
print("写出 docs/_rule_vs_gt.png")
