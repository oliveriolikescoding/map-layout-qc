# -*- coding: utf-8 -*-
"""把 meta 里的框叠回原图，拼成核对网格。"""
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

CJK = FontProperties(family=["Times New Roman", "SimSun"])
COLORS = {"caption": "#d62728", "legend": "#1f77b4", "scalebar": "#2ca02c",
          "north": "#9467bd", "colorbar": "#ff7f0e", "note": "#8c564b"}


def main(data_dir="data", split="train", out="docs/_check_overlay.png", limit=9):
    metas = sorted(glob.glob(os.path.join(data_dir, "meta", f"{split}_*.json")))[:limit]
    if not metas:
        sys.exit("没有 meta")
    cols = 3
    rows = (len(metas) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, 4.55 * rows * 1.05), dpi=110)
    axes = axes.reshape(-1)
    for ax, mp in zip(axes, metas):
        m = json.load(open(mp, encoding="utf-8"))
        img = mpimg.imread(os.path.join(data_dir, m["file"]))
        ax.imshow(img)
        for a in m["instances"]:
            x, y, w, h = a["bbox"]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=COLORS[a["category"]], linewidth=1.2))
        ax.set_title(f"{m['id']}  {m['layout']['legend_pos']}", fontproperties=CJK, fontsize=8)
        ax.axis("off")
    for ax in axes[len(metas):]:
        ax.axis("off")
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    fig.legend(handles, list(COLORS.keys()), loc="lower center", ncol=6,
               prop=CJK, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110)
    print("写出", out, len(metas), "张")


if __name__ == "__main__":
    main()
