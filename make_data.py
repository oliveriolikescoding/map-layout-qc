# -*- coding: utf-8 -*-
"""合成图件数据集：随机版式渲染 + 渲染器直出 COCO 框标注。

用法：
    python make_data.py --n 20 --split train --out data --seed 42
输出：
    data/images/<split>_<idx>.jpg
    data/meta/<split>_<idx>.json     每图的版式、要素有无
    data/annotations/<split>.json    COCO 结构
"""
import argparse
import glob
import json
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon, Rectangle

CJK = FontProperties(fname=r"C:\Windows\Fonts\STSONG.TTF")
HEI = FontProperties(fname=r"C:\Windows\Fonts\simhei.ttf")
HEI_B = FontProperties(fname=r"C:\Windows\Fonts\simhei.ttf", weight="bold")
YAHEI = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")  # 华文宋体；本机 simsun.ttc 在 ≥9.5pt 无汉字输出
DPI = 100
FIG_W, FIG_H = 11.69, 8.27          # A4 横版，英寸
PX_W, PX_H = int(FIG_W * DPI), int(FIG_H * DPI)

# 四套六档顺序色阶
RAMPS = [
    ["#fef0d9", "#fdd49e", "#fdbb84", "#fc8d59", "#e34a33", "#b30000"],
    ["#eff3ff", "#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"],
    ["#f7fcb9", "#d9f0a3", "#addd8e", "#78c679", "#31a354", "#006837"],
    ["#f1eef6", "#d0d1e6", "#a6bddb", "#74a9cf", "#3690c0", "#0570b0"],
]
BINS = [82, 143, 281, 346, 487, 561, 2094]
CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]


def load_boundaries(geojson):
    """返回 [(name, [[(lon, lat), ...], ...]), ...]。"""
    raw = json.load(open(geojson, encoding="utf-8"))
    out = []
    for f in raw["features"]:
        name = f["properties"]["name"]
        geom = f["geometry"]
        rings = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        out.append((name, [np.asarray(r[0] if isinstance(r[0][0], (list, tuple)) else r) for r in rings]))
    return out


def load_values(csv_path):
    import csv as _csv
    vals = {}
    with open(csv_path, encoding="utf-8-sig") as fh:
        for row in _csv.DictReader(fh):
            vals[row["市州"].strip()] = float(row["人口"])
    return vals


def bin_index(v):
    for i in range(len(BINS) - 1):
        if BINS[i] <= v < BINS[i + 1]:
            return i
    return len(BINS) - 2


def draw_north_arrow(ax, x, y, h, font=CJK):
    """标准指北针：细长三角（左半黑、右半白）+ 短竖杆 + 顶部 N。返回 artist 列表。"""
    tip = y + h * 0.82
    base = y + h * 0.18
    tw = h * 0.52
    left = Polygon([(x, tip), (x, base), (x - tw * 0.5, base)], closed=True, transform=ax.transAxes,
                   facecolor="black", edgecolor="black", linewidth=0.5, zorder=7)
    right = Polygon([(x, tip), (x + tw * 0.5, base), (x, base)], closed=True, transform=ax.transAxes,
                    facecolor="white", edgecolor="black", linewidth=0.5, zorder=7)
    stem = Rectangle((x - h * 0.03, y), h * 0.06, h * 0.18, transform=ax.transAxes,
                     facecolor="black", edgecolor="none", zorder=7)
    for art in (left, right, stem):
        ax.add_patch(art)
    txt = ax.text(x, tip + h * 0.04, "N", transform=ax.transAxes, fontsize=7.2,
                  ha="center", va="bottom", fontproperties=font, zorder=7)
    return [left, right, stem, txt]


def draw_scalebar(ax, x, y, lon_span_deg, km_per_deg, length_km, labels=(0, 100, 200), font=CJK):
    """双段比例尺，坐标用 axes fraction。返回 artist 列表。"""
    span = length_km / (km_per_deg * lon_span_deg)  # 目标长度占图幅宽度的比例
    x1 = x + span
    hh = 0.010
    half = x + (x1 - x) / 2
    arts = []
    for xa, xb, col in ((x, half, "black"), (half, x1, "white")):
        arts.append(Rectangle((xa, y), xb - xa, hh, transform=ax.transAxes,
                              facecolor=col, edgecolor="black", linewidth=0.5, zorder=6))
        ax.add_patch(arts[-1])
    for frac, lab in zip((x, x + (x1 - x) / 2, x1), labels):
        arts.append(ax.text(frac, y - 0.004, str(lab), transform=ax.transAxes, fontsize=6.5,
                            ha="center", va="top", fontproperties=font, zorder=6))
    arts.append(ax.text(x1 + 0.035, y - 0.004, "km", transform=ax.transAxes, fontsize=6.5,
                        ha="left", va="top", fontproperties=font, zorder=6))
    return arts


def draw_colorbar(ax, x, y, colors, width=0.018, height=0.18, font=CJK):
    """纵向连续色标。返回 artist 列表。"""
    n = 64
    grad = np.linspace(0, 1, n).reshape(-1, 1)
    back = Rectangle((x - 0.010, y - 0.014), width + 0.040, height + 0.058, transform=ax.transAxes,
                     facecolor="white", edgecolor="#808080", linewidth=0.4, zorder=5.4)
    ax.add_patch(back)
    im = ax.imshow(grad, extent=(x, x + width, y, y + height), transform=ax.transAxes,
                   aspect="auto",
                   cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", colors),
                   origin="lower", zorder=6)
    box = Rectangle((x, y), width, height, transform=ax.transAxes, fill=False,
                    edgecolor="black", linewidth=0.5, zorder=6)
    ax.add_patch(box)
    arts = [im, box]
    for frac, lab in ((0.0, f"{BINS[0]}"), (1.0, f"{BINS[-1]}")):
        arts.append(ax.text(x + width + 0.004, y + frac * height, lab, transform=ax.transAxes,
                            fontsize=6.8, ha="left", va="bottom" if frac == 0 else "top",
                            fontproperties=font, zorder=6))
    arts.append(ax.text(x + width * 0.5, y + height + 0.008, "万人", transform=ax.transAxes,
                        fontsize=7.2, ha="center", va="bottom", fontproperties=font, zorder=6))
    return arts


NOTE_TEXT = ("边界取自 DataV.GeoAtlas，仅作空间参照，非法定界线；人口为 2023 年常住人口口径，"
             "单位万人；分级为自然间断点法，共 6 档；投影为地理坐标，比例尺按中心纬度换算；"
             "标注点为要素内部点，本图为示意性专题图，无审图号。")


def render_one(idx, split, seed, boundaries, values, data_dir, variant="none", style="base"):
    rnd = random.Random(seed * 1000 + idx)
    real = style == "real"
    font = (HEI if rnd.random() < 0.6 else CJK) if real else CJK
    leg_fs = rnd.uniform(7.2, 8.4) if real else 7.0
    cap_fs = rnd.uniform(9.0, 11.0) if real else 9.5
    cap_bold = real and rnd.random() < 0.55
    note_fs = rnd.uniform(6.0, 7.0) if real else 7.2
    note_lines = rnd.choice([2, 3]) if real else 1
    jpeg_q = rnd.randint(78, 92) if real else 92
    ramp = rnd.choice(RAMPS)
    legend_pos = rnd.choice(["right", "inside", "below"])
    if variant == "inside_r":
        legend_pos = "inside"
    has_caption = rnd.random() < 0.90
    has_north = rnd.random() < 0.80
    has_scalebar = rnd.random() < 0.85
    has_colorbar = rnd.random() < 0.70
    has_note = rnd.random() < 0.75

    if legend_pos == "right":
        axrect = [0.06, 0.12, 0.66, 0.76]
    elif legend_pos == "inside":
        axrect = [0.06, 0.12, 0.87, 0.76]
    else:
        axrect = [0.06, 0.20, 0.87, 0.66]

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
    ax = fig.add_axes(axrect)
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    mid_lat = 30.6
    ax.set_aspect(1.0 / math.cos(math.radians(mid_lat)))

    for name, rings in boundaries:
        v = values.get(name, 0.0)
        c = ramp[bin_index(v)]
        for ring in rings:
            ax.add_patch(Polygon(ring, closed=True, facecolor=c, edgecolor="#404040", linewidth=0.4))
    ax.set_xlim(97.3, 108.6); ax.set_ylim(26.0, 34.4)
    if real:  # 真实图件通常带经纬度刻度与度符号
        ax.set_xticks([98, 100, 102, 104, 106, 108])
        ax.set_xticklabels([f"{v}°" for v in [98, 100, 102, 104, 106, 108]],
                           fontsize=6.5, fontproperties=font)
        ax.set_yticks([26, 28, 30, 32, 34])
        ax.set_yticklabels([f"{v}°" for v in [26, 28, 30, 32, 34]],
                           fontsize=6.5, fontproperties=font)
    else:
        ax.set_xticks([]); ax.set_yticks([])

    handles = [Rectangle((0, 0), 1, 1, facecolor=ramp[i], edgecolor="#404040", linewidth=0.3)
               for i in range(6)]
    labels = [f"{BINS[i]}–{BINS[i+1]}" for i in range(6)]

    if legend_pos == "right":
        leg = ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.02, 0.5),
                        fontsize=leg_fs, frameon=True, title="人口（万人）",
                        prop=font, title_fontproperties=font, handlelength=1.4, handleheight=1.1)
    elif legend_pos == "inside":
        loc = "lower right" if variant == "inside_r" else "lower left"
        leg = ax.legend(handles, labels, loc=loc, fontsize=leg_fs, frameon=True,
                        framealpha=1.0, prop=font, handlelength=1.4, handleheight=1.1)
    else:
        leg = ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.05),
                        fontsize=leg_fs, frameon=True, ncol=3, prop=font,
                        handlelength=1.4, handleheight=1.1)

    items = []  # (class, artist_or_rect)
    items.append(("legend", leg))

    if has_caption:
        cap_font = HEI_B if cap_bold else font
        t = fig.text(0.5, 0.055, f"图 {idx + 1}\u2002\u2002四川省常住人口分级设色（合成样本）",
                     fontsize=cap_fs, ha="center", va="bottom", fontproperties=cap_font)
        items.append(("caption", t))
    if has_note:
        if note_lines == 1:
            note_txt = NOTE_TEXT
        else:
            step = (len(NOTE_TEXT) + note_lines - 1) // note_lines
            note_txt = "\n".join(NOTE_TEXT[i:i + step] for i in range(0, len(NOTE_TEXT), step))
        t = fig.text(0.06, 0.014, note_txt, fontsize=note_fs, ha="left", va="bottom",
                     fontproperties=font, wrap=False, linespacing=1.45)
        items.append(("note", t))
    if has_north:
        items.append(("north", draw_north_arrow(ax, 0.945, 0.905, 0.055, font=font)))
    if has_scalebar:
        km_per_deg = 111.32 * math.cos(math.radians(mid_lat))
        lon_span = 108.6 - 97.3
        if legend_pos == "inside":
            sb_x = 0.035 if variant == "inside_r" else 0.62
        else:
            sb_x = 0.035
        items.append(("scalebar", draw_scalebar(ax, sb_x, 0.060, lon_span, km_per_deg, 200, font=font)))
    if has_colorbar:
        items.append(("colorbar", draw_colorbar(ax, 0.795, 0.42, ramp, font=font)))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    anns, presence = [], {}
    for cls, artists in items:
        presence[cls] = True
        if not isinstance(artists, (list, tuple)):
            artists = [artists]
        exts = [a.get_window_extent(renderer) for a in artists]
        x0 = min(e.x0 for e in exts)
        x1 = max(e.x1 for e in exts)
        y0 = min(e.y0 for e in exts)
        y1 = max(e.y1 for e in exts)
        pad = 3.0
        x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
        x0, y0 = max(x0, 0.0), max(y0, 0.0)
        x1, y1 = min(x1, float(PX_W)), min(y1, float(PX_H))
        bbox = [round(x0, 1), round(PX_H - y1, 1), round(x1 - x0, 1), round(y1 - y0, 1)]
        if bbox[2] <= 0 or bbox[3] <= 0:
            continue
        anns.append({"category": cls, "bbox": bbox})

    img_rel = f"images/{split}_{idx:04d}.jpg"
    os.makedirs(os.path.join(data_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "meta"), exist_ok=True)
    # 图廓框（轴框）直出：W16 的框级闸门需要它。和六类同口径（像素、y 轴翻转）；
    # 取「外接覆盖」取整，四边正好落在图廓线像素上（已验证，见 make_frame_annots.py）
    e = ax.get_window_extent(renderer)
    fx0, fx1 = math.floor(e.x0), math.ceil(e.x1)
    fy0, fy1 = math.floor(PX_H - e.y1), math.ceil(PX_H - e.y0)
    frame_bbox = [fx0, fy0, fx1 - fx0 + 1, fy1 - fy0 + 1]
    fig.savefig(os.path.join(data_dir, img_rel), dpi=DPI, pil_kwargs={"quality": jpeg_q})
    plt.close(fig)

    meta = {
        "id": f"{split}_{idx:04d}",
        "file": img_rel,
        "width": PX_W, "height": PX_H,
        "split": split,
        "layout": {"legend_pos": "inside_r" if variant == "inside_r" else legend_pos,
                  "ramp": RAMPS.index(ramp), "style": style},
        "frame": frame_bbox,
        "presence": {cls: presence.get(cls, False) for cls in CLASSES},
        "instances": anns,
    }
    with open(os.path.join(data_dir, "meta", f"{split}_{idx:04d}.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    return meta


def write_coco(data_dir, split):
    """把 meta 汇总成 COCO 结构。"""
    metas = sorted(glob.glob(os.path.join(data_dir, "meta", f"{split}_*.json")))
    images, anns = [], []
    for mp in metas:
        m = json.load(open(mp, encoding="utf-8"))
        iid = int(m["id"].split("_")[-1]) + (100000 if split == "val" else 200000 if split == "test" else 0)
        images.append({"id": iid, "file_name": m["file"], "width": m["width"], "height": m["height"]})
        for inst in m["instances"]:
            x, y, w, h = inst["bbox"]
            anns.append({"id": len(anns) + 1, "image_id": iid,
                         "category_id": CLASSES.index(inst["category"]), "bbox": inst["bbox"],
                         "area": round(w * h, 1), "iscrowd": 0})
    coco = {
        "info": {"description": "map layout elements (synthetic)", "version": "1.0"},
        "images": images,
        "annotations": anns,
        "categories": [{"id": i, "name": c} for i, c in enumerate(CLASSES)],
    }
    os.makedirs(os.path.join(data_dir, "annotations"), exist_ok=True)
    with open(os.path.join(data_dir, "annotations", f"{split}.json"), "w", encoding="utf-8") as fh:
        json.dump(coco, fh, ensure_ascii=False)
    return len(images), len(anns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--variant", default="none")
    ap.add_argument("--style", default="base")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    boundaries = load_boundaries(os.path.join(root, "data", "raw", "四川省.geojson"))
    values = load_values(os.path.join(root, "data", "raw", "四川人口.csv"))

    metas = [render_one(args.start + i, args.split, args.seed, boundaries, values, args.out, args.variant, args.style)
             for i in range(args.n)]
    n_img, n_ann = write_coco(args.out, args.split)
    print(f"渲染 {len(metas)} 张 → {args.out}；{args.split}.json 汇总 {n_img} 图 / {n_ann} 框")


if __name__ == "__main__":
    main()
