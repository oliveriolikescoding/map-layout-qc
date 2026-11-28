"""拟真图件渲染器：用 GeoPandas/纯 matplotlib 出一批「不像合成数据」的图件。

目的不是好看，是给 `map-layout-qc` 当**换渲染器的留出集**：
`make_data.py` 用一套版式函数画地图，闸门和检测器学到的就是那套纹理；
这里换成真实制图工具常见的样子——灰细框、经纬度刻度、区县面填色、
居中/靠边的中文注记、图下图题与图注——再看闸门还认不认得。

标注仍由渲染器直出（`get_window_extent`），与 `make_data.py` 同口径。
"""
import argparse
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd
from matplotlib import font_manager
from matplotlib.patches import Patch, Polygon, Rectangle

import fontkit
from matplotlib import patheffects as pe

SRC = r"C:\Users\kitagawa\Documents\GIS专题\coord-transform\四川省.geojson"
FONT_SONG = "C:/Windows/Fonts/simsun.ttc"
FONT_HEI = "C:/Windows/Fonts/simhei.ttf"
CAPTIONS = ["图{n} 四川省各市州常住人口分布", "图{n} 四川省市州人口分级统计",
            "图{n} 四川省人口密度分区示意"]
NOTES = [
 "注：共21个市州，单位万人，按6档自然间断分级；数据来源：第七次全国人口普查；本图为示意性专题图。",
 "注：分级采用自然间断法，取值区间见图例；投影为地理坐标，1°经差约96 km；不作行政界线依据。",
 "注：色阶由浅到深表示人口规模递增；市州名称取简称，标注点位于面要素内部。",
]

# 四川 21 个市州的常住人口量级（万人，量级参考七普，含轻微随机扰动）
BASE = {
 "成都": 2094, "南充": 561, "达州": 487, "绵阳": 487, "凉山州": 482, "宜宾": 460,
 "泸州": 425, "德阳": 346, "广安": 325, "乐山": 316, "遂宁": 281, "内江": 291,
 "眉山": 296, "巴中": 271, "自贡": 248, "广元": 231, "资阳": 231, "雅安": 143,
 "攀枝花": 121, "甘孜州": 110, "阿坝州": 82,
}


def setup_font(kind, size):
    """kind = "song" | "hei"。宋体必须走 fontkit.ensure_simsun()，
    否则 simsun.ttc 的内嵌点阵表会让 ≥9.5 pt 的中文不渲染（图题整行丢字）。"""
    if kind == "song":
        fontkit.ensure_simsun()
        plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
    else:
        font_manager.fontManager.addfont(FONT_HEI)
        plt.rcParams["font.family"] = ["Times New Roman", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = size


def bbox_px(fig, artist, H):
    bb = artist.get_window_extent(renderer=fig.canvas.get_renderer())
    x0, y0, x1, y1 = bb.x0, bb.y0, bb.x1, bb.y1
    return [round(x0, 1), round(H - y1, 1), round(x1 - x0, 1), round(y1 - y0, 1)]


def union_px(fig, artists, H):
    xs0, ys0, xs1, ys1 = [], [], [], []
    for a in artists:
        b = bbox_px(fig, a, H)
        xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[0] + b[2]); ys1.append(b[1] + b[3])
    x0, y0 = min(xs0), min(ys0)
    return [round(x0, 1), round(y0, 1), round(max(xs1) - x0, 1), round(max(ys1) - y0, 1)]


def add_scalebar(ax, lon0, lat0, km_total=200, segs=4, height_deg=0.22, back=True):
    """黑白分段比例尺，按中心纬度换算经度跨度。

    `back=True` 在尺底下垫一块白底：制图工具的空间要素底衬（scalebar background）。
    否则黑白分段落在深色面（深棕 / 深蓝）上，黑段消失、只剩白段，检测器整条拒绝。"""
    km_per_deg = 96.0
    span = km_total / km_per_deg
    step = span / segs
    arts = []
    if back:
        pad = 0.09
        bg = Rectangle((lon0 - pad, lat0 - pad * 0.6), span + pad * 2,
                       height_deg + pad * 2.1, facecolor="white", edgecolor="none",
                       zorder=7.5)
        ax.add_patch(bg)
        arts.append(bg)
    for i in range(segs):
        r = Rectangle((lon0 + i * step, lat0), step, height_deg,
                      facecolor="black" if i % 2 == 0 else "white",
                      edgecolor="black", lw=0.6, zorder=8)
        ax.add_patch(r)
        arts.append(r)
    for frac, txt, ha in ((0, "0", "center"), (0.5, str(int(km_total / 2)), "center"),
                          (1, str(km_total), "center")):
        arts.append(ax.text(lon0 + span * frac, lat0 + height_deg + 0.05, txt,
                            ha=ha, va="bottom", fontsize=6.0, zorder=9))
    arts.append(ax.text(lon0 + span + 0.06, lat0 + height_deg * 0.5, "km",
                        ha="left", va="center", fontsize=6.0, zorder=9))
    return arts


def add_north(ax, lon, lat, size_deg=0.45):
    """三角形指北针 + N 字，贴图廓内右上。"""
    w = size_deg * 0.55
    tri = Polygon([(lon, lat + size_deg), (lon - w, lat), (lon + w, lat)],
                  closed=True, facecolor="black", edgecolor="black", lw=0.5, zorder=6)
    ax.add_patch(tri)
    t = ax.text(lon, lat + size_deg + 0.06, "N", ha="center", va="bottom",
                fontsize=7.5, zorder=6)
    return [tri, t]


def _rel_lum(rgb):
    """WCAG 相对亮度，用来算对比度而不是拍一个灰度阈值。"""
    def ch(c):
        c = min(max(c, 0.0), 1.0)
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])


def ink_for(rgb):
    """深底给白字、浅底给深字，选对比度更大的那只；再加反向描边兜住中间调。
    （之前用 0.62 灰度阈值，把浅橙底也判成深底，白字印在浅底上等于没字。）"""
    lum = _rel_lum(rgb)
    contrast_white = 1.05 / (lum + 0.05)
    contrast_black = (lum + 0.05) / 0.05
    if contrast_white >= contrast_black:
        return "white", "0.15"
    return "0.12", "white"


def short_name(full):
    """只剥后缀，不能整串 replace("州","")，否则「达州市」会变成「达市」。"""
    for suf in ("藏族羌族自治州", "藏族自治州", "彝族自治州", "自治州", "市", "州"):
        if full.endswith(suf):
            return full[: -len(suf)]
    return full


LAST_AX = None


def render(seed, out_dir):
    rng = random.Random(seed)
    np.random.seed(seed)
    setup_font(rng.choice(["song", "hei"]), rng.uniform(7.5, 10))

    gdf = gpd.read_file(SRC)

    def base_pop(full_name):
        for key, v in BASE.items():
            if full_name.startswith(key[:2]):
                return v
        return 200

    gdf["val"] = [round(base_pop(n) * rng.uniform(0.92, 1.08), 0) for n in gdf["name"]]

    n_class = rng.choice([5, 6])
    qs = np.unique(np.quantile(gdf["val"], np.linspace(0, 1, n_class + 1)))
    qs[0] -= 1
    gdf["cls"] = np.clip(np.searchsorted(qs, gdf["val"]) - 1, 0, n_class - 1)
    cmap = plt.get_cmap(rng.choice(["YlOrRd", "Oranges", "YlGnBu"]))
    colors = [cmap(v) for v in np.linspace(0.12, 0.95, n_class)]

    fig = plt.figure(figsize=(rng.uniform(11.6, 13.2), rng.uniform(8.0, 9.0)), dpi=200)
    ax = fig.add_axes([0.055, 0.155, 0.665, 0.70])
    for c, col in enumerate(colors):
        gdf[gdf["cls"] == c].plot(ax=ax, facecolor=col, edgecolor="white", lw=0.6, zorder=2)
    gdf.boundary.plot(ax=ax, color="0.35", lw=0.8, zorder=3)

    ax.set_xlim(*[gdf.total_bounds[0], gdf.total_bounds[2]])
    ax.set_ylim(*[gdf.total_bounds[1], gdf.total_bounds[3]])
    ax.set_aspect("equal")
    for s in ax.spines.values():          # 真实制图工具的灰细框
        s.set_color("0.42"); s.set_linewidth(0.8)

    xt = np.arange(98, 109, 2); yt = np.arange(26, 35, 2)
    ax.set_xticks(xt); ax.set_yticks(yt)
    ax.set_xticklabels([f"{t}\u00b0" for t in xt], fontsize=6.5)
    ax.set_yticklabels([f"{t}\u00b0" for t in yt], fontsize=6.5)
    ax.tick_params(direction="in", length=3.5, width=0.7, colors="0.25")

    for _, row in gdf.iterrows():
        p = row.geometry.representative_point()
        ink, halo = ink_for(colors[int(row["cls"])])
        ax.text(p.x, p.y, short_name(row["name"]), ha="center", va="center",
                fontsize=rng.uniform(6.0, 8.0), color=ink, zorder=4,
                path_effects=[pe.withStroke(linewidth=0.9, foreground=halo)])

    handles = [Patch(facecolor=colors[i], edgecolor="0.4", lw=0.4,
                     label=f"{int(qs[i])}–{int(qs[i + 1])}") for i in range(n_class)]
    inside = rng.random() < 0.5
    if inside:
        leg = ax.legend(handles=handles, title="常住人口（万人）", loc="lower right",
                        bbox_to_anchor=(0.985, 0.02), fontsize=6.2, title_fontsize=6.6,
                        frameon=True, edgecolor="0.4", borderpad=0.5, labelspacing=0.6)
    else:
        leg = fig.legend(handles=handles, title="常住人口（万人）", loc="upper left",
                         bbox_to_anchor=(0.735, 0.78), fontsize=6.4, title_fontsize=6.8,
                         frameon=True, edgecolor="0.4", borderpad=0.6, labelspacing=0.7)
    for t in leg.get_texts():
        t.set_color("0.15")

    # 比例尺位置：不能压在图内左下图例上，也不能落在深色面里（黑白分段在深蓝/深棕底上等于消失）。
    # 做法：先画一版，用画布像素量两个候选角落的底子亮度，挑更浅的那个。
    km_total = rng.choice([100, 200])
    span = km_total / 96.0
    h_deg = 0.22
    lat_sb = 26.05 + 0.3
    # 图例已挪到图内右下，比例尺固定走左下：窄尺（100 km）在右下位置实测必漏。
    cand = [97.35 + 0.5]
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    light = []
    for lon in cand:
        x0, y0 = ax.transData.transform((lon, lat_sb))
        x1, y1 = ax.transData.transform((lon + span, lat_sb + h_deg * 2.2))
        px0, px1 = sorted((int(x0), int(x1))); py0, py1 = sorted((int(y0), int(y1)))
        sub = rgba[max(0, py0):py1, max(0, px0):px1, :3].mean() if px1 > px0 and py1 > py0 else 0
        light.append(float(sub))
    sb_lon = cand[int(np.argmax(light))]
    sb = add_scalebar(ax, lon0=sb_lon, lat0=lat_sb, km_total=km_total, segs=4)
    na = add_north(ax, lon=108.05, lat=33.05, size_deg=rng.uniform(0.35, 0.55))

    cap = fig.text(0.39, 0.075, rng.choice(CAPTIONS).format(n=rng.randint(1, 9)),
                   ha="center", va="center", fontsize=11.5)
    note = fig.text(0.055, 0.028, rng.choice(NOTES), ha="left", va="center", fontsize=7.6)

    fig.canvas.draw()
    W, H = fig.canvas.get_width_height()
    dets = [
        ("caption", bbox_px(fig, cap, H)),
        ("legend", bbox_px(fig, leg, H)),
        ("scalebar", union_px(fig, sb, H)),
        ("north", union_px(fig, na, H)),
        ("note", bbox_px(fig, note, H)),
    ]

    global LAST_AX
    LAST_AX = ax

    e = ax.get_window_extent(fig.canvas.get_renderer())
    fx0, fx1 = math.floor(e.x0), math.ceil(e.x1)
    fy0, fy1 = math.floor(H - e.y1), math.ceil(H - e.y0)
    frame = [fx0, fy0, fx1 - fx0 + 1, fy1 - fy0 + 1]

    name = f"realpage_{seed:04d}"
    out = Path(out_dir) / "images"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    return name, W, H, dets, {"n_class": n_class, "legend_inside": bool(inside), "frame": frame}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", default="data_fakereal")
    args = ap.parse_args()

    meta, ann = [], {"images": [], "annotations": [], "categories": []}
    cats = ["caption", "legend", "scalebar", "north", "note"]
    ann["categories"] = [{"id": i + 1, "name": c} for i, c in enumerate(cats)]
    aid = 1
    for i in range(args.n):
        name, W, H, dets, info = render(args.seed + i, args.out)
        ann["images"].append({"id": i + 1, "file_name": f"{name}.png", "width": W, "height": H})
        for cat, b in dets:
            ann["annotations"].append({"id": aid, "image_id": i + 1, "category_id": cats.index(cat) + 1,
                                       "bbox": [b[0], b[1], b[2], b[3]], "area": b[2] * b[3]})
            aid += 1
        meta.append({"image": name, "size": [W, H], **info})
        if (i + 1) % 5 == 0:
            print(f"{i + 1}/{args.n}", flush=True)

    Path(args.out, "annotations").mkdir(parents=True, exist_ok=True)
    json.dump(ann, open(Path(args.out, "annotations", "test.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(meta, open(Path(args.out, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("->", args.out, f"{len(ann['images'])} 图 / {len(ann['annotations'])} 框")


if __name__ == "__main__":
    main()


