"""真图页收集 + 图廓框复核工单（W16 A 轨第一条）。

本地能拿到的「真图」只有各仓 docs / 示例里的成品图。这里做三件事：

1. 按清单把成品图收进 `data_realpages/images/`（重命名带来源前缀，按 sha1 去重）；
2. 跑框级闸门，分出「地图页 / 图表页」，两套都留——W15 的真图负样本只有 7 张本机图表页，
   这里是另外 10 张，且都出自自己的流水线；
3. 给地图页出**复核工单** `build/frame_manual.json`（框是闸门提的，`gt` 留空等人核），
   并把红框画到缩略图上，一张一张翻，10 分钟能核完。

    python realpages.py collect     # 收集 + 闸门分类 + 工单 + 缩略图
    python realpages.py review      # 只看工单统计
"""
import argparse
import hashlib
import json
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw

import page_gate_frame as G

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                     # GIS专题
OUT = os.path.join(HERE, "data_realpages")
BUILD = os.path.join(HERE, "build")
REVIEW = os.path.join(BUILD, "frame_review")

# 清单：相对 GIS专题 的路径 + 类别 + 一句来源说明（类别是人工判断，不是闸门判的）
MANIFEST = [
    ("metro-coverage-analysis/coverage_map.png", "map", "地铁覆盖图，成品"),
    ("metro-coverage-analysis/docs/对照-改版前.png", "map", "同图改版前，做对照"),
    ("coord-transform/cities_map.png", "map", "城市点位置图"),
    ("dem-30m-pack/sample/dem_hillshade.png", "map", "30m DEM 晕渲"),
    ("dem-30m-pack/sample/cover.png", "map", "DEM 数据包封面图"),
    ("gis-interactive-map/docs/shot_1_overview.png", "map", "交互地图截图-全览"),
    ("gis-interactive-map/docs/shot_2_layers.png", "map", "交互地图截图-图层"),
    ("gis-interactive-map/docs/shot_3_popup.png", "map", "交互地图截图-弹窗"),
    ("life-circle-accessibility/life_circle_layout.png", "map", "生活圈版式图"),
    ("ndvi-chengdu/ndvi_layout.png", "map", "NDVI 版式图"),
    ("ndvi-chengdu/ndvi_map_gray.png", "map", "NDVI 灰度版"),
    ("sichuan-population-map/四川人口图3.png", "map", "四川人口第三版"),
    ("spatial-price-model/docs/fig_residual_map.png", "map", "房价残差分布图"),
    ("地形海报工具包/示例输出/输出_山的影子.png", "poster", "地形海报-山的影子（非标准制图）"),
    ("地形海报工具包/示例输出/输出_山河岩彩.png", "poster", "地形海报-山河岩彩（非标准制图）"),
    ("batch-ndvi/examples/out/batch_summary.png", "chart", "批处理汇总图"),
    ("geo-etl-pipeline/docs/fig_district_density.png", "map", "成都区县设施密度分级图（文件名像图表，其实是地图）"),
    ("life-circle-accessibility/docs/灰度检查.png", "map", "灰度检查页：整页就是灰度图面，无图廓"),
    ("geo-etl-pipeline/docs/fig_gap_rank.png", "chart", "缺口排名"),
    ("landuse-cnn/docs/fig_baseline_vs_cnn.png", "chart", "基线 vs CNN 对比"),
    ("landuse-cnn/docs/fig_confusion.png", "chart", "混淆矩阵"),
    ("landuse-cnn/docs/fig_gradcam.png", "chart", "Grad-CAM 热区"),
    ("landuse-cnn/docs/fig_samples.png", "chart", "样本拼图"),
    ("spatial-price-model/docs/fig_cv_gap.png", "chart", "交叉验证缺口"),
    ("spatial-price-model/docs/fig_feature_importance.png", "chart", "特征重要度"),
    ("metro-coverage-analysis/docs/字体对比-选型.png", "chart", "字体选型对照页"),
]


# 已人工判过的页：file → (状态, 说明)，collect 重跑不会冲掉
PRESET = {
    "metro-coverage-analysis__docs__对照-改版前.png":
        ("已核-误框", "满版地图、页面本无图廓，闸门框住了中间那块标注文字；gt 记 None，不进 IoU"),
    "dem-30m-pack__sample__cover.png": ("已核-通过", "四边压线（2026-11-28 人工看图确认）"),
    "life-circle-accessibility__life_circle_layout.png":
        ("已核-通过", "人工看图确认，某一边目测差 1 px（±1 在容差内，见 check_frames.py 的边偏移测量）"),
    "ndvi-chengdu__ndvi_layout.png": ("已核-通过", "四边压线（2026-11-28 人工看图确认）"),
    "ndvi-chengdu__ndvi_map_gray.png": ("已核-通过", "四边压线（2026-11-28 人工看图确认）"),
}


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def existing_hashes():
    """已经收在 data_realmap 里的三张真图，用来去重。"""
    h = {}
    d = os.path.join(HERE, "data_realmap", "images")
    if os.path.isdir(d):
        for f in os.listdir(d):
            h[sha1(os.path.join(d, f))] = f
    return h


def collect():
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    os.makedirs(REVIEW, exist_ok=True)
    dup = existing_hashes()
    rows = []
    for rel, kind, note in MANIFEST:
        src = os.path.join(ROOT, rel)
        if not os.path.exists(src):
            rows.append({"src": rel, "kind": kind, "status": "缺失", "note": note})
            continue
        h = sha1(src)
        if h in dup:
            rows.append({"src": rel, "kind": kind, "status": f"重复（= {dup[h]}）", "note": note})
            continue
        name = rel.replace("/", "__").replace("\\", "__").replace(".png", ".png")
        dst = os.path.join(OUT, "images", name)
        shutil.copy2(src, dst)
        rec = G.analyze(dst, panels=True)
        rows.append({"src": rel, "file": name, "kind": kind, "note": note,
                     "has_map": rec["has_map"], "frame": rec["frame"], "via": rec.get("via"),
                     "reason": rec["reason"], "panels_n": rec.get("panels_n"),
                     "colors": rec.get("colors"), "edge_strength": rec.get("edge_strength"),
                     "axis_density": rec.get("axis_density"), "area_ratio": rec.get("area_ratio"),
                     "size": rec.get("size")})
        dup[h] = name

    with open(os.path.join(BUILD, "realpages.json"), "w", encoding="utf-8") as fh:
        json.dump({"n": len(rows), "rows": rows}, fh, ensure_ascii=False, indent=1)

    maps = [r for r in rows if r.get("file") and r["has_map"] and r["kind"] in ("map", "poster")]
    manual = []
    for r in maps:
        w, h = r["size"]
        full = (r["frame"][2] * r["frame"][3]) / (w * h) >= 0.98
        status, note = PRESET.get(r["file"], ("无图廓" if full else "待核", ""))
        manual.append({"file": r["file"], "src": r["src"], "kind": r["kind"],
                       "proposed_frame": None if (full and status == "无图廓") else r["frame"],
                       "gt": None, "status": status,
                       "note": note or ("整页铺满、没有图廓（满版图），不算漏检也不算命中" if full else "")})
    with open(os.path.join(BUILD, "frame_manual.json"), "w", encoding="utf-8") as fh:
        json.dump({"n": len(manual), "note": "gt 留空，逐张核完填 [x,y,w,h]；改过的把 status 改成 edited；"
                                             "无图廓的满版图不进 IoU 统计",
                   "pages": manual}, fh, ensure_ascii=False, indent=1)

    for r in maps:
        if not any(m["file"] == r["file"] and m["status"] == "无图廓" for m in manual):
            overlay(os.path.join(OUT, "images", r["file"]), r["frame"], r["file"])

    print_tally(rows)
    print(f"→ build/realpages.json / build/frame_manual.json / build/frame_review/*.png")


def overlay(path, frame, name, width=760):
    """缩略图 + 红框，供人工核对坐标。"""
    im = Image.open(path).convert("RGB")
    w0, h0 = im.size
    im = im.resize((width, int(round(h0 * width / w0))))
    d = ImageDraw.Draw(im)
    s = im.size[0] / w0
    x, y, w, h = [v * s for v in frame]
    d.rectangle([x, y, x + w, y + h], outline=(230, 0, 0), width=3)
    d.text((6, 6), f"{name}  frame={frame}", fill=(200, 0, 0))
    im.save(os.path.join(REVIEW, os.path.splitext(name)[0] + ".png"))


def print_tally(rows):
    by = {}
    for r in rows:
        if not r.get("file"):
            by.setdefault("未收", []).append(r["src"])
            continue
        key = (r["kind"], bool(r["has_map"]))
        by.setdefault(key, []).append(r["file"])
    print(f"清单 {len(rows)} 条")
    for k in sorted(by, key=lambda t: str(t)):
        if k == "未收":
            print(f"  未收 {len(by[k])}：{by[k]}")
            continue
        kind, has_map = k
        print(f"  {kind:6} 闸门{'放行' if has_map else '拦下'}: {len(by[k])}")


def review():
    p = os.path.join(BUILD, "frame_manual.json")
    if not os.path.exists(p):
        raise SystemExit("还没有工单，先跑 python realpages.py collect")
    d = json.load(open(p, encoding="utf-8"))
    done = [x for x in d["pages"] if x["status"] != "待核"]
    print(f"工单 {d['n']} 张，已核 {len(done)} 张")
    for x in d["pages"]:
        print(f"  [{x['status']}] {x['file']}  框={x['proposed_frame']}  gt={x['gt']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "review"])
    args = ap.parse_args()
    collect() if args.cmd == "collect" else review()


if __name__ == "__main__":
    main()
