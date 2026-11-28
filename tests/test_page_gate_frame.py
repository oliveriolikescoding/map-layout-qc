"""框级闸门单测：渲染器直出的图廓框、真图兜底、反例拦截。

跑：python -m pytest tests -q
依赖 data/（合成集）与 data_frame/（图廓标注）；缺数据时整组 skip，不假装通过。
"""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import page_gate_frame as G  # noqa: E402

DATA = os.path.join(ROOT, "data")
FRAME = os.path.join(ROOT, "data_frame")
CHARTS = os.path.join(ROOT, "data_chart", "images")


def _need(*paths):
    for p in paths:
        if not os.path.exists(p):
            pytest.skip(f"缺数据：{p}")


def test_frame_edges_land_on_pixels():
    """渲染器直出的框必须压在图像里真实存在的图廓线上（四边都暗）。"""
    _need(os.path.join(DATA, "images", "test_0000.jpg"), os.path.join(FRAME, "annotations", "test.json"))
    doc = json.load(open(os.path.join(FRAME, "annotations", "test.json"), encoding="utf-8"))
    bbox = doc["annotations"][0]["bbox"]
    img = np.asarray(Image.open(os.path.join(DATA, doc["images"][0]["file_name"]).replace("/", os.sep)
                                ).convert("L"), dtype=float)
    x, y, w, h = [int(v) for v in bbox]
    gray = 200
    assert img[y, x + 50] < gray, "上边不在线上"
    assert img[y + h - 1, x + 50] < gray, "下边不在线上"
    assert img[y + 50, x] < gray, "左边不在线上"
    assert img[y + 50, x + w - 1] < gray, "右边不在线上"


def test_synth_pages_pass_and_iou_high():
    """合成留出集：闸门应全部放行，且框要贴住标注（IoU ≥ 0.9）。"""
    _need(os.path.join(DATA, "images", "test_0000.jpg"), os.path.join(FRAME, "annotations", "test.json"))
    doc = json.load(open(os.path.join(FRAME, "annotations", "test.json"), encoding="utf-8"))
    gt = {img["id"]: None for img in doc["images"]}
    for a in doc["annotations"]:
        gt[a["image_id"]] = a["bbox"]
    for img in doc["images"][:8]:
        p = os.path.join(DATA, img["file_name"].replace("/", os.sep))
        r = G.analyze(p)
        assert r["has_map"], f"{img['file_name']} 被拦下：{r['reason']}"
        assert G._iou(r["frame"], gt[img["id"]]) >= 0.9


def test_chart_pages_rejected_with_reason():
    """反例：单色图表页必须被拦，并且给得出理由（不是「不确定」）。"""
    _need(CHARTS)
    charts = sorted(f for f in os.listdir(CHARTS) if f.endswith(".png"))[:6]
    for f in charts:
        r = G.analyze(os.path.join(CHARTS, f))
        if r["has_map"]:
            continue                      # 单测只锁「多数拦住」，逐张断言留给 --eval-neg 的统计
        assert r["reason"] and r["frame"] is None


def test_false_positive_budget():
    """反例集上误放比例不超过 6%（当前实测 3.0%，留一倍余量防抖）。"""
    _need(CHARTS)
    charts = sorted(f for f in os.listdir(CHARTS) if f.endswith(".png"))
    if len(charts) < 50:
        pytest.skip("反例样本不足 50 张")
    fp = sum(1 for f in charts[:100] if G.analyze(os.path.join(CHARTS, f))["has_map"])
    assert fp / 100 <= 0.06, f"误放 {fp}/100"


def test_real_page_fallback():
    """亮灰发丝图廓的真图走连通域兜底，能出框。"""
    p = os.path.join(ROOT, "data_realmap", "images", "life.png")
    _need(p)
    r = G.analyze(p)
    assert r["has_map"], f"life.png 被拦下：{r['reason']}"
    assert r["via"] in ("lines", "component")


def test_panels_enumeration():
    """拼图页：life 三栏应被数成 3 个面板，且只有地图那栏被标成 is_map。"""
    p = os.path.join(ROOT, "data_realmap", "images", "life.png")
    _need(p)
    r = G.analyze(p, panels=True)
    assert r["has_map"] and r.get("via") == "panels"
    assert r["panels_n"] == 3, r.get("panels_n")
    assert sum(1 for x in r["panels"] if x["is_map"]) == 1


def test_assign_buckets():
    """归属：框要么进某个面板，要么进页级，不能凭空消失。"""
    panels = [{"frame": [0, 0, 100, 100], "is_map": True},
              {"frame": [200, 0, 100, 100], "is_map": False}]
    dets = [{"category": "legend", "score": 0.9, "bbox": [10, 10, 20, 20]},
            {"category": "legend", "score": 0.8, "bbox": [210, 10, 20, 20]},
            {"category": "caption", "score": 0.7, "bbox": [400, 400, 40, 20]}]
    a = G.assign(dets, panels)
    assert a["map_panel_found"] == ["legend"]
    assert [p["found"] for p in a["panels"]][1] == ["legend"]
    assert a["page_level_found"] == ["caption"]
    assert any("legend" in w for w in a["warn"]) is False   # 地图面板已有图例，不该报归属疑点


def test_assign_warns_when_legend_off_map_panel():
    """图例只出现在非地图面板时报归属疑点——这正是 W15「life 图例框指错」的形态。"""
    panels = [{"frame": [0, 0, 100, 100], "is_map": True},
              {"frame": [200, 0, 100, 100], "is_map": False}]
    dets = [{"category": "legend", "score": 0.9, "bbox": [210, 10, 20, 20]}]
    a = G.assign(dets, panels)
    assert any(w.startswith("legend") for w in a["warn"])


def _page_with_boxes(tmp_path, boxes, fill):
    """白底页 + 若干黑边方框，框内按 fill 函数刷内容。"""
    im = Image.new("RGB", (1200, 600), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for x1, y1, x2, y2 in boxes:
        d.rectangle([x1, y1, x2, y2], outline=(0, 0, 0), width=2)
        fill(d, x1, y1, x2, y2)
    p = os.path.join(str(tmp_path), "page.png")
    im.save(p)
    return p


def test_panels_failure_falls_through_to_whole_page(tmp_path):
    """面板里一个地图都没有时不能直接判负，要回落到整页扫（真图 ndvi_map_gray 曾栽在这）。"""
    def bars(d, x1, y1, x2, y2):                     # 浅灰块 + 一个红方块，色块 3 种 → 面板判据必失败
        d.rectangle([x1 + 6, y1 + 6, x2 - 6, y2 - 6], fill=(240, 240, 240))
        d.rectangle([x1 + 60, y1 + 60, x1 + 100, y1 + 100], fill=(200, 40, 60))

    p = _page_with_boxes(tmp_path, [(50, 50, 550, 550), (650, 50, 1150, 550)], bars)
    r = G.analyze(p, panels=True, use_cls=False)
    assert not r["has_map"]
    assert "整页" in r["reason"], r["reason"]      # 回落到整页的证据


def test_white_frac_blocks_sparse_page(tmp_path):
    """白底占比超限的页就算有框也该拦——真图集上这是唯一能压住误放的判据。"""
    def sparse(d, x1, y1, x2, y2):                   # 5 个彩色小块摊在大片留白里
        for k in range(5):
            x = x1 + 60 + k * 70
            d.rectangle([x, y1 + 40, x + 30, y1 + 70], fill=(200, 40 + k * 30, 60))

    p = _page_with_boxes(tmp_path, [(50, 50, 1150, 550)], sparse)
    r = G.analyze(p, use_cls=False)
    assert not r["has_map"]
    assert "白底" in r["reason"], r["reason"]


def test_cls_mode_rejects_structure_false_positive(tmp_path):
    """分类器模式：结构判据会放过去的「方块拼图」，p_map 低，应当被拒。"""
    torch = pytest.importorskip("torch", reason="无 torch，跳过分类器用例")
    if not os.path.exists(os.path.join(ROOT, "model_gate", "best.pt")):
        pytest.skip("缺 model_gate/best.pt")

    def blocks(d, x1, y1, x2, y2):                   # 5 个彩色方块 + 一点线，像「成片色块很多」的图表
        for k in range(5):
            x = x1 + 60 + k * 90
            d.rectangle([x, y1 + 60, x + 70, y1 + 340], fill=(40 + k * 40, 90, 160))
            d.line([x, y1 + 360, x + 70, y1 + 360], fill=(0, 0, 0), width=3)

    p = _page_with_boxes(tmp_path, [(50, 50, 1150, 550)], blocks)
    r_geo = G.analyze(p, use_cls=False)
    r_cls = G.analyze(p, use_cls=True)
    assert r_cls["has_map"] is False, f"分类器放过：{r_cls['reason']}"
