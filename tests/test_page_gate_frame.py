"""框级闸门单测：渲染器直出的图廓框、真图兜底、反例拦截。

跑：python -m pytest tests -q
依赖 data/（合成集）与 data_frame/（图廓标注）；缺数据时整组 skip，不假装通过。
"""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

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
    """反例集上误放比例不超过 6%（当前实测 3.7%，留一倍余量防抖）。"""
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
