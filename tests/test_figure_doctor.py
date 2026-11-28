"""figure_doctor 的四条单测。

前三条纯函数级（不做推理，毫秒级跑完），第四条是端到端，权重不在时自动跳过。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import figure_doctor as fd  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _res(dets, gate=True, p=0.98):
    return {"file": "x.png", "width": 1000, "height": 700, "infer_short_side": 400,
            "tiles": 2, "ocr_text": True,
            "page_gate": {"has_map": gate, "p_map": p, "thr": 0.25},
            "n_boxes": len(dets), "detections": dets}


def _d(cls, score=0.9, source=None):
    d = {"category": cls, "score": score, "bbox": [10.0, 20.0, 100.0, 30.0]}
    if source:
        d["source"] = source
    return d


def test_gate_blocks_chart_page():
    """闸门判非地图时：不通过，理由指向闸门，且不因为「有框」而放行。"""
    res = _res([_d("caption"), _d("note")], gate=False, p=0.03)
    v = fd.verdict(res)
    assert v["pass"] is False
    assert "闸门" in v["reason"]
    assert v["missing"] == []


def test_full_page_passes():
    """四类必需齐备 → 通过；缺可选类只进建议清单。"""
    res = _res([_d("legend"), _d("north"), _d("scalebar"), _d("caption"), _d("note")])
    v = fd.verdict(res)
    assert v["pass"] is True
    assert v["optional_missing"] == ["colorkey"]
    md = fd.report_md(res, v, __file__)
    assert "**通过**" in md and "建议补" in md


def test_missing_required_element_fails():
    """压掉比例尺 → 不通过，并点名缺的是比例尺。"""
    res = _res([_d("legend"), _d("north"), _d("caption")])
    v = fd.verdict(res)
    assert v["pass"] is False
    assert v["missing"] == ["scalebar"]
    assert "比例尺" in v["reason"]


def test_cite_line_and_no_cite_path():
    """引用行只在有出处时出现；关掉引用后报告里不留「参考：」。"""
    hit = {"repo": "map-layout-qc", "file": "map-layout-qc/docs/W15-拟真图件留出集.md",
           "section": "六、比例尺漏检", "score": 57.6}
    line = fd._cite_line(hit)
    assert line.startswith(" → 参考：map-layout-qc/docs/W15-拟真图件留出集.md §六、比例尺漏检")
    assert fd._cite_line(None) == ""
    res = _res([_d("legend"), _d("north"), _d("caption")])
    v = fd.verdict(res)
    assert "参考：" not in fd.report_md(res, v, __file__)
    assert "参考：" in fd.report_md(res, v, __file__, {"scalebar": hit})
    assert fd.cite(["scalebar"], enabled=False) == {}


@pytest.mark.skipif(not os.path.exists(os.path.join(HERE, "model_mix", "best.pt")),
                    reason="缺 model_mix/best.pt，跳过端到端")
def test_ocr_source_field():
    """端到端：图题 / 图注应标 source=ocr，块状要素标检测器。"""
    img = os.path.join(HERE, "data_fakereal", "images", "realpage_0100.png")
    if not os.path.exists(img):
        pytest.skip("缺 data_fakereal 样例页")
    res = fd.run_detect(img, os.path.join(HERE, "model_mix", "best.pt"), 2, 400, True)
    srcs = {d["category"]: d.get("source") for d in res["detections"]}
    assert srcs.get("caption") == "ocr"
    assert srcs.get("note") == "ocr"
    assert srcs.get("legend") is None
    assert fd.verdict(res)["pass"] is True
