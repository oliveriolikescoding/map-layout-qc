"""框级闸门（几何版）：判整页是不是地图版面，并把「图廓框」按像素框出来。

和分类器版 `page_gate_cls.py` 的分工：
    分类器版只给 p_map，说不清为什么；这一版给图廓框 + 三条可解释的拒绝理由
    （框内贯穿横线过多 / 框内色过单 / 面积占比不够），可以直接被检测器当裁窗用。

口径（与 `make_frame_annots.py` 的标注一致）：
    图廓框 = 主图幅轴框，含图内家具，不含图题图注；拼图页每个面板各一框。
    输出像素 bbox [x, y, w, h]，原点左上（y 向下）。

    python page_gate_frame.py --image data/images/test_0000.jpg
    python page_gate_frame.py --image ... --panels      # 拼图页要多面板
    python page_gate_frame.py --eval                    # 跑留出集，写 build/gate_frame.json
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

from page_gate import _pos

HERE = os.path.dirname(os.path.abspath(__file__))


def _rect_candidates(dark, W, H, thr_row=0.30, thr_col=0.25):
    """从暗像素的覆盖率里配出闭合矩形，按面积从小到大返回。

    覆盖率阈值不能太高：拼图页里单个面板常常只占页宽的 30–45%，
    阈值提到 0.38 时真图 `life.png` 的 (a) 面板直接漏掉（W15 遗留样本之一）。
    """
    row_cov = dark.mean(axis=1)
    col_cov = dark.mean(axis=0)
    hpos = _pos(row_cov, thr_row)
    vpos = _pos(col_cov, thr_col)

    rects = []
    for i in range(len(hpos)):
        for j in range(i + 1, len(hpos)):
            y1, y2 = hpos[i], hpos[j]
            if y2 - y1 < 0.18 * H:
                continue
            for a in range(len(vpos)):
                for b in range(a + 1, len(vpos)):
                    x1, x2 = vpos[a], vpos[b]
                    if x2 - x1 < 0.22 * W:
                        continue
                    rects.append([x1, y1, x2, y2])
    # 去掉互相套着的：内框面积不到外框 60% 且中心重合的视为同一张图的内饰
    rects.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    keep = []
    for r in rects:
        ar = (r[2] - r[0]) * (r[3] - r[1])
        nested = False
        for k in keep:
            ak = (k[2] - k[0]) * (k[3] - k[1])
            if ar < 0.60 * ak or (r[0] >= k[0] - 6 and r[1] >= k[1] - 6
                                  and r[2] <= k[2] + 6 and r[3] <= k[3] + 6):
                nested = True
                break
        if not nested:
            keep.append(r)
    return keep


def _edge_cover(dark, x1, y1, x2, y2):
    """四条边上有多少比例的像素是暗的（线断没断）。"""
    H, W = dark.shape
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(W - 1, int(x2)), min(H - 1, int(y2))
    top = dark[y1, x1:x2 + 1].mean()
    bot = dark[y2, x1:x2 + 1].mean()
    lft = dark[y1:y2 + 1, x1].mean()
    rgt = dark[y1:y2 + 1, x2].mean()
    return [round(float(top), 3), round(float(bot), 3), round(float(lft), 3), round(float(rgt), 3)]


def _inner_stats(img, dark, x1, y1, x2, y2):
    """框内三件事：贯穿横线密度（图表轴线）、有效色数（≥1% 面积的颜色块）、边缘强度。

    色数用 8×8×8 的粗量化后按覆盖率算，地图是几块大面积分色（≥4 块），
    折线 / 散点 / 单色柱图通常只有 1–2 块；边缘强度区分「整块色 + 大量多边形边界」
    与「白底上几根细线」。
    """
    x1i, y1i, x2i, y2i = int(x1) + 4, int(y1) + 4, int(x2) - 4, int(y2) - 4
    inner = dark[max(y1i, 0):max(y2i, 1), max(x1i, 0):max(x2i, 1)]
    fw = x2 - x1
    if inner.size == 0:
        return 1.0, 0, 0.0
    rows_long = 0
    for r in inner:
        # 一行里最长连续暗段超过框宽 55% → 当作贯穿线（坐标轴 / 柱状图基线 / 表格分隔）
        m = np.r_[0, r.astype(np.int8), 0]
        idx = np.flatnonzero(np.diff(m) != 0)
        if idx.size and (idx[1::2] - idx[::2]).max(initial=0) >= max(10, int(0.55 * fw)):
            rows_long += 1
    axis_density = rows_long / inner.shape[0]

    crop = img.crop((x1i, y1i, x2i, y2i))
    a = np.asarray(crop, dtype=np.float32)
    q = (a // 32).astype(np.int32)
    key = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    share = np.bincount(key.ravel()) / key.size
    n_colors = int((share >= 0.01).sum())

    g = a.mean(axis=2)
    edge = float((np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()) / 2)
    return float(axis_density), n_colors, round(edge, 2)


def _white_frac(img, x1, y1, x2, y2, thr=250):
    """框内白底占比。真图统计出来的唯一强判据：图表的框里大半是留白，
    地图的框里几乎不留白（真图 12 张最大 0.494，图表 8/11 在 0.38 以上）。"""
    g = np.asarray(img.convert("L"))
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(g.shape[1] - 1, int(x2)), min(g.shape[0] - 1, int(y2))
    sub = g[y1:y2 + 1, x1:x2 + 1]
    if sub.size == 0:
        return 1.0
    return float((sub >= thr).mean())


def _component_frame(img, min_area=0.08, thr=250):
    """兜底：亮灰图廓（发丝线，灰度 235–250）过不了暗像素阈值时，改用连通域外接框。

    真图 `life.png` 的 (a) 面板图廓是 249 的浅灰细线，按「暗像素 < 200」的覆盖率找完全漏掉；
    但它仍然是「页面里最大的非白连通块」，外接框就等于图廓（外溢最多几个像素，IoU 仍 > 0.97）。
    """
    from scipy import ndimage
    a = np.asarray(img.convert("L"))
    mask = a < thr
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return None
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    ys, xs = np.where(lab == k)
    x, y = int(xs.min()), int(ys.min())
    w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
    if w * h / (a.shape[1] * a.shape[0]) < min_area:
        return None
    return [x, y, x + w - 1, y + h - 1]


def _component_panels(img, min_area=0.03, thr=250, max_n=6, aspect=(0.3, 3.3)):
    """拼图页枚举：把页面里几个大的非白连通块各当作一个面板（图廓 + 面板内家具）。

    和 `_component_frame` 同一招，只是不只取最大的那个。真图 `life.png` 三个面板
    （地图 0.21、两栏图表 0.05 / 0.045）都能被这一条捞出来，而暗线路径一个都配不成。
    面积下限 0.03 是经验值：低于它基本是图例块、色标块，不是面板。
    """
    from scipy import ndimage
    a = np.asarray(img.convert("L"))
    mask = a < thr
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return []
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    tot = mask.size
    boxes = []
    for k in np.argsort(sizes)[::-1][:max_n * 4]:
        if sizes[k] / tot < min_area:
            break
        ys, xs = np.where(lab == k + 1)
        x, y = int(xs.min()), int(ys.min())
        w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
        if not (aspect[0] <= w / max(h, 1) <= aspect[1]):
            continue
        if any(_overlap_frac([x, y, w, h], b) > 0.6 for b in boxes):
            continue                      # 套着的（面板里更大的块）只留外层
        boxes.append([x, y, w, h])
        if len(boxes) >= max_n:
            break
    return sorted(boxes, key=lambda b: (b[1] // max(1, img.size[1] // 3), b[0]))


def _overlap_frac(a, b):
    """a 被 b 覆盖的面积占比（用于去嵌套）。"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / max(aw * ah, 1)


THR_WHITE = 0.60    # 框内白底占比上限；CLI --thr-white 会改这个全局，evaluate 一起跟着走
THR_CLS = 0.90      # --cls 模式下「这像不像地图」的门槛（真图 GT 裁块 p_map 全 1.000、合成图表 ≤0.003）
USE_CLS = None      # None = 自动：环境里能 import torch 且权重在，就走分类器；否则退回纯几何
                    # 显式 True/False 覆盖自动判定（--cls / --no-cls）
_CLS = {}


def _cls_ready():
    """自动模式判定：torch 能 import 且 model_gate/best.pt 在，才走分类器。"""
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return os.path.exists(os.path.join(HERE, "model_gate", "best.pt"))


def _p_map(img, box):
    """把候选框裁下来直接问分类器。按框裁块，不缩放到整页，保留框内的纹理与线密度。"""
    import page_gate_cls as C
    if "m" not in _CLS:
        _CLS["m"] = C.load()
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.size[0], x2 + 1), min(img.size[1], y2 + 1)
    return C.p_map_img(img.crop((x1, y1, x2, y2)), model=_CLS["m"])


def analyze(path, max_side=0, min_area=0.10, panels=False, thr_axis=0.30, thr_colors=4,
            thr_edge=1.3, aspect=(0.5, 2.6), thr_white=None, use_cls=None, thr_cls=None):
    """thr_white：框内白底占比上限，缺省取模块级 THR_WHITE（1.0 = 不启用）。

    use_cls=True 时，「框内像不像地图」整体交给分类器（p_map ≥ thr_cls），
    结构三元组（轴线/色块/边缘）只用来做几何预筛，不再做最终否决。
    """
    if thr_white is None:
        thr_white = THR_WHITE
    if use_cls is None:
        use_cls = USE_CLS if USE_CLS is not None else _cls_ready()
    if thr_cls is None:
        thr_cls = THR_CLS
    img0 = Image.open(path).convert("RGB")
    w0, h0 = img0.size
    scale = 1.0 if max_side <= 0 else min(1.0, max_side / max(w0, h0))   # max_side<=0 = 原图分辨率
    img = img0.resize((int(round(w0 * scale)), int(round(h0 * scale)))) if scale < 1 else img0
    W, H = img.size
    dark = np.asarray(img.convert("L")) < 200

    rects = _rect_candidates(dark, W, H)
    src_scale = 1.0 / scale

    def to_px_early(r):
        x, y, w, h = r[0], r[1], r[2] - r[0], r[3] - r[1]
        return [int(round(x * src_scale)), int(round(y * src_scale)),
                int(round(w * src_scale)), int(round(h * src_scale))]

    panels_seen = []
    if panels:                                  # 拼图页：先把面板数出来，再判每个面板像不像地图
        pboxes = _component_panels(img)
        if len(pboxes) >= 2:
            rows = []
            for bx in pboxes:
                x, y, w, h = bx
                axis, ncol, edge = _inner_stats(img, dark, x, y, x + w, y + h)
                wf = _white_frac(img, x, y, x + w, y + h)
                # 面板级判据比整页更严：拼图页里表格栏、柱状栏与地图栏并排，
                # 「色块 + 边缘」两条会被柱状图蹭过去（实测 life 的 (b)(c) 都蹭到过）。
                if use_cls:
                    pm = _p_map(img, [x, y, x + w, y + h])
                    ok = pm >= thr_cls
                else:
                    pm = None
                    ok = wf <= thr_white and (
                        (axis < thr_axis and ncol >= thr_colors and edge >= 4.0) or
                        (ncol >= 10 and edge >= 8.0))      # 栅格底图（NDVI 这类）
                rows.append({"frame": to_px_early([x, y, x + w, y + h]),
                             "area_ratio": round(w * h / (W * H), 3),
                             "axis_density": round(axis, 3), "colors": ncol,
                             "edge_strength": edge, "white_frac": round(wf, 3),
                             "p_map": None if pm is None else round(pm, 3), "is_map": bool(ok)})
            maps = [r for r in rows if r["is_map"]]
            maps.sort(key=lambda r: -r["area_ratio"])
            if maps:
                return {"file": str(path), "has_map": True, "frame": maps[0]["frame"],
                        "via": "panels", "reason": f"{len(rows)} 个面板，其中 {len(maps)} 个像地图",
                        "panels": rows, "panels_n": len(rows),
                        "area_ratio": maps[0]["area_ratio"], "axis_density": maps[0]["axis_density"],
                        "colors": maps[0]["colors"], "edge_strength": maps[0]["edge_strength"],
                        "candidates": len(rows), "size": [w0, h0]}
            # 面板里一个地图都没有 ≠ 整页没有图廓：真图里灰度 NDVI、单面板大图都栽过这里
            # （`ndvi_map_gray` 逐块拆开判全过不了，整页扫反而能配成）。落到下面的整页路径再试一次。
            panels_seen = rows
    scored = []
    for x1, y1, x2, y2 in rects:
        area = (x2 - x1) * (y2 - y1) / (W * H)
        if area < min_area:
            continue
        if not (aspect[0] <= (x2 - x1) / max(y2 - y1, 1) <= aspect[1]):   # 长条形图例带不算图廓
            continue
        cov = _edge_cover(dark, x1, y1, x2, y2)
        if min(cov) < 0.55:            # 边没闭合，不算图廓
            continue
        axis, ncol, edge = _inner_stats(img, dark, x1, y1, x2, y2)
        wf = _white_frac(img, x1, y1, x2, y2)
        if use_cls:
            pm = _p_map(img, [x1, y1, x2, y2])
            ok = pm >= thr_cls
        else:
            pm = None
            ok = axis < thr_axis and ncol >= thr_colors and edge >= thr_edge and wf <= thr_white
        reason = "图廓闭合"
        if not ok:
            if use_cls:
                reason = f"裁块问分类器 p_map={pm:.3f} < {thr_cls}"
            elif wf > thr_white:
                reason = f"框内白底占 {wf:.2f}，像留白很多的图表"
            elif axis >= thr_axis:
                reason = f"框内贯穿横线过多（{axis:.2f}），像图表轴线"
            elif ncol < thr_colors:
                reason = f"框内只有 {ncol} 块成片颜色，像单色图表"
            else:
                reason = f"框内边缘强度 {edge:.2f} 偏低，像白底细线图"
        scored.append({"rect": [x1, y1, x2, y2], "area": round(area, 3), "edge": cov,
                       "axis": round(axis, 3), "colors": ncol, "edge_strength": edge,
                       "white_frac": round(wf, 3),
                       "p_map": None if pm is None else round(pm, 3), "ok": ok, "reason": reason})
    scored.sort(key=lambda r: -r["area"])

    good = [s for s in scored if s["ok"]]
    via = "lines"
    if not good:                       # 暗线一条也没配成 → 试亮灰发丝图廓兜底
        cf = _component_frame(img)
        if cf is not None:
            x1, y1, x2, y2 = cf
            area = (x2 - x1) * (y2 - y1) / (W * H)
            if area >= min_area and aspect[0] <= (x2 - x1) / max(y2 - y1, 1) <= aspect[1]:
                axis, ncol, edge = _inner_stats(img, dark, x1, y1, x2, y2)
                wf = _white_frac(img, x1, y1, x2, y2)
                # 兜底路径不用「贯穿横线」判据：栅格底图（NDVI 这类）每行都可能有长水平边，
                # 加密到 0.41 会被误杀；这里改用「色块多 + 边缘极强」这一对栅格图独有的特征。
                if use_cls:
                    pm = _p_map(img, [x1, y1, x2, y2])
                    ok = pm >= thr_cls
                else:
                    pm = None
                    ok = ncol >= 4 and edge >= 4.0 and wf <= thr_white
                good = [{"rect": [x1, y1, x2, y2], "area": round(area, 3),
                         "edge": _edge_cover(dark, x1, y1, x2, y2), "axis": round(axis, 3),
                         "colors": ncol, "edge_strength": edge,
                         "p_map": None if pm is None else round(pm, 3), "ok": ok,
                         "reason": "图廓闭合（亮灰线兜底）" if ok else
                                   (f"兜底框 p_map={pm:.3f} < {thr_cls}" if use_cls else
                                    f"兜底框内不像地图（色 {ncol} / 边 {edge:.2f} / 轴 {axis:.2f}）")}]
                via = "component"
    good = [g for g in good if g["ok"]]
    to_px = to_px_early

    if not good:
        out = {"file": str(path), "has_map": False, "frame": None, "via": None,
               "reason": scored[0]["reason"] if scored else "没有闭合的图廓矩形",
               "candidates": len(scored), "size": [w0, h0]}
        if panels_seen:
            out["via"] = "panels"
            out["reason"] = f"{len(panels_seen)} 个面板里没有像地图的，整页也没配成图廓"
            out["panels"] = panels_seen
            out["panels_n"] = len(panels_seen)
        return out

    top = good[0]
    out = {"file": str(path), "has_map": True, "frame": to_px(top["rect"]), "via": via,
           "reason": top["reason"], "area_ratio": top["area"], "edge_cover": top["edge"],
           "axis_density": top["axis"], "colors": top["colors"],
           "edge_strength": top["edge_strength"],
           "p_map": top.get("p_map"), "candidates": len(scored), "size": [w0, h0]}
    if panels:
        out["panels"] = [to_px_early(s["rect"]) for s in good]
    return out


# ---------------------------------------------------------------- 面板归属
def assign(dets, panels, slack=8):
    """把检出的六类框按中心点归到各面板，顺带报每个面板缺什么。

    W15 遗留的「life 图例框指到面板小图例」就是典型：框检出得没错，但没说是哪个面板的，
    于是主图图例的值被右侧栏的小图例顶掉。这里给每个面板独立一套「有/缺」，
    下游可以只看地图面板（`is_map` 为真的那些）。
    """
    rows = [dict(p, boxes=[]) for p in panels]
    page_level = []
    for d in dets:
        x, y, w, h = d["bbox"]
        cx, cy = x + w / 2, y + h / 2
        for r in rows:
            sx, sy, sw, sh = r["frame"]
            if sx - slack <= cx <= sx + sw + slack and sy - slack <= cy <= sy + sh + slack:
                r["boxes"].append({"category": d["category"], "score": d.get("score"),
                                   "bbox": [round(v, 1) for v in d["bbox"]]})
                break
        else:
            page_level.append({"category": d["category"], "score": d.get("score"),
                               "bbox": [round(v, 1) for v in d["bbox"]]})
    for r in rows:
        r["found"] = sorted({b["category"] for b in r["boxes"]})
    map_rows = [r for r in rows if r["is_map"]]
    head = map_rows[0] if map_rows else (rows[0] if rows else None)
    warn = []
    if len(rows) > 1 and head:
        for cat in ("legend", "north"):
            in_map = cat in head["found"]
            elsewhere = any(cat in r["found"] for r in rows if r is not head) or \
                        any(b["category"] == cat for b in page_level)
            if not in_map and elsewhere:
                warn.append(f"{cat} 不在地图面板，落在页级或其它面板——归属需人工看一眼")
    return {"n_panels": len(rows), "panels": rows,
            "page_level": page_level, "page_level_found": sorted({b["category"] for b in page_level}),
            "map_panel": head["frame"] if head else None,
            "map_panel_found": head["found"] if head else [],
            "warn": warn}


# ---------------------------------------------------------------- 留出集评测
def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _load_frame_gt(root=None):
    root = root or os.path.join(HERE, "data_frame")
    gt = {}
    for split in ("train", "val", "test"):
        p = os.path.join(root, "annotations", f"{split}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        for img in d["images"]:
            for a in d["annotations"]:
                if a["image_id"] == img["id"]:
                    gt[os.path.join(HERE, "data", img["file_name"])] = a["bbox"]
    fk = os.path.join(root, "fakereal.json")
    if os.path.exists(fk):
        for r in json.load(open(fk, encoding="utf-8"))["images"]:
            gt[os.path.join(HERE, r["file"])] = r["frame"]
    return gt


def run_eval(split="test", out=None):
    gt = _load_frame_gt()
    if split == "fakereal":
        items = [(p, b) for p, b in gt.items() if "data_fakereal" in p.replace("\\", "/")]
    else:
        items = [(p, b) for p, b in gt.items() if os.path.basename(p).startswith(split + "_")]
    out = out or f"build/gate_frame_{split}.json"
    rows = []
    for p, b in sorted(items):
        r = analyze(p)
        iou = _iou(r["frame"], b) if r["frame"] else 0.0
        rows.append({"file": os.path.basename(p), "has_map": r["has_map"], "iou": round(iou, 4),
                     "frame": r["frame"], "gt": b, "reason": r["reason"]})
    hit = [x for x in rows if x["has_map"]]
    summary = {
        "split": split, "n": len(rows),
        "pass_rate": round(len(hit) / max(len(rows), 1), 3),
        "mean_iou": round(float(np.mean([x["iou"] for x in hit])), 4) if hit else 0.0,
        "iou_ge_0.5": round(sum(1 for x in hit if x["iou"] >= 0.5) / max(len(rows), 1), 3),
        "iou_ge_0.75": round(sum(1 for x in hit if x["iou"] >= 0.75) / max(len(rows), 1), 3),
        "iou_lt_0.5": [x["file"] for x in hit if x["iou"] < 0.5][:10],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    with open(os.path.join(HERE, out), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=1)
    print("→", out)
    return summary


def run_eval_neg(neg_dir="data_chart/images", limit=0, out="build/gate_frame_neg.json"):
    """反例集：非地图页混进来的比例（越低越好）。"""
    paths = sorted(glob.glob(os.path.join(HERE, neg_dir, "*")))
    if limit:
        paths = paths[:limit]
    rows = []
    for p in paths:
        r = analyze(p)
        rows.append({"file": os.path.basename(p), "has_map": r["has_map"],
                     "frame": r["frame"], "reason": r["reason"]})
    fp = sum(1 for r in rows if r["has_map"])
    summary = {"dir": neg_dir, "n": len(rows), "false_positive": fp,
               "fp_rate": round(fp / max(len(rows), 1), 3)}
    print(json.dumps(summary, ensure_ascii=False))
    with open(os.path.join(HERE, out), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=1)
    print("→", out)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="*")
    ap.add_argument("--panels", action="store_true")
    ap.add_argument("--min-area", type=float, default=0.10)
    ap.add_argument("--eval", nargs="?", const="test", default=None,
                    help="跑留出集：--eval test / --eval val / --eval train")
    ap.add_argument("--eval-neg", dest="eval_neg", nargs="?", const="data_chart/images", default=None,
                    help="跑反例集（默认 data_chart/images）")
    ap.add_argument("--assign", default="", metavar="DETS_JSON",
                    help="读 detect.py 落盘的 JSON，把框按面板归类")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--thr-white", dest="thr_white", type=float, default=None,
                    help="框内白底占比上限（默认 0.60，由真图集定：12 张真图最高 0.494，图表多在 0.38 以上）")
    ap.add_argument("--cls", action="store_true",
                    help="用分类器判「框内像不像地图」（p_map），替代结构三元组")
    ap.add_argument("--thr-cls", dest="thr_cls", type=float, default=None)
    ap.add_argument("--no-cls", dest="no_cls", action="store_true",
                    help="强制走纯几何 + 结构判据（不加载分类器）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global THR_WHITE, USE_CLS, THR_CLS
    if args.thr_white is not None:
        THR_WHITE = args.thr_white
    USE_CLS = True if args.cls else (False if args.no_cls else None)
    if args.thr_cls is not None:
        THR_CLS = args.thr_cls
    if args.eval:
        run_eval(args.eval, args.out)
        return
    if args.eval_neg:
        run_eval_neg(args.eval_neg, args.limit, "build/gate_frame_neg.json")
        return
    if args.assign and args.image:
        res = json.load(open(args.assign, encoding="utf-8"))
        r = analyze(args.image[0], panels=True)
        a = assign(res.get("detections", []), r.get("panels", []))
        out = dict(a, gate={k: r.get(k) for k in ("has_map", "frame", "via", "reason", "panels_n")})
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    for p in args.image:
        r = analyze(p, min_area=args.min_area, panels=args.panels)
        print(f"{os.path.basename(p)}: has_map={r['has_map']} frame={r['frame']} {r['reason']} via={r.get('via')}"
              + (f" p_map={r.get('p_map')}" if r.get("p_map") is not None else "")
              + (f" area={r.get('area_ratio')} axis={r.get('axis_density')} colors={r.get('colors')}"
                 f" edge={r.get('edge_strength')}" if r["has_map"] else ""))


if __name__ == "__main__":
    main()
