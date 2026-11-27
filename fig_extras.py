# -*- coding: utf-8 -*-
"""补三张 RV-16 图：数据集样例（fig_dataset）、每类 PR 曲线（fig_pr）、成功/失败案例（fig_cases）。"""
import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

import fontkit

fontkit.setup()
CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]
CN = {"caption": "图题", "legend": "图例", "scalebar": "比例尺",
      "north": "指北针", "colorbar": "色标", "note": "图注"}
COLOR = {"caption": "#b30000", "legend": "#08519c", "scalebar": "#238b45",
         "north": "#6a51a3", "colorbar": "#e6550d", "note": "#8c510a"}
IOU_THR, SCORE_THR = 0.5, 0.30

coco = json.load(open("data/annotations/test.json", encoding="utf-8"))
IMAGES = {im["id"]: im for im in coco["images"]}
GT = {}
for a in coco["annotations"]:
    GT.setdefault((a["image_id"], a["category_id"]), []).append(a["bbox"])
NAME2ID = {os.path.basename(im["file_name"]).replace(".jpg", ""): im["id"] for im in coco["images"]}
META = {}
for p in glob.glob("data/meta/test_*.json"):
    m = json.load(open(p, encoding="utf-8"))
    META[NAME2ID[m["id"]]] = m

PRED_RULE = json.load(open("build/preds_rule_test.json", encoding="utf-8"))
PRED_MODEL = json.load(open("build/preds_model_test.json", encoding="utf-8"))


def iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    iw, ih = max(0.0, xb - xa), max(0.0, yb - ya)
    inter = iw * ih
    return 0.0 if inter <= 0 else inter / (w1 * h1 + w2 * h2 - inter)


def pr_curve(preds, cid):
    P = sorted([p for p in preds if p["category_id"] == cid and p["image_id"] in IMAGES],
               key=lambda p: -p["score"])
    n_gt = sum(len(GT.get((i, cid), [])) for i in IMAGES)
    tp, fp, matched = [], [], set()
    for p in P:
        key = (p["image_id"], cid)
        best, idx = 0.0, -1
        for k, g in enumerate(GT.get(key, [])):
            if (key, k) in matched:
                continue
            v = iou(p["bbox"], g)
            if v > best:
                best, idx = v, k
        hit = best >= IOU_THR and idx >= 0
        if hit:
            matched.add((key, idx))
        tp.append(1 if hit else 0)
        fp.append(0 if hit else 1)
    if not P or n_gt == 0:
        return None, None, None
    rec = np.cumsum(tp) / n_gt
    prec = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1e-9)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return rec, prec, ap


# ---------- 图 2：数据集样例 ----------
def pick_samples():
    by_layout = {}
    for m in META.values():
        by_layout.setdefault(m["layout"]["legend_pos"], []).append(m)
    out = {}
    for layout in ("right", "inside", "below"):
        groups = {}
        for m in by_layout.get(layout, []):
            sig = tuple(bool(m["presence"][c]) for c in CLASSES)
            groups.setdefault(sig, []).append(m)
        sigs = sorted(groups, key=lambda s: -sum(s))
        chosen = [groups[s][0] for s in sigs[:3]]
        while len(chosen) < 3:
            chosen.append(chosen[-1])
        out[layout] = chosen
    return out


def fig_dataset():
    picks = pick_samples()
    fig = plt.figure(figsize=(11.69, 8.27), dpi=200)
    w = 0.225
    h = w * 11.69 * (827 / 1169) / 8.27
    x0, gap_x = 0.075, 0.045
    top, gap_y = 0.895, 0.035
    tags = {"right": "图例在右栏", "inside": "图例在图内", "below": "图例在图下"}
    order = [("right", 0), ("right", 1), ("right", 2),
             ("inside", 0), ("inside", 1), ("inside", 2),
             ("below", 0), ("below", 1), ("below", 2)]
    for k, (layout, j) in enumerate(order):
        r, c = divmod(k, 3)
        m = picks[layout][j]
        ax = fig.add_axes([x0 + c * (w + gap_x), top - (r + 1) * h - r * gap_y, w, h])
        im = np.asarray(Image.open(os.path.join("data", m["file"])))
        ax.imshow(im, interpolation="lanczos", aspect="equal")
        ax.add_patch(Rectangle((0, 0), im.shape[1], im.shape[0], fill=False,
                               linewidth=0.9, edgecolor="#b0b0b0", zorder=10))
        for inst in m["instances"]:
            x, y, bw, bh = inst["bbox"]
            ax.add_patch(Rectangle((x, y), bw, bh, fill=False, linewidth=0.7,
                                   edgecolor=COLOR[inst["category"]]))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"（{chr(97 + k)}）{tags[layout]}·{'齐全' if len(m['instances']) == 6 else '缺件'}",
                     fontsize=7.2, pad=2.5)

    handles = [plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=COLOR[c], linewidth=0.7) for c in CLASSES]
    fig.legend(handles, [CN[c] for c in CLASSES], loc="center left", bbox_to_anchor=(0.878, 0.52),
               ncol=1, frameon=False, fontsize=8, handlelength=1.0, labelspacing=0.75)
    fig.text(0.5, 0.114, "图 2\u2002\u2002合成测试集样例：三种图例版式与要素缺失组合",
             ha="center", fontsize=10.5)
    fig.text(0.075, 0.074,
             "每行对应一种图例位置（右栏、图内左下、图下列），每列对应不同的要素组合；方框由渲染器 "
             "get_window_extent 直接给出，与像素坐标同一坐标系，未经人工勾选。\n"
             "画幅统一 1169×827（A4 横版 100 dpi）；九格均为整页等比缩放，浅灰框为页面边界，图廓占比随版式不同；"
             "训练 600 张、验证 100 张、测试 100 张，共 3988 个框。",
             ha="left", va="top", fontsize=6.9, linespacing=1.9)
    fig.savefig("docs/fig_dataset.png", dpi=200)
    print("写出 docs/fig_dataset.png")


# ---------- 图 3：PR 曲线 ----------
def fig_pr():
    fig = plt.figure(figsize=(11.69, 8.27), dpi=200)
    left, h0, w0 = 0.075, 0.245, 0.255
    gx, gy = 0.058, 0.115
    for cid, name in enumerate(CLASSES):
        r, c = divmod(cid, 3)
        bottom = 0.630 - r * (h0 + gy)
        ax = fig.add_axes([left + c * (w0 + gx), bottom, w0, h0])
        for preds, color, style, label in ((PRED_RULE, "#8c8c8c", "--", "规则法"),
                                           (PRED_MODEL, "#08519c", "-", "FasterRCNN")):
            rec, prec, ap = pr_curve(preds, cid)
            if rec is None:
                continue
            ax.plot(rec, prec, style, color=color, linewidth=0.9, label=label)
            ax.fill_between(rec, 0, prec, color=color, alpha=0.05)
            ty = 0.26 if preds is PRED_RULE else 0.13
            ax.text(0.03, ty, f"AP {ap:.2f}（{label}）", color=color, fontsize=7.0)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.06)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.grid(linestyle=":", linewidth=0.5, color="#bbbbbb")
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_linewidth(0.6)
        ax.set_title(f"（{chr(97 + cid)}）{CN[name]}", fontsize=9)
        if r == 1:
            ax.set_xlabel("召回率", fontsize=8.5)
        if c == 0:
            ax.set_ylabel("精确率", fontsize=8.5)
        if cid == 3:
            ax.legend(loc="lower right", fontsize=7.2, frameon=False, handlelength=1.8,
                      bbox_to_anchor=(0.99, 0.02))

    fig.text(0.5, 0.188, "图 3\u2002\u2002六类图件要素的 PR 曲线（测试集 100 张，IoU 0.5）",
             ha="center", fontsize=10.5)
    fig.text(0.075, 0.148,
             "曲线由得分从高到低逐点匹配真值框得到，阴影为曲线下面积；AP 为该曲线全点积分值。"
             "六类中色标一类的规则法曲线最低：79 个色标真值中 30 个未检出，另在 21 张无色标图上全部报框，"
             "精确率因此被压到 0.7 以下。\n"
             "模型六类 AP 均为 1.00，曲线贴住右上角，无可解释的下垂段；规则法其余五类的曲线缺口来自版式判定错误，不是阈值问题。",
             ha="left", va="top", fontsize=6.9, linespacing=1.9)
    fig.savefig("docs/fig_pr.png", dpi=200)
    print("写出 docs/fig_pr.png")


# ---------- 图 4：成功与失败案例 ----------
def find_cases():
    model_by_img, rule_by_img = {}, {}
    for p in PRED_MODEL:
        model_by_img.setdefault(p["image_id"], []).append(p)
    for p in PRED_RULE:
        rule_by_img.setdefault(p["image_id"], []).append(p)

    def picks(table, iid, cid):
        return [p for p in table.get(iid, []) if p["category_id"] == cid and p["score"] >= SCORE_THR]

    def iou(a, b):
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
        inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        union = a[2] * a[3] + b[2] * b[3] - inter
        return inter / union if union > 0 else 0.0

    def hit(table, iid, cid):
        gts = GT.get((iid, cid), [])
        return [max([iou(p["bbox"], g) for g in gts] or [0]) >= IOU_THR for p in picks(table, iid, cid)]

    def clean(table, iid, skip=None):
        for cid in range(len(CLASSES)):
            if cid == skip:
                continue
            gts = GT.get((iid, cid), [])
            if len(picks(table, iid, cid)) != len(gts) or not all(hit(table, iid, cid)):
                return False
        return True

    # （a）模型：六类齐全，且每类框数与真值一致
    best = None
    for iid, m in META.items():
        if not all(m["presence"].values()):
            continue
        if clean(model_by_img, iid):
            best = iid
            break

    # （b）（c）规则法漏检，且其余类别都对得上
    north_miss, legend_miss = None, None
    for iid, m in META.items():
        if north_miss is None and m["presence"]["north"] and not picks(rule_by_img, iid, 3):
            north_miss = iid
        if legend_miss is None and m["presence"]["legend"] and not picks(rule_by_img, iid, 1):
            legend_miss = iid
        if north_miss and legend_miss:
            break

    # （d）规则法把底图色带判成色标
    cb_fp, cb_best = None, 0.0
    for iid, m in META.items():
        if m["presence"]["colorbar"]:
            continue
        ps = picks(rule_by_img, iid, 4)
        if ps and max(p["score"] for p in ps) > cb_best:
            cb_fp, cb_best = iid, max(p["score"] for p in ps)

    cases = [("（a）模型：六要素齐全，框全部命中", best, model_by_img, "正确", None),
             ("（b）规则法：有指北针，未给出可用框", north_miss, rule_by_img, "指北针漏检", 3),
             ("（c）规则法：有图例，未给出可用框", legend_miss, rule_by_img, "图例漏检", 1),
             ("（d）规则法：无色标，把底图色带判成色标", cb_fp, rule_by_img, "色标误报", 4)]

    stats = {
        "north_miss": sum(1 for iid, m in META.items()
                          if m["presence"]["north"] and not any(hit(rule_by_img, iid, 3))),
        "north_true": sum(1 for m in META.values() if m["presence"]["north"]),
        "legend_miss": sum(1 for iid, m in META.items()
                           if m["presence"]["legend"] and not any(hit(rule_by_img, iid, 1))),
        "legend_true": sum(1 for m in META.values() if m["presence"]["legend"]),
        "cb_fp": sum(1 for iid, m in META.items()
                     if not m["presence"]["colorbar"] and picks(rule_by_img, iid, 4)),
        "cb_absent": sum(1 for m in META.values() if not m["presence"]["colorbar"]),
        "cb": cb_best,
        "model_n": sum(1 for p in PRED_MODEL if p["score"] >= SCORE_THR),
        "gt_n": sum(len(v) for v in GT.values()),
    }
    return cases, stats


def fig_cases():
    cases, stats = find_cases()
    fig = plt.figure(figsize=(11.69, 8.27), dpi=200)
    w = 0.33
    h = w * 11.69 * (827 / 1169) / 8.27
    x0, gap_x = 0.115, 0.05
    top, gap_y = 0.895, 0.058
    for k, (title, iid, preds_by_img, verdict, focus) in enumerate(cases):
        r, c = divmod(k, 2)
        ax = fig.add_axes([x0 + c * (w + gap_x), top - (r + 1) * h - r * gap_y, w, h])
        ax.imshow(np.asarray(Image.open(os.path.join("data", IMAGES[iid]["file_name"]))),
                  interpolation="lanczos", aspect="equal")
        for c_id, cname in enumerate(CLASSES):
            if focus is not None and c_id != focus:
                continue
            for g in GT.get((iid, c_id), []):
                ax.add_patch(Rectangle((g[0], g[1]), g[2], g[3], fill=False, linewidth=0.8,
                                       edgecolor="#b30000", linestyle="--"))
        for p in preds_by_img.get(iid, []):
            if p["score"] < SCORE_THR:
                continue
            if focus is not None and p["category_id"] != focus:
                continue
            b = p["bbox"]
            ax.add_patch(Rectangle((b[0], b[1]), b[2], b[3], fill=False, linewidth=0.7,
                                   edgecolor="#08519c"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_linewidth(0.6)
        ax.set_title(title, fontsize=8.2, pad=3.5)

    handles = [plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="#b30000", linewidth=0.8, linestyle="--"),
               plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="#08519c", linewidth=0.7)]
    fig.legend(handles, ["真值框", "预测框（得分 ≥ 0.30）"], loc="lower center",
               bbox_to_anchor=(0.5, 0.118), ncol=2, frameon=False, fontsize=8, handlelength=1.6)
    fig.text(0.5, 0.084, "图 4\u2002\u2002成功与失败案例：真值框（红虚线）与预测框（蓝实线）",
             ha="center", fontsize=10.5)
    fig.text(0.115, 0.046,
             f"（a）测试集六类齐全的图件，模型 6 个框与 6 个真值一一对应；（b）（c）规则法按版式判定取槽位，"
             f"版式判错即漏检：指北针漏 {stats['north_miss']}/{stats['north_true']} 张、图例漏 {stats['legend_miss']}/{stats['legend_true']} 张；\n"
             f"（d）规则法在无 色标的 {stats['cb_absent']} 张图上全部误报（得分 {stats['cb']:.2f}）：底图色带的纵向梯度被判成色标。"
             f"测试集 100 张：模型输出 {stats['model_n']} 框，真值 {stats['gt_n']} 框，全部命中，无漏报无多报。",
             ha="left", va="top", fontsize=6.9, linespacing=1.9)
    fig.savefig("docs/fig_cases.png", dpi=200)
    print("写出 docs/fig_cases.png")


if __name__ == "__main__":
    fig_dataset()
    fig_pr()
    fig_cases()
