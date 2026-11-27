# -*- coding: utf-8 -*-
"""检测结果评测：mAP@0.5、每类 AP、缺件漏检率、误检率。

预测文件格式（list）：
    [{"image_id": 0, "category_id": 0, "bbox": [x, y, w, h], "score": 0.93}, ...]

用法：
    python eval.py --pred build/preds_rule.json --split test --out build/eval_rule.json
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]
IOU_THR = 0.5
SCORE_THR = 0.30


def load_gt(path):
    coco = json.load(open(path, encoding="utf-8"))
    images = {im["id"]: im for im in coco["images"]}
    gt = defaultdict(list)  # (image_id, cat) -> [bbox]
    for a in coco["annotations"]:
        gt[(a["image_id"], a["category_id"])].append(a["bbox"])
    present = {}
    meta_dir = os.path.join(os.path.dirname(path), "..", "meta")
    for iid, im in images.items():
        name = os.path.basename(im["file_name"]).replace(".jpg", ".json")
        mp = os.path.normpath(os.path.join(meta_dir, name))
        if os.path.exists(mp):
            present[iid] = json.load(open(mp, encoding="utf-8"))["presence"]
    return images, gt, present


def iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    iw, ih = max(0.0, xb - xa), max(0.0, yb - ya)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return inter / (w1 * h1 + w2 * h2 - inter)


def evaluate(preds, images, gt, present):
    preds = [p for p in preds if p["image_id"] in images]
    per_class = {}
    for cid, cname in enumerate(CLASSES):
        P = sorted([p for p in preds if p["category_id"] == cid], key=lambda p: -p["score"])
        n_gt = sum(len(gt[(i, cid)]) for i in images)
        tp, fp, scores, ious = [], [], [], []
        matched = set()
        for p in P:
            key = (p["image_id"], cid)
            best_iou, best_idx = 0.0, -1
            for k, g in enumerate(gt[key]):
                if (key, k) in matched:
                    continue
                v = iou(p["bbox"], g)
                if v > best_iou:
                    best_iou, best_idx = v, k
            is_tp = best_iou >= IOU_THR and best_idx >= 0
            if is_tp:
                matched.add((key, best_idx))
                ious.append(best_iou)
            tp.append(1 if is_tp else 0)
            fp.append(0 if is_tp else 1)
            scores.append(p["score"])

        if n_gt == 0:
            ap = float("nan")
        else:
            cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
            rec = cum_tp / n_gt
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            # all-point 插值
            mrec = np.concatenate(([0.0], rec, [1.0]))
            mpre = np.concatenate(([0.0], prec, [0.0]))
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            idx = np.where(mrec[1:] != mrec[:-1])[0]
            ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

        miss = 0
        miss_total = 0
        for iid, pres in present.items():
            if not pres.get(cname, False):
                continue
            miss_total += 1
            hit = any(p["image_id"] == iid and p["category_id"] == cid and p["score"] >= SCORE_THR
                      and any(iou(p["bbox"], g) >= IOU_THR for g in gt[(iid, cid)])
                      for p in P)
            miss += 0 if hit else 1

        fp_images = 0
        absent = 0
        for iid, pres in present.items():
            if pres.get(cname, True):
                continue
            absent += 1
            if any(p["image_id"] == iid and p["score"] >= SCORE_THR for p in P):
                fp_images += 1

        per_class[cname] = {
            "ap50": round(ap, 4) if ap == ap else None,
            "gt": n_gt,
            "pred": len(P),
            "mean_iou_tp": round(float(np.mean(ious)), 3) if ious else None,
            "missing_rate": round(miss / miss_total, 4) if miss_total else None,
            "missing_n": miss,
            "missing_total": miss_total,
            "fp_image_rate": round(fp_images / absent, 4) if absent else None,
        }
    aps = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]
    return {
        "mAP50": round(float(np.mean(aps)), 4) if aps else None,
        "classes": per_class,
        "n_images": len(images),
        "iou_thr": IOU_THR,
        "score_thr": SCORE_THR,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    images, gt, present = load_gt(os.path.join(args.data, "annotations", f"{args.split}.json"))
    preds = json.load(open(args.pred, encoding="utf-8"))
    res = evaluate(preds, images, gt, present)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"{args.split}: {res['n_images']} 图  mAP@0.5 = {res['mAP50']}")
    print(f"{'class':10s} {'AP50':>6s} {'gt':>4s} {'pred':>5s} {'IoU':>5s} {'漏检':>7s} {'误检':>7s}")
    for c in CLASSES:
        v = res["classes"][c]
        ap = "  -  " if v["ap50"] is None else f"{v['ap50']:.4f}"
        iou = "  -  " if v["mean_iou_tp"] is None else f"{v['mean_iou_tp']:.3f}"
        miss = "-" if v["missing_rate"] is None else f"{v['missing_rate']*100:.1f}%({v['missing_n']}/{v['missing_total']})"
        fp = "-" if v["fp_image_rate"] is None else f"{v['fp_image_rate']*100:.1f}%"
        print(f"{c:10s} {ap:>6s} {v['gt']:>4d} {v['pred']:>5d} {iou:>5s} {miss:>7s} {fp:>7s}")
    print(f"写出 {args.out}")


if __name__ == "__main__":
    main()
