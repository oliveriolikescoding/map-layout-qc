"""文字类要素（图题 / 图注）的 OCR 行检测与几何分组。

检测器只负责图例、比例尺、指北针、色标这类块状要素；图题与图注是长文字行，
在真实图件上被缩到 3–4 px 高，检测器拿不到。这里改成：
    1. RapidOCR 出文字行（含中文，直接给出行框与文本）；
    2. 按版面的纵向位置、水平对齐、行高把底部文字行分成「图题」与「图注」；
    3. 同一段落的多行按纵向并成一个框。

坐标一律用页宽 / 页高比例，输出时再乘回原图像素。
"""
import numpy as np
from PIL import Image


def ocr_rows(path, max_side=2400):
    """返回 [{"x0","y0","x1","y1","score","text"}]，坐标是页宽/页高比例。"""
    from rapidocr_onnxruntime import RapidOCR

    img = Image.open(path).convert("RGB")
    w0, h0 = img.size
    scale = max_side / max(w0, h0)
    if scale < 1:
        img = img.resize((int(round(w0 * scale)), int(round(h0 * scale))))
    W, H = img.size
    res, _ = RapidOCR()(np.array(img))
    rows = []
    for box, txt, sc in (res or []):
        xs = [p[0] / W for p in box]
        ys = [p[1] / H for p in box]
        rows.append({"x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys),
                     "score": float(sc), "text": txt.strip()})
    return rows


def _merge_rows(rows):
    x0 = min(r["x0"] for r in rows); x1 = max(r["x1"] for r in rows)
    y0 = min(r["y0"] for r in rows); y1 = max(r["y1"] for r in rows)
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "score": max(r["score"] for r in rows),
            "text": "".join(r["text"] for r in rows)}


def classify(rows, bottom=0.80):
    """按「图 N」编号认图题，按左起对齐的宽行认图注。

    真实图件的图题几乎都以「图 1 / 图1」起头，比"居中 + 行高"更可靠；
    图注取图题下方第一行左起宽行，再把与它纵向相接的短行并进同一段。
    """
    import re
    cap_pat = re.compile(r"^图\s*[0-9]")
    cand = [r for r in rows if r["y0"] >= bottom and len(r["text"]) >= 4]
    if not cand:
        return {}, []

    caps = [r for r in cand if cap_pat.match(r["text"])]
    cap = None
    if caps:
        caps.sort(key=lambda r: r["y0"])
        group = [caps[0]]
        for r in caps[1:]:
            if r["y0"] - group[-1]["y1"] < 0.015:
                group.append(r)
            else:
                break
        cap = _merge_rows(group)

    floor = (cap["y1"] - 0.006) if cap else 0.86
    band = [r for r in cand if r["y0"] >= floor]
    note = None
    if band:
        # 图注是「贴着版面左缘起的宽行」，宽度不写死阈值（实测 0.28–0.40 都在用），
        # 改成相对判据：与带内最小左缘对齐、且明显宽于普通行（>=0.18 页宽）。
        m = min(r["x0"] for r in band)
        wide = [r for r in band if abs(r["x0"] - m) <= 0.02 and (r["x1"] - r["x0"]) >= 0.18]
        if not wide:   # 兜底：图注若不是左缘对齐（居中排），退回「够宽的整行」
            wide = [r for r in band if (r["x1"] - r["x0"]) >= 0.35]
        if wide:
            wide.sort(key=lambda r: r["y0"])
            para = [wide[0]]
            for r in band:
                if r["y0"] <= para[-1]["y1"]:
                    continue
                if abs(r["x0"] - m) <= 0.02 and r["y0"] - para[-1]["y1"] < 0.014:
                    para.append(r)
            note = _merge_rows(para)
    return {"caption": cap, "note": note}, cand


def to_boxes(layout, width, height):
    """把比例框换成原图像素的 COCO 框 [x, y, w, h]。"""
    out = []
    for cls, box in layout.items():
        if not box:
            continue
        x = box["x0"] * width; y = box["y0"] * height
        w = (box["x1"] - box["x0"]) * width; h = (box["y1"] - box["y0"]) * height
        out.append({"category": cls, "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                    "score": round(box["score"] * 0.9, 4), "source": "ocr",
                    "text": box["text"][:60]})
    return out


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rows = ocr_rows(args.image)
    lay, cand = classify(rows)
    img = Image.open(args.image)
    boxes = to_boxes(lay, *img.size)
    for b in boxes:
        print(b["category"], b["score"], b["bbox"], b["text"])
    if args.out:
        json.dump({"file": args.image, "width": img.size[0], "height": img.size[1],
                   "rows": cand, "boxes": boxes}, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
