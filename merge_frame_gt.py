"""把标注页导出的 frame_gt.json 灌进工单，并出「GT vs 检出」对照图 + 裁切图。

标注页只写坐标，不写原图；这里也只读原图、只写 build/frame_review_gt/ 下的衍生图。

    python merge_frame_gt.py --gt build/frame_gt.json
"""
import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = None
for _f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simsun.ttc",
           "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
    if os.path.exists(_f):
        try:
            FONT = ImageFont.truetype(_f, 18)
            break
        except Exception:
            pass
MANUAL = os.path.join(HERE, "build", "frame_manual.json")
IMAGES = os.path.join(HERE, "data_realpages", "images")
VIS = os.path.join(HERE, "build", "frame_review_gt")


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / max(aw * ah + bw * bh - inter, 1)


def clamp_box(b, size):
    """GT 越界就夹回页内，并报告夹了多少——越界是工具/手抖造的伪误差，不能计进精度。"""
    W, H = size
    x, y, w, h = [int(round(v)) for v in b]
    nx = min(max(x, 0), W - 1)
    ny = min(max(y, 0), H - 1)
    nw = max(2, min(w, W - nx))
    nh = max(2, min(h, H - ny))
    return [nx, ny, nw, nh], [nx - x, ny - y, (nx + nw) - (x + w), (ny + nh) - (y + h)]


def side_dev(gt, det):
    """左、上、右、下四边的差（px，正数表示闸门框更外扩）。"""
    return [det[0] - gt[0], det[1] - gt[1],
            (det[0] + det[2]) - (gt[0] + gt[2]), (det[1] + det[3]) - (gt[1] + gt[3])]


def draw_cmp(path, gt, det, out):
    im = Image.open(path).convert("RGB")
    w0, h0 = im.size
    W = 900
    im = im.resize((W, int(round(h0 * W / w0))), Image.LANCZOS)
    s = im.size[0] / w0
    d = ImageDraw.Draw(im, "RGBA")
    if det:
        d.rectangle([v * s for v in (det[0], det[1], det[0] + det[2], det[1] + det[3])],
                    outline=(220, 0, 0), width=2)
    if gt:
        d.rectangle([v * s for v in (gt[0], gt[1], gt[0] + gt[2], gt[1] + gt[3])],
                    outline=(0, 140, 70), width=2)
    line = (f"绿=人工GT {gt}   红=闸门 {det}   IoU={iou(gt, det) if gt and det else 0:.3f}   "
            f"边差(左/上/右/下)={side_dev(gt, det) if gt and det else '-'}")
    d.rectangle([0, 0, im.size[0], 26], fill=(255, 255, 255, 235))
    d.text((8, 4), line, fill=(20, 20, 20), font=FONT)
    im.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="build/frame_gt.json")
    args = ap.parse_args()
    gt_doc = json.load(open(os.path.join(HERE, args.gt), encoding="utf-8"))

    doc = json.load(open(MANUAL, encoding="utf-8")) if os.path.exists(MANUAL) else {"pages": []}
    by_file = {p["file"]: p for p in doc["pages"]}
    os.makedirs(VIS, exist_ok=True)
    rows = []
    skipped = []
    clamped = []
    for g in gt_doc["pages"]:
        if not g.get("done", g.get("gt") is not None):
            skipped.append(g["file"])
            continue
        f, gt = g["file"], g.get("gt")
        p = by_file.get(f) or {"file": f}
        det = p.get("proposed_frame")
        if gt is None:
            p.update(status="已核-无图廓", gt=None)
            by_file[f] = p
            continue
        size = Image.open(os.path.join(IMAGES, f)).size
        gt2, delta = clamp_box(gt, size)
        if delta != [0, 0, 0, 0]:
            clamped.append({"file": f, "raw": gt, "clamped": gt2, "delta": delta})
        gt = gt2
        p.update(status="已核-独立标注", gt=gt, gt_raw=g["gt"] if g["gt"] != gt else None)
        by_file[f] = p
        if not det:
            print(f"  (闸门没框) 只有人工 GT：{f}")
            rows.append({"file": f, "gt": gt, "det": None, "iou": None})
            draw_cmp(os.path.join(IMAGES, f), gt, None,
                     os.path.join(VIS, os.path.splitext(f)[0] + "_cmp.png"))
        else:
            v = iou(gt, det)
            rows.append({"file": f, "gt": gt, "det": det, "iou": round(v, 3),
                         "side_dev": side_dev(gt, det)})
            draw_cmp(os.path.join(IMAGES, f), gt, det,
                     os.path.join(VIS, os.path.splitext(f)[0] + "_cmp.png"))
        crop = Image.open(os.path.join(IMAGES, f)).crop(
            (gt[0], gt[1], gt[0] + gt[2], gt[1] + gt[3]))
        crop.save(os.path.join(VIS, os.path.splitext(f)[0] + "_gtcrop.png"))

    doc["pages"] = list(by_file.values())
    doc["n"] = len(doc["pages"])
    with open(MANUAL, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)

    hits = [r["iou"] for r in rows if r["iou"] is not None]
    if hits:
        print(f"{len(hits)} 张有独立 GT 且闸门也框了，平均 IoU {sum(hits) / len(hits):.3f}")
        for r in rows:
            if r["iou"] is None:
                print(f"  IoU -      {r['file'][:50]}  （闸门未框）")
            else:
                print(f"  IoU {r['iou']:.3f}  {r['file'][:50]}  边差(左/上/右/下)={r['side_dev']}")
    else:
        print("没有拿到任何 GT（全部为空框？）")
    if skipped:
        print(f"跳过 {len(skipped)} 页（页内 done=false，还没标）：")
        for f in skipped:
            print(f"    {f}")
    if clamped:
        print(f"{len(clamped)} 页的框越出页面，已夹回（原始值留在 gt_raw）：")
        for c in clamped:
            print(f"    {c['file'][:50]}  {c['raw']} → {c['clamped']}  Δ={c['delta']}")
    json.dump({"n": len(rows), "n_iou": len(hits),
               "mean_iou": round(sum(hits) / len(hits), 3) if hits else None,
               "clamped": clamped,
               "rows": rows},
              open(os.path.join(HERE, "build", "frame_real_iou.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→ build/frame_review_gt/*.png")


if __name__ == "__main__":
    main()
