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
    gts = {p["file"]: p["gt"] for p in gt_doc["pages"]}

    doc = json.load(open(MANUAL, encoding="utf-8"))
    os.makedirs(VIS, exist_ok=True)
    rows = []
    for p in doc["pages"]:
        if p["status"] in ("无图廓", "已核-误框"):
            continue
        gt = gts.get(p["file"])
        det = p["proposed_frame"]
        if gt is None:
            p.update(status="已核-无图廓", gt=None)
            continue
        p.update(status="已核-独立标注", gt=gt)
        v = iou(gt, det)
        rows.append({"file": p["file"], "gt": gt, "det": det, "iou": round(v, 3)})
        draw_cmp(os.path.join(IMAGES, p["file"]), gt, det,
                 os.path.join(VIS, os.path.splitext(p["file"])[0] + "_cmp.png"))
        crop = Image.open(os.path.join(IMAGES, p["file"])).crop(
            (gt[0], gt[1], gt[0] + gt[2], gt[1] + gt[3]))
        crop.save(os.path.join(VIS, os.path.splitext(p["file"])[0] + "_gtcrop.png"))

    with open(MANUAL, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)

    if rows:
        mean = sum(r["iou"] for r in rows) / len(rows)
        print(f"{len(rows)} 张有独立 GT，平均 IoU {mean:.3f}")
        for r in rows:
            print(f"  IoU {r['iou']:.3f}  {r['file'][:50]}  dev={[ (a-b) for a, b in zip(r['gt'], r['det'])]}")
        json.dump({"n": len(rows), "mean_iou": round(mean, 3), "rows": rows},
                  open(os.path.join(HERE, "build", "frame_real_iou.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
    else:
        print("没有拿到任何 GT（全部为空框？）")
    print("→ build/frame_review_gt/*.png")


if __name__ == "__main__":
    main()
