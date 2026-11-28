"""真图 14 张上跑一遍闸门，按人工 GT 算「应给框 / 应无框」两组，并算 IoU。

给框组 = GT 是真实图面矩形（有独立图廓）
无框组 = GT 为空（无图廓）或 GT 是整页框（图面满版、网页截图这类不该有图廓）
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import page_gate_frame as G  # noqa: E402

IMAGES = os.path.join(HERE, "data_realpages", "images")
REAL = os.path.join(HERE, "build", "realpages.json")
MANUAL = os.path.join(HERE, "build", "frame_manual.json")


def is_fullbleed(gt, size):
    W, H = size
    x, y, w, h = gt
    left, top = x <= 3, y <= 3
    right, bot = (x + w) >= W - 3, (y + h) >= H - 3
    return sum([left, top, right, bot]) >= 3


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", action="store_true", help="用分类器判「框内像不像地图」")
    args = ap.parse_args()
    if args.cls:
        G.USE_CLS = True
    rows = json.load(open(REAL, encoding="utf-8"))["rows"]
    manual = {p["file"]: p for p in json.load(open(MANUAL, encoding="utf-8"))["pages"]}
    pos, neg, ious = [], [], []
    for r in rows:
        if r.get("kind") != "map" or not r.get("file"):
            continue
        m = manual.get(r["file"], {})
        gt = m.get("gt")
        path = os.path.join(IMAGES, r["file"])
        res = G.analyze(path, panels=True)
        if gt and not is_fullbleed(gt, res["size"]):
            ok = bool(res["has_map"])
            pos.append((r["file"], ok, res.get("reason"), res.get("via")))
            if ok:
                ious.append(G._iou(res["frame"], gt))
        else:
            gave = bool(res["has_map"])
            whole = gave and is_fullbleed(res["frame"], res["size"])
            neg.append((r["file"], gave, whole, gt, res.get("reason")))
    hit = sum(1 for _, ok, _, _ in pos if ok)
    print(f"[应给框] {len(pos)} 张，给框 {hit} 张，召回 {hit / max(len(pos), 1):.3f}")
    for f, ok, why, via in pos:
        print(f"   {'✓' if ok else '✗'} {f[:50]:52s} via={via} {why}")
    wrong = [(f, whole, gt, why) for f, gave, whole, gt, why in neg if gave and not whole]
    wholepage = [f for f, gave, whole, gt, why in neg if whole]
    print(f"[应无框] {len(neg)} 张：错给小框 {len(wrong)}、给成整页框 {len(wholepage)}、"
          f"正确不给框 {len(neg) - len(wrong) - len(wholepage)}")
    for f, gave, whole, gt, why in neg:
        verdict = "✗错给小框" if (gave and not whole) else ("△整页框（下游按满版=无图廓处理）" if whole else "✓")
        print(f"   {verdict:34s} {f[:48]:50s} gt={'满版' if gt else '空'} {why}")
    if ious:
        print(f"IoU（给框且 GT 有框的那些）：平均 {sum(ious) / len(ious):.3f}  明细 "
              + ", ".join(f"{v:.3f}" for v in ious))


if __name__ == "__main__":
    main()
