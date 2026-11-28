"""图廓框标注集（W16 · A 轨第一步）。

口径（`21-第十四周周计划.md` 四之五前的口径表）：
    图廓框 = 主图幅轴框（含图廓内全部家具，不含图题/图注）；拼图页每个面板各一框。
    合成 800 + 拟真 20：由渲染器直出（`ax.get_window_extent` 换像素、y 轴翻转）；
    真实页：人工标，本脚本只负责收进同一格式。

做法：不覆盖 `data/`，把渲染落进临时目录，只为拿渲染器手里的轴框。
产出：
    data_frame/annotations/{train,val,test}.json   COCO 结构，单类 frame（id=6）
    data_frame/fakereal.json                       拟真 20 张的图廓框
    build/frame_data.json                          规模与每源统计

    python make_frame_annots.py --synth
    python make_frame_annots.py --fakereal
"""
import argparse
import glob
import json
import os
import shutil
import tempfile

import make_data
import make_realpage

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data_frame")
SPLITS = [("train", 600, 42), ("val", 100, 7), ("test", 100, 13)]


def coco_from_metas(metas, split):
    """把 render_one 的 meta 收成 COCO：images / annotations / categories。"""
    images, anns = [], []
    for i, m in enumerate(metas):
        iid = {"train": 1, "val": 100001, "test": 200001}[split] + i
        images.append({"id": iid, "file_name": m["file"], "width": m["width"], "height": m["height"]})
        f = m.get("frame")
        if not f or f[2] <= 0 or f[3] <= 0:
            continue
        anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 6,
                     "bbox": f, "area": round(f[2] * f[3], 1), "iscrowd": 0,
                     "source": "renderer"})
    return {"info": {"description": "map frame boxes (W16 frame gate)"},
            "images": images, "annotations": anns,
            "categories": [{"id": 6, "name": "frame"}]}


def build_synth(limit=None):
    boundaries = make_data.load_boundaries(os.path.join(HERE, "data", "raw", "四川省.geojson"))
    values = make_data.load_values(os.path.join(HERE, "data", "raw", "四川人口.csv"))
    tmp = tempfile.mkdtemp(prefix="frame_synth_")
    os.makedirs(os.path.join(OUT, "annotations"), exist_ok=True)
    stats = {}
    try:
        for split, n, seed in SPLITS:
            metas = []
            for i in range(n if limit is None else min(n, limit)):
                metas.append(make_data.render_one(i, split, seed, boundaries, values, tmp))
            doc = coco_from_metas(metas, split)
            with open(os.path.join(OUT, "annotations", f"{split}.json"), "w", encoding="utf-8") as fh:
                json.dump(doc, fh, ensure_ascii=False)
            stats[split] = {"images": len(doc["images"]), "frames": len(doc["annotations"]),
                            "seed": seed}
            print(f"{split}: {len(doc['images'])} 图 / {len(doc['annotations'])} 图廓框")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return stats


def build_fakereal():
    rows = []
    tmp = tempfile.mkdtemp(prefix="frame_fake_")
    try:
        for seed in range(100, 120):
            name, w, h, dets, meta = make_realpage.render(seed, tmp)
            rows.append({"id": name, "file": f"data_fakereal/images/{name}.png",
                         "width": w, "height": h, "frame": meta["frame"],
                         "legend_inside": meta["legend_inside"], "n_class": meta["n_class"]})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(os.path.join(OUT, "fakereal.json"), "w", encoding="utf-8") as fh:
        json.dump({"images": rows}, fh, ensure_ascii=False, indent=1)
    print(f"拟真: {len(rows)} 图廓框")
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--fakereal", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="每 split 只渲前 N 张（调试用）")
    args = ap.parse_args()
    if not args.synth and not args.fakereal:
        args.synth = args.fakereal = True

    os.makedirs(OUT, exist_ok=True)
    build = {"generated_at": None, "sources": {}}
    if args.synth:
        build["sources"]["synth"] = build_synth(args.limit or None)
    if args.fakereal:
        build["sources"]["fakereal"] = {"images": build_fakereal(),
                                       "seeds": "100-119"}

    real = sorted(glob.glob(os.path.join(HERE, "data_realmap", "images", "*.png")))
    build["sources"]["real"] = {"images": len(real),
                                "files": [os.path.basename(p) for p in real],
                                "note": "留作留出，不进训练；标注见 build/frame_manual.json"}
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    with open(os.path.join(HERE, "build", "frame_data.json"), "w", encoding="utf-8") as fh:
        json.dump(build, fh, ensure_ascii=False, indent=1)
    print("→ build/frame_data.json")


if __name__ == "__main__":
    main()
