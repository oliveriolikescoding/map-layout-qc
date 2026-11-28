"""真图框边校验：人工只判「框对不对」，这里量「框边离图面边界几像素」。

**状态：实验性，结果不采用。** 人工看图说 `life_circle_layout` 只差 1 px，
这套剖面法却报 bottom/right +4 px——因为真图大多数**没有画出来的图廓线**，边上是抗锯齿的半透行
与图例色块，剖面法测到的是「内容起点」而不是「框线位置」。真图框边精度目前只能人工判；
自动量法要等「用图面掩膜边界」的版本，记 W17。

先记一条观察：本仓真图大多**没有画出来的图廓线**（NDVI / 生活圈 / DEM 封面都是栅格铺满，
「图廓」＝图面与白页的边界）。所以不能用「找暗线」那套（那是合成渲染器的形态），
改用灰度剖面的**内容起点**：沿每条边在 -6..+6 px 取样、取整行的中位数，
top 边取第一处中位数 < 250 的偏移，bottom 取最后一处，left/right 同理；偏移即偏差。

    python check_frames.py            # 读 build/frame_manual.json 里已核的页
    python check_frames.py --tol 2
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MANUAL = os.path.join(HERE, "build", "frame_manual.json")
IMAGES = os.path.join(HERE, "data_realpages", "images")
WHITE = 250         # 与闸门的「非白」同口径
SPAN = 6


def content_edge(prof, first=True):
    """prof: [(offset, median)]，返回内容起点/终点的偏移；内容没出现则 None。"""
    hits = [d for d, v in prof if v < WHITE]
    if not hits:
        return None
    return min(hits) if first else max(hits)


def profile(gray, x, y, w, h):
    cols = slice(x, x + w)
    rows = slice(y, y + h)
    return {
        "top": [(d, int(np.median(gray[y + d, cols]))) for d in range(-SPAN, SPAN + 1)],
        "bottom": [(d, int(np.median(gray[y + h - 1 + d, cols]))) for d in range(-SPAN, SPAN + 1)],
        "left": [(d, int(np.median(gray[rows, x + d]))) for d in range(-SPAN, SPAN + 1)],
        "right": [(d, int(np.median(gray[rows, x + w - 1 + d]))) for d in range(-SPAN, SPAN + 1)],
    }


def check(path, frame, tol=2):
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.int16)
    H, W = gray.shape
    x, y, w, h = [int(v) for v in frame]
    prof = profile(gray, x, y, w, h)
    res = {}
    for k, lst in prof.items():
        res[k] = content_edge(lst, first=(k in ("top", "left")))
    devs = [abs(v) for v in res.values() if v is not None]
    res["max_dev"] = max(devs) if devs else None
    res["pass"] = res["max_dev"] is not None and res["max_dev"] <= tol
    res["size"] = [W, H]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=int, default=2)
    args = ap.parse_args()
    doc = json.load(open(MANUAL, encoding="utf-8"))
    rows = []
    for p in doc["pages"]:
        if p["status"] in ("无图廓", "已核-误框") or not p.get("proposed_frame"):
            continue
        r = check(os.path.join(IMAGES, p["file"]), p["proposed_frame"], args.tol)
        rows.append((p["file"], p["status"], r))
        edges = " ".join(f"{k}{'' if r[k] is None else f'{r[k]:+d}'}"
                         for k in ("top", "bottom", "left", "right"))
        print(f"{p['file'][:44]:44} {p['status']:10} dev={r['max_dev']} px  {edges:28} "
              f"{'压边' if r['pass'] else '偏出'}")
    ok = sum(1 for _, _, r in rows if r["pass"])
    print(f"\n{ok}/{len(rows)} 张四边都在 ±{args.tol} px 内")
    json.dump([{"file": f, "status": s, **r} for f, s, r in rows],
              open(os.path.join(HERE, "build", "frame_edge_check.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
