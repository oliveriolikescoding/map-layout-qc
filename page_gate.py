"""版面闸门：判断一页图件里有没有"有效地图图廓"。

反向对照暴露的问题：检测器只认形状，在纯图表页上会把栅格图块、柱状条、矩阵格子
当成图例 / 指北针 / 比例尺。所以在跑检测之前先过一道几何闸门：

    1. 在暗像素上找长的水平 / 竖直线段（图廓的四条边）；
    2. 能配成"闭合矩形"、面积占比够大的，才算候选图廓；
    3. 矩形内部若还有大量贯穿性的水平线（柱状图的基线、网格线、矩阵分隔线），
       或内部色彩过于单一（纯图表的白底黑字），判为不是地图版面。

只输出判定与图廓框，不做识别。
"""
import numpy as np
from PIL import Image


def _runs(mask_1d, min_len):
    """返回一维布尔数组里长度 ≥ min_len 的连续 True 段 [(start, end)]。"""
    idx = np.flatnonzero(np.diff(np.r_[0, mask_1d.astype(np.int8), 0]) != 0)
    starts, ends = idx[::2], idx[1::2]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


def _lines(mask, axis, min_len):
    """axis=0 找水平线（逐行），axis=1 找竖直线（逐列）。返回 [(位置, 起, 止)]。"""
    arr = mask if axis == 0 else mask.T
    out = []
    for i in range(arr.shape[0]):
        for s, e in _runs(arr[i], min_len):
            out.append((i, s, e))
    return out


def _merge(segs, tol=3):
    """把相邻行/列上的同类线段并成一条线，返回 (位置中心, 起, 止, 行数)。"""
    segs = sorted(segs)
    groups = []
    for pos, s, e in segs:
        placed = False
        for g in groups:
            if abs(g[-1][0] - pos) <= tol and not (e < g[-1][1] - tol or s > g[-1][2] + tol):
                g.append((pos, s, e)); placed = True; break
        if not placed:
            groups.append([(pos, s, e)])
    out = []
    for g in groups:
        out.append((sum(p for p, _, _ in g) / len(g), min(s for _, s, _ in g),
                    max(e for _, _, e in g), len(g)))
    return out


def _pos(cov, thr):
    """覆盖率超阈值的行/列位置，相邻的合成一条。"""
    idx = [i for i, v in enumerate(cov) if v > thr]
    out, run = [], []
    for i in idx:
        if run and i - run[-1] <= 3:
            run.append(i)
        else:
            if run:
                out.append(sum(run) / len(run))
            run = [i]
    if run:
        out.append(sum(run) / len(run))
    return out


def analyze(path, max_side=1100):
    img = Image.open(path).convert("RGB")
    w0, h0 = img.size
    scale = max_side / max(w0, h0)
    if scale < 1:
        img = img.resize((int(round(w0 * scale)), int(round(h0 * scale))))
    W, H = img.size
    g = np.asarray(img.convert("L"))
    dark = g < 200

    row_cov = dark.mean(axis=1)
    col_cov = dark.mean(axis=0)
    hl = [(i, 0, W - 1, 1) for i in _pos(row_cov, 0.38)]
    vl = [(j, 0, H - 1, 1) for j in _pos(col_cov, 0.32)]

    best = None
    for i in range(len(hl)):
        for j in range(i + 1, len(hl)):
            y1, y2 = hl[i][0], hl[j][0]
            if y2 - y1 < 0.22 * H:
                continue
            for a in range(len(vl)):
                for b in range(a + 1, len(vl)):
                    x1, x2 = vl[a][0], vl[b][0]
                    if x2 - x1 < 0.28 * W:
                        continue
                    # 四条边都得覆盖到对方
                    if not (vl[a][1] <= y1 + 4 and vl[a][2] >= y2 - 4):
                        continue
                    if not (vl[b][1] <= y1 + 4 and vl[b][2] >= y2 - 4):
                        continue
                    area = (x2 - x1) * (y2 - y1) / (W * H)
                    if best is None or area > best["area"]:
                        best = {"frame": [x1, y1, x2, y2], "area": area}

    if best is None:
        return {"has_map": False, "reason": "没有闭合的图廓矩形", "frame": None}

    x1, y1, x2, y2 = best["frame"]
    inner = dark[int(y1) + 3:int(y2) - 3, int(x1) + 3:int(x2) - 3]
    fw = x2 - x1
    if inner.size:
        rows_with_long = sum(1 for r in inner if _runs(r, max(10, int(0.55 * fw))))
        axis_density = rows_with_long / inner.shape[0]
    else:
        axis_density = 1.0

    colors = img.crop((int(x1), int(y1), int(x2), int(y2))).quantize(colors=24).getcolors()
    variety = len(colors or [])

    has_map = axis_density < 0.30 and variety >= 10 and best["area"] >= 0.12
    reason = "图廓闭合"
    if axis_density >= 0.30:
        reason = f"框内贯穿性横线过多（{axis_density:.2f}），像图表轴线"
    elif variety < 12:
        reason = f"框内色彩过于单一（{variety} 色）"

    return {"has_map": bool(has_map), "reason": reason,
            "frame": [round(x1 / W, 4), round(y1 / H, 4), round(x2 / W, 4), round(y2 / H, 4)],
            "area_ratio": round(best["area"], 3), "axis_density": round(axis_density, 3),
            "color_variety": variety, "size": [w0, h0]}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+", required=True)
    args = ap.parse_args()
    for p in args.image:
        r = analyze(p)
        print(f"{p.split(chr(92))[-1]}: has_map={r['has_map']} {r['reason']} "
              f"area={r.get('area_ratio')} axis={r.get('axis_density')} colors={r.get('color_variety')}")
