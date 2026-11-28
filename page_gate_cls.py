"""版面闸门（分类器版）：判整页是不是地图版面。

用法：
    python page_gate_cls.py --image a.png b.jpg c.png
输出每页的 p_map（0–1），>= --thr 视为地图版面。
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

WEIGHTS = "model_gate/best.pt"
TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

_model = None
_dev = "cuda" if torch.cuda.is_available() else "cpu"


def load(path=WEIGHTS):
    global _model
    if _model is None:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"闸门权重不存在：{path}（不入仓，先跑 python gate_cls.py --epochs 8 重训）")
        net = models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 2)
        net.load_state_dict(torch.load(path, map_location=_dev))
        net.eval().to(_dev)
        _model = net
    return _model


@torch.no_grad()
def p_map(path, model=None, dev=_dev):
    net = model or load()
    img = Image.open(path).convert("RGB")
    x = TF(img).unsqueeze(0).to(dev)
    prob = net(x).softmax(1)[0, 1]
    return float(prob)


@torch.no_grad()
def p_map_img(img, model=None, dev=_dev):
    """直接给 PIL 图打分（框级闸门要拿裁出来的框去问模型，不必落临时文件）。"""
    net = model or load()
    x = TF(img.convert("RGB")).unsqueeze(0).to(dev)
    return float(net(x).softmax(1)[0, 1])


@torch.no_grad()
def p_map_tiles(path, k=2, model=None, dev=_dev):
    """多幅拼图页：整页可能一半是地图一半是柱状图，按块判再取最大值。"""
    net = model or load()
    img = Image.open(path).convert("RGB")
    W, H = img.size
    ps = []
    for i in range(k):
        for j in range(k):
            box = (int(j * W / k), int(i * H / k), int((j + 1) * W / k), int((i + 1) * H / k))
            x = TF(img.crop(box)).unsqueeze(0).to(dev)
            ps.append(float(net(x).softmax(1)[0, 1]))
    return ps


def analyze(path, thr=0.25, tiles=0, fallback=False):
    if tiles <= 1:
        p = p_map(path)
        res = {"file": str(path), "has_map": p >= thr, "p_map": round(p, 4),
               "thr": thr, "tiles": 0, "fallback": None}
        if not res["has_map"] and fallback:
            import page_gate
            geo = page_gate.analyze(path)
            res["fallback"] = {"has_map": geo["has_map"], "area": geo.get("area_ratio"),
                               "colors": geo.get("color_variety")}
            res["has_map"] = bool(geo["has_map"])
        return res
    ps = p_map_tiles(path, tiles)
    p = max(ps)
    return {"file": str(path), "has_map": p >= thr, "p_map": round(p, 4),
            "thr": thr, "tiles": tiles, "tile_probs": [round(q, 3) for q in ps]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--thr", type=float, default=0.25)
    ap.add_argument("--tiles", type=int, default=0,
                    help=">1 时按 k×k 切块判，取最大概率（用于多幅拼图页）")
    ap.add_argument("--fallback", action="store_true",
                    help="开启几何图廓兜底（默认关闭，实测会放回图表页）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = []
    for p in args.image:
        r = analyze(p, args.thr, args.tiles, args.fallback)
        res.append(r)
        fb = r.get("fallback")
        extra = f" | 兜底 area={fb['area']} colors={fb['colors']}" if fb else ""
        print(f"{Path(p).name}: has_map={r['has_map']} p_map={r['p_map']:.4f}{extra}")
    if args.out:
        json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
