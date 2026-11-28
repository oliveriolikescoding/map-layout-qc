"""闸门分类器重训：把自家真图页加进训练集。

W16 实测到的分布问题：原权重（只用合成图件训）对合成页 p_map≈1.00，
对本仓 14 张真图页只给 0.98 里的少数、多数 < 0.1（`coverage_map` 0.088、整窗截图 0.02、
晕渲 0.002），也就是在自家产品图上直接失效。不是阈值问题，是训练集里没有这种版式。

本脚本只做一件事：真图进训练集，其余照抄 `gate_cls.py`（resnet18 / 224 / 同样的增强）。
真图规模只有 23 页（14 地图 + 2 海报 + 9 图表），按文件名排序奇偶切训练/留出，
留出集很小，报出来的比例只当方向性证据。

    python gate_cls_real.py                       # 默认打到 model_gate/real_v2.pt
    python gate_cls_real.py --epochs 4 --out model_gate/real_v2.pt
    python -m gate_cls_real --no-real             # 消融：只用合成集，用来对照
"""
import argparse
import glob
import json
import os
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from gate_cls import PageSet

HERE = os.path.dirname(os.path.abspath(__file__))


def paths_of(d, pats=("*.png", "*.jpg")):
    out = []
    for p in pats:
        out += sorted(glob.glob(os.path.join(HERE, d, p)))
    return out


def real_sets():
    """真图按 manifest 的 kind 分正负，再按奇偶切开。"""
    doc = json.load(open(os.path.join(HERE, "build", "realpages.json"), encoding="utf-8"))
    pos, neg = [], []
    for r in doc["rows"]:
        if not r.get("file"):
            continue
        p = os.path.join(HERE, "data_realpages", "images", r["file"])
        (pos if r["kind"] in ("map", "poster") else neg).append(p)
    pos.sort()
    neg.sort()
    return ([p for i, p in enumerate(pos) if i % 2 == 0], [p for i, p in enumerate(pos) if i % 2 == 1],
            [p for i, p in enumerate(neg) if i % 2 == 0], [p for i, p in enumerate(neg) if i % 2 == 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="model_gate/real_v2.pt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-real", action="store_true", help="消融：不加真图")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    p_tr, p_te, n_tr, n_te = real_sets()
    if args.no_real:
        p_tr = [p for p in p_tr if os.path.basename(p).startswith("test_")][:0]
        n_tr = []
    pos_syn = [p for p in paths_of("data/images") if os.path.basename(p).startswith("train_")]
    pos_misc = paths_of("data_fakereal/images") + paths_of("data_realmap/images")
    pos_test = [p for p in paths_of("data/images") if os.path.basename(p).startswith("test_")]
    neg_syn = paths_of("data_chart/images")

    pos_tr_all = pos_syn + pos_misc + p_tr
    neg_tr_all = neg_syn + n_tr
    print(f"训练 正 {len(pos_tr_all)}（合成 {len(pos_syn)} + 拟真/旧真 {len(pos_misc)} + 新真图 {len(p_tr)}）"
          f" | 负 {len(neg_tr_all)}（合成图表 {len(neg_syn)} + 真图 {len(n_tr)}）", flush=True)

    repeat = max(1, round(len(pos_tr_all) / max(1, len(neg_tr_all))))
    ds = PageSet(pos_tr_all + neg_tr_all, [1] * len(pos_tr_all) + [0] * len(neg_tr_all),
                 repeats=repeat, train=True)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=0, drop_last=True)

    eval_sets = {"合成test(正)": (pos_test, 1), "真图留出(正)": (p_te, 1),
                 "真图留出(负)": (n_te, 0), "合成图表300(负)": (neg_syn, 0)}
    ds_eval = {k: PageSet(v[0], [v[1]] * len(v[0]), train=False) for k, v in eval_sets.items()}

    net = models.resnet18(weights="DEFAULT").to(dev)
    net.fc = nn.Linear(net.fc.in_features, 2).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    @torch.no_grad()
    def ev():
        net.eval()
        out = {}
        for name, dset in ds_eval.items():
            hit = tot = 0
            for i in range(0, len(dset), 8):
                idx = range(i, min(i + 8, len(dset)))
                xs = torch.stack([dset[j][0] for j in idx]).to(dev)
                ys = [dset[j][1].item() for j in idx]
                preds = net(xs).argmax(1).tolist()
                hit += sum(1 for q, y in zip(preds, ys) if q == y)
                tot += len(ys)
            out[name] = round(hit / max(1, tot), 3)
        net.train()
        return out

    print("初始化：", ev(), flush=True)
    for ep in range(1, args.epochs + 1):
        tot = n = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                loss = lossf(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        print(f"epoch {ep}: loss {tot / max(1, n):.4f} | {ev()}", flush=True)

    torch.save(net.state_dict(), os.path.join(HERE, args.out))
    print("→", args.out, flush=True)


if __name__ == "__main__":
    main()
