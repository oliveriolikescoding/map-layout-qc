"""页面级闸门：把「整页是不是一张地图版面」当成二分类来学。

几何规则（page_gate.py）在真实图件上不稳——图廓线细、被刻度打断；
混淆矩阵/GradCAM 网格又有闭合外框，规则直接放行。这里换思路：
用现有合成图件（1100 张）当正样本，用本机真实图表页 + 批量造的图表页
当负样本，训一个小分类器，判「整页」而不是判几何。
"""
import argparse
import glob
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

NEG_PAGES = [
    r"C:\Users\kitagawa\Documents\GIS专题\geo-etl-pipeline\docs\fig_district_density.png",
    r"C:\Users\kitagawa\Documents\GIS专题\geo-etl-pipeline\docs\fig_gap_rank.png",
    r"C:\Users\kitagawa\Documents\GIS专题\landuse-cnn\docs\fig_baseline_vs_cnn.png",
    r"C:\Users\kitagawa\Documents\GIS专题\landuse-cnn\docs\fig_confusion.png",
    r"C:\Users\kitagawa\Documents\GIS专题\landuse-cnn\docs\fig_gradcam.png",
    r"C:\Users\kitagawa\Documents\GIS专题\spatial-price-model\docs\fig_cv_gap.png",
    r"C:\Users\kitagawa\Documents\GIS专题\spatial-price-model\docs\fig_residual_map.png",
]

TRAIN_TF = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class PageSet(Dataset):
    """每个样本就是一张整页；负样本靠每页重复抽样来扩充。"""

    def __init__(self, paths, labels, repeats=1, train=True):
        self.items = []
        for p, y in zip(paths, labels):
            k = repeats if y == 0 else 1
            self.items += [(p, y)] * k
        self.tf = TRAIN_TF if train else EVAL_TF

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), torch.tensor(y, dtype=torch.long)


def build_pos(dirs):
    out = []
    for d in dirs:
        out += sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png")))
    return out


def train(args):
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    pos = build_pos(args.pos_dir)
    synth = []
    for d in args.neg_dir or []:
        synth += sorted(glob.glob(os.path.join(d, "*.png")))
    heldout = set(args.holdout)
    tr_neg = [p for p in NEG_PAGES if Path(p).stem not in heldout] + synth
    te_neg = [p for p in NEG_PAGES if Path(p).stem in heldout]
    print(f"正样本 {len(pos)} 页 | 训练负样本 {len(tr_neg)} 页"
          f"（真实 {len(tr_neg) - len(synth)} + 合成图表 {len(synth)}）"
          f" | 留出负样本 {len(te_neg)} 页 | 设备 {dev}", flush=True)

    rng = random.Random(0)
    rng.shuffle(pos)
    n_val = max(20, int(len(pos) * 0.1))
    pos_tr, pos_te = pos[:-n_val], pos[-n_val:]

    repeat = max(1, int(round(len(pos_tr) / max(1, len(tr_neg))))
                 if args.neg_repeat <= 0 else args.neg_repeat)
    ds_tr = PageSet(pos_tr + tr_neg, [1] * len(pos_tr) + [0] * len(tr_neg),
                    repeats=repeat, train=True)
    ds_te_pos = PageSet(pos_te, [1] * len(pos_te), train=False)
    ds_te_neg = PageSet(te_neg, [0] * len(te_neg), train=False)
    print(f"负页每页重复 {repeat} 次 → 训练样本 {len(ds_tr)}", flush=True)

    dl = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=0,
                    pin_memory=(dev == "cuda"), drop_last=True)

    net = models.resnet18(weights="DEFAULT").to(dev)
    net.fc = nn.Linear(net.fc.in_features, 2).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    @torch.no_grad()
    def evaluate():
        net.eval()
        res = {}
        for name, ds in (("pos", ds_te_pos), ("neg", ds_te_neg)):
            if len(ds) == 0:
                res[name] = None
                continue
            dl_e = DataLoader(ds, batch_size=8, num_workers=0)
            truth = 1 if name == "pos" else 0
            hit = tot = 0
            for x, y in dl_e:
                preds = net(x.to(dev)).argmax(1).tolist()
                hit += sum(1 for q in preds if q == truth)
                tot += len(preds)
            res[name] = round(hit / max(1, tot), 4)
        net.train()
        return res

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = -1
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                loss = lossf(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        acc = evaluate()
        print(f"epoch {ep}: loss {tot / max(1, n):.4f} | 留出正页 {acc['pos']} "
              f"| 留出负页 {acc['neg']}", flush=True)
        score = (acc["neg"] or 0) + (acc["pos"] or 0) / 2
        if acc["pos"] is not None and acc["neg"] is not None and score > best:
            best = score
            torch.save(net.state_dict(), out_dir / "best.pt")
    print("done ->", out_dir / "best.pt", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-dir", nargs="+", default=["data/images", "data_real/images", "data_comp/images"])
    ap.add_argument("--neg-dir", nargs="*", default=["data_chart/images"])
    ap.add_argument("--out", default="model_gate")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--neg-repeat", type=int, default=0,
                    help="0 表示按正负样本数量自动配平")
    ap.add_argument("--holdout", nargs="*", default=[],
                    help="留出的负页 stem，例如 fig_confusion fig_gradcam")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
