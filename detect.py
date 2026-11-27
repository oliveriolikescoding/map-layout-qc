# -*- coding: utf-8 -*-
"""FasterRCNN(MobileNetV3-Large-FPN) 迁移训练与推理。

训练：python detect.py --train --epochs 3 --limit 400 --batch 2 --size 400
推理：python detect.py --infer --split test --weights model/best.pt --out build/preds_model_test.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]
NUM_CLASSES = len(CLASSES) + 1


class CocoDet(Dataset):
    def __init__(self, data_dir, split, size, limit=None):
        coco = json.load(open(os.path.join(data_dir, "annotations", f"{split}.json"), encoding="utf-8"))
        self.images = coco["images"][:limit] if limit else coco["images"]
        self.data_dir = data_dir
        self.size = size
        self.ann = {im["id"]: [] for im in self.images}
        for a in coco["annotations"]:
            if a["image_id"] in self.ann:
                self.ann[a["image_id"]].append(a)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        img = Image.open(os.path.join(self.data_dir, im["file_name"])).convert("RGB")
        w0, h0 = img.size
        scale = self.size / min(w0, h0)
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        img = TF.resize(img, [nh, nw])
        img = TF.pil_to_tensor(img).float() / 255.0

        boxes, labels = [], []
        for a in self.ann[im["id"]]:
            x, y, w, h = a["bbox"]
            boxes.append([x * scale, y * scale, (x + w) * scale, (y + h) * scale])
            labels.append(a["category_id"] + 1)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "image_id": torch.tensor([im["id"]]),
        }
        return img, target


def build_model(pretrained=True):
    model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT" if pretrained else None)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, NUM_CLASSES)
    for name, p in model.named_parameters():
        if name.startswith("backbone"):
            p.requires_grad = False
    return model


def collate(batch):
    return tuple(zip(*batch))


def train(args):
    torch.manual_seed(42)
    np.random.seed(42)
    ds = CocoDet(args.data, "train", args.size, args.limit)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True,
                                     collate_fn=collate, num_workers=0)
    model = build_model(True)
    last = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last):
        model.load_state_dict(torch.load(last, map_location="cpu")["model"])
        print("从 last.pt 继续", flush=True)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                          momentum=0.9, weight_decay=5e-4)
    os.makedirs(args.out, exist_ok=True)
    log = []
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for it, (imgs, tgts) in enumerate(dl):
            loss = sum(v for v in model(imgs, tgts).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            if it % 20 == 0:
                print(f"  epoch {epoch+1} iter {it}/{len(dl)} loss {float(loss):.3f} "
                      f"{(time.time()-t0)/max(1,it+1):.2f}s/it", flush=True)
            if args.max_iters and it + 1 >= args.max_iters:
                break
        avg = tot / (it + 1)
        log.append({"epoch": epoch + 1, "loss": round(avg, 4), "iters": it + 1,
                    "seconds": round(time.time() - t0, 1)})
        torch.save({"model": model.state_dict(), "size": args.size}, os.path.join(args.out, "last.pt"))
        if avg < best:
            best = avg
            torch.save({"model": model.state_dict(), "size": args.size}, os.path.join(args.out, "best.pt"))
        print(f"epoch {epoch+1}: avg loss {avg:.4f}, {log[-1]['seconds']}s", flush=True)
    with open(os.path.join(args.out, "train_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=1)


@torch.no_grad()
def infer(args):
    ckpt = torch.load(args.weights, map_location="cpu")
    model = build_model(False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    size = ckpt["size"]

    coco = json.load(open(os.path.join(args.data, "annotations", f"{args.split}.json"), encoding="utf-8"))
    preds = []
    for im in coco["images"]:
        img = Image.open(os.path.join(args.data, im["file_name"])).convert("RGB")
        w0, h0 = img.size
        scale = size / min(w0, h0)
        img = TF.resize(img, [int(round(h0 * scale)), int(round(w0 * scale))])
        x = TF.pil_to_tensor(img).float() / 255.0
        out = model([x])[0]
        for box, lab, sc in zip(out["boxes"], out["labels"], out["scores"]):
            if float(sc) < args.thr:
                continue
            b = [float(v) / scale for v in box]
            preds.append({"image_id": im["id"], "category_id": int(lab) - 1,
                          "bbox": [round(b[0], 1), round(b[1], 1), round(b[2] - b[0], 1), round(b[3] - b[1], 1)],
                          "score": round(float(sc), 4)})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(preds, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{args.split}: {len(coco['images'])} 图，{len(preds)} 个预测 → {args.out}")


@torch.no_grad()
def infer_image(args):
    """单张图推理（无标注），用于真实图件。输出 JSON 到 args.out。"""
    ckpt = torch.load(args.weights, map_location="cpu")
    model = build_model(False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    size = args.infer_size or ckpt["size"]
    img = Image.open(args.image).convert("RGB")
    w0, h0 = img.size
    scale = size / min(w0, h0)
    r = TF.resize(img, [int(round(h0 * scale)), int(round(w0 * scale))])
    x = TF.pil_to_tensor(r).float() / 255.0
    out = model([x])[0]
    dets = []
    for box, lab, sc in zip(out["boxes"], out["labels"], out["scores"]):
        if float(sc) < args.thr:
            continue
        b = [float(v) / scale for v in box]
        dets.append({"category": CLASSES[int(lab) - 1],
                     "bbox": [round(b[0], 1), round(b[1], 1), round(b[2] - b[0], 1), round(b[3] - b[1], 1)],
                     "score": round(float(sc), 4)})
    res = {"file": args.image, "width": w0, "height": h0, "infer_short_side": size,
           "n_boxes": len(dets), "detections": dets}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{os.path.basename(args.image)}: {w0}x{h0}, {len(dets)} 框 → {args.out}")
    for d in sorted(dets, key=lambda d: -d["score"]):
        print("  ", d["category"], d["score"], d["bbox"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="build/preds_model.json")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--weights", default="model/best.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--model-dir", dest="model_dir", default="model")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--image", default="")
    ap.add_argument("--infer-size", type=int, default=0)
    args = ap.parse_args()
    if args.train:
        args.out = args.model_dir
        train(args)
    elif args.infer:
        if args.image:
            infer_image(args)
        else:
            infer(args)
    else:
        raise SystemExit("需要 --train 或 --infer")


if __name__ == "__main__":
    main()
