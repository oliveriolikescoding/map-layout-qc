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


def pick_device(args):
    """--device auto|cuda|cpu；auto 有卡就用卡，没卡退回 CPU。"""
    want = getattr(args, "device", "auto")
    if want == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if want == "cuda":
        raise SystemExit("--device cuda，但当前 python 环境 torch.cuda.is_available() 为 False")
    return torch.device("cpu")


def describe_device(dev):
    if dev.type == "cuda":
        return f"cuda:{torch.cuda.current_device()} {torch.cuda.get_device_name(0)} / torch {torch.__version__}"
    return f"cpu / torch {torch.__version__}"


def collate(batch):
    return tuple(zip(*batch))


def train(args):
    torch.manual_seed(42)
    np.random.seed(42)
    dev = pick_device(args)
    print(f"device: {describe_device(dev)}", flush=True)
    ds = CocoDet(args.data, "train", args.size, args.limit)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate,
                                     num_workers=args.workers,
                                     pin_memory=bool(getattr(args, "pin", False)) and dev.type == "cuda",
                                     persistent_workers=(args.workers > 0))
    model = build_model(True).to(dev)
    last = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last):
        model.load_state_dict(torch.load(last, map_location=dev)["model"])
        print("从 last.pt 继续", flush=True)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                          momentum=0.9, weight_decay=5e-4)
    use_amp = bool(args.amp) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp:
        print("amp: 开启（fp16 自动混合精度）", flush=True)
    os.makedirs(args.out, exist_ok=True)
    log = []
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for it, (imgs, tgts) in enumerate(dl):
            imgs = [x.to(dev, non_blocking=True) for x in imgs]
            tgts = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in t.items()} for t in tgts]
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = sum(v for v in model(imgs, tgts).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
            if it % 20 == 0:
                print(f"  epoch {epoch+1} iter {it}/{len(dl)} loss {float(loss):.3f} "
                      f"{(time.time()-t0)/max(1,it+1):.2f}s/it", flush=True)
            if args.max_iters and it + 1 >= args.max_iters:
                break
        avg = tot / (it + 1)
        log.append({"epoch": epoch + 1, "loss": round(avg, 4), "iters": it + 1,
                    "seconds": round(time.time() - t0, 1), "device": describe_device(dev)})
        torch.save({"model": model.state_dict(), "size": args.size}, os.path.join(args.out, "last.pt"))
        if avg < best:
            best = avg
            torch.save({"model": model.state_dict(), "size": args.size}, os.path.join(args.out, "best.pt"))
        print(f"epoch {epoch+1}: avg loss {avg:.4f}, {log[-1]['seconds']}s", flush=True)
    if dev.type == "cuda":
        print(f"peak vram: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB", flush=True)
    with open(os.path.join(args.out, "train_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=1)


@torch.no_grad()
def infer(args):
    dev = pick_device(args)
    ckpt = torch.load(args.weights, map_location=dev)
    model = build_model(False)
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()
    size = ckpt["size"]

    coco = json.load(open(os.path.join(args.data, "annotations", f"{args.split}.json"), encoding="utf-8"))
    preds = []
    for im in coco["images"]:
        img = Image.open(os.path.join(args.data, im["file_name"])).convert("RGB")
        w0, h0 = img.size
        scale = size / min(w0, h0)
        img = TF.resize(img, [int(round(h0 * scale)), int(round(w0 * scale))])
        x = (TF.pil_to_tensor(img).float() / 255.0).to(dev)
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
    dev = pick_device(args)
    ckpt = torch.load(args.weights, map_location=dev)
    model = build_model(False)
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()
    size = args.infer_size or ckpt["size"]
    img = Image.open(args.image).convert("RGB")
    w0, h0 = img.size
    scale = size / min(w0, h0)
    r = TF.resize(img, [int(round(h0 * scale)), int(round(w0 * scale))])
    x = (TF.pil_to_tensor(r).float() / 255.0).to(dev)
    out = model([x])[0]
    dets = []
    for box, lab, sc in zip(out["boxes"], out["labels"], out["scores"]):
        if float(sc) < args.thr:
            continue
        b = [float(v) / scale for v in box]
        dets.append({"category": CLASSES[int(lab) - 1],
                     "bbox": [round(b[0], 1), round(b[1], 1), round(b[2] - b[0], 1), round(b[3] - b[1], 1)],
                     "score": round(float(sc), 4)})
    if args.ocr_text:
        dets = attach_ocr_text(args, dets, w0, h0)
    gate = None
    if args.page_gate:
        dets, gate = apply_page_gate(args, dets, w0, h0)
    res = {"file": args.image, "width": w0, "height": h0, "infer_short_side": size,
           "ocr_text": args.ocr_text, "page_gate": gate, "n_boxes": len(dets), "detections": dets}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{os.path.basename(args.image)}: {w0}x{h0}, {len(dets)} 框 → {args.out}")
    for d in sorted(dets, key=lambda d: -d["score"]):
        print("  ", d["category"], d["score"], d["bbox"])


@torch.no_grad()
def infer_tiles(args):
    """分块推理：整图 + k×k 重叠切块，各自缩到短边 size，映射回原图后按类做 NMS 合并。
    用于分辨率远大于训练域的图件（多面板拼图、A4 大图）。"""
    dev = pick_device(args)
    ckpt = torch.load(args.weights, map_location=dev)
    model = build_model(False)
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()
    size = args.infer_size or ckpt["size"]
    img = Image.open(args.image).convert("RGB")
    w0, h0 = img.size
    k = max(1, args.tiles)
    boxes, labels, scores = [], [], []

    def run(crop, ox, oy):
        sf = size / min(crop.size)
        r = TF.resize(crop, [int(round(crop.size[1] * sf)), int(round(crop.size[0] * sf))])
        out = model([(TF.pil_to_tensor(r).float() / 255.0).to(dev)])[0]
        for b, l, sc in zip(out["boxes"], out["labels"], out["scores"]):
            if float(sc) < args.thr:
                continue
            boxes.append([float(b[0]) / sf + ox, float(b[1]) / sf + oy,
                          float(b[2]) / sf + ox, float(b[3]) / sf + oy])
            labels.append(int(l)); scores.append(float(sc))

    run(img, 0, 0)
    if k > 1:
        tw, th = w0 / k, h0 / k
        ov = 0.12
        for i in range(k):
            for j in range(k):
                x0 = max(0, int(i * tw - tw * ov)); x1 = min(w0, int((i + 1) * tw + tw * ov))
                y0 = max(0, int(j * th - th * ov)); y1 = min(h0, int((j + 1) * th + th * ov))
                run(img.crop((x0, y0, x1, y1)), x0, y0)

    keep = []
    if boxes:
        t_b = torch.tensor(boxes); t_l = torch.tensor(labels); t_s = torch.tensor(scores)
        for c in sorted(set(labels)):
            idx = (t_l == c).nonzero(as_tuple=True)[0]
            sel = idx[torchvision.ops.nms(t_b[idx], t_s[idx], 0.45)]
            for q in sel.tolist():
                bx = t_b[q].tolist()
                keep.append({"category": CLASSES[c - 1],
                             "bbox": [round(bx[0], 1), round(bx[1], 1),
                                      round(bx[2] - bx[0], 1), round(bx[3] - bx[1], 1)],
                             "score": round(float(t_s[q]), 4)})
    # 同类包含去重：整条比例尺与它的半段、整块图例与它的一半，只留大框
    if keep:
        keep.sort(key=lambda d: -d["bbox"][2] * d["bbox"][3])
        drop = set()
        for i, a in enumerate(keep):
            ax, ay, aw, ah = a["bbox"]
            for j, b in enumerate(keep):
                if i == j or j in drop or a["category"] != b["category"]:
                    continue
                bx, by, bw, bh = b["bbox"]
                ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
                iy = max(0, min(ay + ah, by + bh) - max(ay, by))
                inter = ix * iy
                if inter > 0.75 * (bw * bh):
                    drop.add(j)
        keep = [d for k, d in enumerate(keep) if k not in drop]
    # 类形状约束：指北针是竖长三角（高/宽 >= 0.7），比例尺是横长条（宽/高 >= 2.0）。
    # 实测误报就是「把黑白比例尺认成指北针」（高/宽 0.5 左右），这条按几何直接掐掉。
    if keep:
        keep = [d for d in keep
                if not (d["category"] == "north" and d["bbox"][2] > 0
                        and d["bbox"][3] / d["bbox"][2] < 0.7)
                and not (d["category"] == "scalebar" and d["bbox"][3] > 0
                         and d["bbox"][2] / d["bbox"][3] < 2.0)]
    keep.sort(key=lambda d: -d["score"])
    if args.merge_text:  # 同一行文字被分块切碎时，按「同高、水平相邻」合并
        for cls in ("caption", "note"):
            changed = True
            while changed:
                changed = False
                group = [d for d in keep if d["category"] == cls]
                for i in range(len(group)):
                    for j in range(i + 1, len(group)):
                        a, b = group[i]["bbox"], group[j]["bbox"]
                        ya0, ya1 = a[1], a[1] + a[3]; yb0, yb1 = b[1], b[1] + b[3]
                        ov = min(ya1, yb1) - max(ya0, yb0)
                        if ov < 0.55 * min(a[3], b[3]):
                            continue
                        gap = max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]))
                        if gap > 0.10 * w0:
                            continue
                        x0 = min(a[0], b[0]); x1 = max(a[0] + a[2], b[0] + b[2])
                        y0 = min(ya0, yb0); y1 = max(ya1, yb1)
                        group[i]["bbox"] = [x0, y0, x1 - x0, y1 - y0]
                        group[i]["score"] = max(group[i]["score"], group[j]["score"])
                        keep.remove(group[j])
                        group.pop(j)
                        changed = True
                        break
                    if changed:
                        break
    if args.ocr_text:
        keep = attach_ocr_text(args, keep, w0, h0)
    gate = None
    if args.page_gate:
        keep, gate = apply_page_gate(args, keep, w0, h0)
    res = {"file": args.image, "width": w0, "height": h0, "infer_short_side": size,
           "tiles": k, "ocr_text": args.ocr_text, "page_gate": gate,
           "n_boxes": len(keep), "detections": keep}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{os.path.basename(args.image)}: {w0}x{h0}, {k}x{k} 分块, {len(keep)} 框 → {args.out}")
    for d in keep[:12]:
        print("  ", d["category"], d["score"], d["bbox"])


def attach_ocr_text(args, dets, width, height):
    """用 OCR 行检测补齐图题 / 图注：文字类要素交给 OCR，检测器只留块状要素。"""
    import text_layout
    rows = text_layout.ocr_rows(args.image)
    layout, _ = text_layout.classify(rows)
    ocr_boxes = text_layout.to_boxes(layout, width, height)
    ocr_classes = {b["category"] for b in ocr_boxes}
    dets = [d for d in dets if not (d["category"] in ocr_classes and d.get("source") != "ocr")]
    dets.extend(ocr_boxes)
    return dets


def apply_page_gate(args, dets, width, height):
    """版面闸门。--gate-impl 选实现：
        cls   分类器版（默认）：p_map < thr 时一个框都不出；
        frame 框级版：先判图廓，再把落在图廓外的框裁掉 / 丢掉（框内家具才算数）；
        both  两版都跑，都判是地图才继续。
    返回的是**扁平**的 gate 字典（顶层一定有 has_map / p_map 或 frame），
    这样 figure_doctor 之类下游不用区分实现。
    """
    impl = getattr(args, "gate_impl", "cls")
    out = {"impl": impl}
    if impl in ("cls", "both"):
        import page_gate_cls
        c = page_gate_cls.analyze(args.image, thr=getattr(args, "gate_thr", 0.25))
        out["cls_p_map"], out["cls_has_map"] = c["p_map"], c["has_map"]
        out["p_map"] = c["p_map"]
        out["thr"] = c.get("thr", getattr(args, "gate_thr", 0.25))
        if not c["has_map"]:
            out.update({"has_map": False, "reason": "分类器判为非地图页"})
            return [], out
    if impl in ("frame", "both"):
        import page_gate_frame
        fr = page_gate_frame.analyze(args.image, panels=bool(getattr(args, "gate_panels", False)))
        out.update({k: fr[k] for k in ("has_map", "frame", "reason", "via", "area_ratio",
                                       "axis_density", "colors", "edge_strength", "panels",
                                       "panels_n") if k in fr})
        if "p_map" not in out:
            out["p_map"] = None            # 框级版不给概率，只给判据
        if not fr["has_map"]:
            return [], out
        slides = fr.get("panels") or ([fr["frame"]] if fr["frame"] else [])
        if slides and getattr(args, "gate_clip", False):
            dets = clip_to_slides(dets, slides)
    out["has_map"] = True
    return dets, out


def clip_to_slides(dets, slides, slack=6):
    """只留中心落在某个图廓（或面板）里的框，并把框裁到图廓边界内。"""
    out = []
    for d in dets:
        x, y, w, h = d["bbox"]
        cx, cy = x + w / 2, y + h / 2
        for sx, sy, sw, sh in slides:
            if sx - slack <= cx <= sx + sw + slack and sy - slack <= cy <= sy + sh + slack:
                x1, x2 = max(x, sx), min(x + w, sx + sw)
                y1, y2 = max(y, sy), min(y + h, sy + sh)
                if x2 - x1 > 0.3 * w and y2 - y1 > 0.3 * h:
                    d = dict(d, bbox=[x1, y1, x2 - x1, y2 - y1])
                    out.append(d)
                break
    return out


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
    ap.add_argument("--tiles", type=int, default=0)
    ap.add_argument("--merge-text", dest="merge_text", action="store_true")
    ap.add_argument("--ocr-text", dest="ocr_text", action="store_true")
    ap.add_argument("--page-gate", dest="page_gate", action="store_true")
    ap.add_argument("--gate-impl", dest="gate_impl", default="cls", choices=["cls", "frame", "both"],
                    help="闸门实现：cls 分类器（默认）/ frame 框级几何 / both 两版都过")
    ap.add_argument("--gate-thr", dest="gate_thr", type=float, default=0.25, help="cls 闸门阈值")
    ap.add_argument("--gate-panels", dest="gate_panels", action="store_true", help="拼图页按面板各裁各的")
    ap.add_argument("--gate-clip", dest="gate_clip", action="store_true", help="把框裁进图廓（frame 闸门）")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="auto 有卡用卡")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader 进程数，>0 时需能 pickle 数据集")
    ap.add_argument("--amp", action="store_true", help="fp16 自动混合精度（仅 cuda 生效）")
    ap.add_argument("--pin", action="store_true", help="DataLoader 锁页内存（提交内存紧张时会失败，默认关）")
    args = ap.parse_args()
    if args.train:
        args.out = args.model_dir
        train(args)
    elif args.infer:
        if args.image and args.tiles > 1:
            infer_tiles(args)
        elif args.image:
            infer_image(args)
        else:
            infer(args)
    else:
        raise SystemExit("需要 --train 或 --infer")


if __name__ == "__main__":
    main()

