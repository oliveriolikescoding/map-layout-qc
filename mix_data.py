"""把两个数据目录的训练集合并成一个，供混域训练用。

图像用硬链接（Windows 上 os.link 同卷可用），不复制像素；标注 id / image_id 统一改号，
避免两个目录的 train_0000 撞号。只处理 train 划分，val / test 仍用原目录。

用法：
    python mix_data.py --base data --extra data_real --out data_mix
"""
import argparse
import json
import os


def load(split_json):
    with open(split_json, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data")
    ap.add_argument("--extra", default="data_real")
    ap.add_argument("--out", default="data_mix")
    ap.add_argument("--split", default="train")
    ap.add_argument("--extra-prefix", default="real_")
    args = ap.parse_args()

    images, anns = [], []
    for tag, root, prefix in (("base", args.base, ""), ("extra", args.extra, args.extra_prefix)):
        coco = load(os.path.join(root, "annotations", f"{args.split}.json"))
        id_map = {}
        for im in coco["images"]:
            new_name = prefix + os.path.basename(im["file_name"])
            src = os.path.join(root, im["file_name"])
            dst_dir = os.path.join(args.out, "images")
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, new_name)
            if not os.path.exists(dst):
                os.link(src, dst)
            new_id = len(images)
            id_map[im["id"]] = new_id
            images.append({"id": new_id, "file_name": f"images/{new_name}",
                           "width": im["width"], "height": im["height"], "source": tag})
        for a in coco["annotations"]:
            anns.append({"id": len(anns) + 1, "image_id": id_map[a["image_id"]],
                         "category_id": a["category_id"], "bbox": a["bbox"],
                         "area": a.get("area", round(a["bbox"][2] * a["bbox"][3], 1)), "iscrowd": 0})

    coco = {
        "info": {"description": "map layout elements (synthetic base + real-style)", "version": "1.1"},
        "images": images, "annotations": anns,
        "categories": load(os.path.join(args.base, "annotations", f"{args.split}.json"))["categories"],
    }
    os.makedirs(os.path.join(args.out, "annotations"), exist_ok=True)
    with open(os.path.join(args.out, "annotations", f"{args.split}.json"), "w", encoding="utf-8") as fh:
        json.dump(coco, fh, ensure_ascii=False)
    print(f"{args.out}: {len(images)} 图 / {len(anns)} 框（{args.split}）")


if __name__ == "__main__":
    main()
