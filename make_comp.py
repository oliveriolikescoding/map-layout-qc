"""造「多幅拼图」正样本：地图 + 柱状/条形图并排的页面。

真实图件里 life / ndvi 都是这种排法（左地图、右两栏图表），
整页混着看图会像报告页，单幅地图的样本覆盖不到，这里补上。
"""
import argparse
import random
from pathlib import Path

from PIL import Image

MAPS = "data/images"
CHARTS = "data_chart/images"
OUT = "data_comp/images"


def fit(img, h):
    w = int(img.width * h / img.height)
    return img.resize((w, h), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    maps = sorted(Path(MAPS).glob("*.jpg"))[:800]
    charts = sorted(Path(CHARTS).glob("*.png"))
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)

    for i in range(args.n):
        m = Image.open(rng.choice(maps)).convert("RGB")
        H = m.height
        if rng.random() < 0.6:  # 右两栏：地图左、图表右
            panels = [fit(Image.open(rng.choice(charts)).convert("RGB"), H) for _ in range(2)]
            W = m.width + sum(p.width for p in panels)
            canvas = Image.new("RGB", (W, H), "white")
            canvas.paste(m, (0, 0))
            x = m.width
            for p in panels:
                canvas.paste(p, (x, 0))
                x += p.width
        else:  # 下两栏：地图上、图表下
            panels = [fit(Image.open(rng.choice(charts)).convert("RGB"), H // 2) for _ in range(2)]
            W = max(m.width, sum(p.width for p in panels))
            H2 = H + max(p.height for p in panels)
            canvas = Image.new("RGB", (W, H2), "white")
            canvas.paste(m, (0, 0))
            x = 0
            for p in panels:
                canvas.paste(p, (x, H))
                x += p.width
        canvas.save(out / f"comp_{i:04d}.jpg", quality=90)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{args.n}", flush=True)
    print("->", out)


if __name__ == "__main__":
    main()
