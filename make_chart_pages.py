"""造「图表页」负样本：给版面闸门喂一批不像地图的页面。

闸门靠一张分类器判整页，但本机真图表页只有 7 张，类别太少会直接背答案。
这里用 matplotlib 批量造柱状/折线/散点/热力/饼图等页面，连图题图注都照
真实图件的写法排上，让负样本的「版式气候」接近真实工作流里的图表页。
"""
import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

KINDS = ["bar", "barh", "line", "scatter", "heatmap", "hist", "box", "pie", "multi",
         "grouped", "area", "table"]
FONTS = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
         "C:/Windows/Fonts/simsun.ttc"]
CAPTION = ["图{n} {name}分布对比", "图{n} {name}指标变化趋势",
           "图{n} {name}模型误差对比", "图{n} {name}分区统计结果"]
NAMES = ["各区县人口", "网格降雨", "坡向分级", "土地利用面积", "道路密度",
         "NDVI 均值", "建筑高度", "热岛强度", "服务可达性", "污染指数"]
NOTE = ["注：样本量 n={n}，单位：万元；数据来源：本地统计年鉴，图件为示意性图表。",
        "注：误差线为标准差，显著性水平 0.05；样本按行政区聚合，缺失值已剔除。",
        "注：横轴为分类等级，纵轴为面积占比；统计口径与上一图件一致，不作外推。"]


def setup(font_path, size=11):
    fp = Path(font_path)
    if fp.exists():
        font_manager.fontManager.addfont(str(fp))
        name = font_manager.FontProperties(fname=str(fp)).get_name()
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = size


def draw(kind, rng):
    fig, ax = plt.subplots(figsize=(rng.uniform(9, 15), rng.uniform(5.5, 9.5)), dpi=150)
    n = rng.randint(5, 14)
    x = np.arange(n)
    y = np.random.normal(50, 18, n).round(1)
    label = NAMES[rng.randrange(len(NAMES))]

    if kind == "bar":
        ax.bar(x, y, color=plt.cm.Blues(rng.uniform(0.35, 0.7)))
        ax.set_xticks(x)
    elif kind == "barh":
        ax.barh(x, y, color=plt.cm.Oranges(rng.uniform(0.35, 0.7)))
    elif kind == "line":
        ax.plot(x, y, marker="o", lw=2)
        ax.plot(x, y + np.random.normal(0, 8, n), marker="s", lw=2)
    elif kind == "scatter":
        ax.scatter(np.random.uniform(0, 100, 60), np.random.uniform(0, 100, 60), s=np.random.uniform(10, 60, 60))
    elif kind == "heatmap":
        m = np.random.uniform(0, 1, (n, n))
        im = ax.imshow(m, cmap=rng.choice(["viridis", "Blues", "YlOrRd"]))
        fig.colorbar(im, ax=ax)
        ax.set_xticks([])
        ax.set_yticks([])
    elif kind == "hist":
        ax.hist(np.random.normal(0, 1, 400), bins=rng.randint(10, 40))
    elif kind == "box":
        ax.boxplot([np.random.normal(rng.uniform(0, 6), 1, 40) for _ in range(rng.randint(3, 6))])
    elif kind == "pie":
        ax.pie(np.random.uniform(1, 9, rng.randint(3, 7)), autopct="%1.0f%%")
    elif kind == "multi":
        fig.clf()
        axs = fig.subplots(2, 2)
        for a in axs.ravel():
            a.plot(np.arange(8), np.random.normal(0, 3, 8))
        ax = axs[0][0]
    elif kind == "grouped":
        w = 0.38
        ax.bar(x - w / 2, y, w, label="2020")
        ax.bar(x + w / 2, y * rng.uniform(0.9, 1.3), w, label="2025")
        ax.legend()
    elif kind == "area":
        ax.stackplot(x, [np.abs(np.random.normal(20, 8, n)) for _ in range(3)])
    elif kind == "table":
        ax.axis("off")
        cells = np.round(np.random.uniform(0, 100, (rng.randint(3, 7), 4)), 1)
        ax.table(cellText=cells, loc="center", cellLoc="center")
        ax.set_title(label)

    if kind not in ("pie", "table", "heatmap"):
        ax.set_xlabel("分类 / 等级")
        ax.set_ylabel("数值")
        ax.set_title(f"{label}统计对比")
    ax.grid(rng.random() < 0.5, alpha=0.3)
    return fig, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_chart")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out) / "images"
    out.mkdir(parents=True, exist_ok=True)

    for i in range(args.n):
        setup(FONTS[rng.randrange(len(FONTS))], size=rng.uniform(9, 13))
        kind = KINDS[rng.randrange(len(KINDS))]
        fig, label = draw(kind, rng)
        cap = CAPTION[rng.randrange(len(CAPTION))].format(n=rng.randint(1, 9), name=label)
        note = NOTE[rng.randrange(len(NOTE))].format(n=rng.randint(20, 800))
        fig.text(0.5, 0.035, cap, ha="center", fontsize=12)
        fig.text(0.12, 0.005, note, fontsize=8)
        fig.subplots_adjust(bottom=0.20)
        fig.savefig(out / f"chart_{i:04d}.png", dpi=150, facecolor="white")
        plt.close(fig)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{args.n}", flush=True)
    print("->", out)


if __name__ == "__main__":
    main()
