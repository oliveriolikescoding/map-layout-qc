# -*- coding: utf-8 -*-
"""结果图（RV-16）：四栏——每类 AP@0.5、漏检率、误检率、训练损失。"""
import json

import numpy as np
import matplotlib.pyplot as plt

import fontkit

fontkit.setup()
CLASSES = ["caption", "legend", "scalebar", "north", "colorbar", "note"]
CN = {"caption": "图题", "legend": "图例", "scalebar": "比例尺",
      "north": "指北针", "colorbar": "色标", "note": "图注"}
C_RULE = "#c6dbef"
C_MODEL = "#08519c"

rule = json.load(open("build/eval_rule_test.json", encoding="utf-8"))
model = json.load(open("build/eval_model_test.json", encoding="utf-8"))
log = json.load(open("model/train_log.json", encoding="utf-8"))

fig = plt.figure(figsize=(11.69, 8.27), dpi=200)
ax1 = fig.add_axes([0.085, 0.660, 0.385, 0.295])
ax2 = fig.add_axes([0.570, 0.660, 0.385, 0.295])
ax3 = fig.add_axes([0.085, 0.300, 0.385, 0.295])
ax4 = fig.add_axes([0.570, 0.300, 0.385, 0.295])

x = np.arange(len(CLASSES))
w = 0.34


def get(src, key):
    return [(src["classes"][c][key] or 0) for c in CLASSES]


def style(ax, yticks, ymax, ylabel):
    ax.set_xticks(x)
    ax.set_xticklabels([CN[c] for c in CLASSES], fontsize=8.5)
    ax.set_yticks(yticks)
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.55, len(CLASSES) - 0.45)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, color="#bbbbbb")
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def bars(ax, a_vals, b_vals, fmt, ymax):
    ax.bar(x - w / 2, a_vals, w, color=C_RULE, edgecolor="#404040", linewidth=0.4)
    ax.bar(x + w / 2, b_vals, w, color=C_MODEL, edgecolor="#404040", linewidth=0.4)
    for i, (a, b) in enumerate(zip(a_vals, b_vals)):
        for pos, v in ((i - w / 2, a), (i + w / 2, b)):
            if v <= 0:
                continue
            ax.text(pos, v + ymax * 0.018, fmt.format(v), ha="center", va="bottom", fontsize=6.2)


style(ax1, np.arange(0, 1.01, 0.2), 1.15, "AP@0.5")
bars(ax1, get(rule, "ap50"), get(model, "ap50"), "{:.2f}", 1.15)
ax1.set_yticklabels([f"{t:.1f}" for t in ax1.get_yticks()], fontsize=8.5)
ax1.set_title("（a）每类 AP@0.5", fontsize=9.5)

style(ax2, np.arange(0, 101, 20), 105, "漏检率（%）")
bars(ax2, [v * 100 for v in get(rule, "missing_rate")],
     [v * 100 for v in get(model, "missing_rate")], "{:.0f}", 105)
ax2.set_title("（b）应有而未被检出", fontsize=9.5)

style(ax4, np.arange(0, 101, 20), 105, "误检率（%）")
bars(ax4, [v * 100 for v in get(rule, "fp_image_rate")],
     [v * 100 for v in get(model, "fp_image_rate")], "{:.0f}", 105)
ax4.set_title("（d）本无该类却报出框的图占比", fontsize=9.5)

loss = [e["loss"] for e in log]
ax3.plot(range(1, len(loss) + 1), loss, marker="o", markersize=3.4, linewidth=1.0, color="#08519c")
ax3.set_xlabel("训练轮次（每轮 200 步）", fontsize=8.5)
ax3.set_ylabel("平均损失")
ax3.set_xticks(range(1, len(loss) + 1))
ax3.grid(linestyle=":", linewidth=0.5, color="#bbbbbb")
ax3.set_axisbelow(True)
for s in ax3.spines.values():
    s.set_linewidth(0.6)
for i, v in enumerate(loss):
    ax3.annotate(f"{v:.3f}", (i + 1, v), textcoords="offset points", xytext=(0, 8),
                 ha="center", fontsize=6.5)
ax3.set_title("（c）训练损失", fontsize=9.5)
ax3.set_ylim(min(loss) - 0.012, max(loss) + 0.012)
ax3.set_xlim(0.9, len(loss) + 0.1)

handles = [plt.Rectangle((0, 0), 1, 1, facecolor=C_RULE, edgecolor="#404040", linewidth=0.4),
           plt.Rectangle((0, 0), 1, 1, facecolor=C_MODEL, edgecolor="#404040", linewidth=0.4)]
ax4.legend(handles, ["规则法基线", "FasterRCNN"], loc="upper left", ncol=1, frameon=False,
           fontsize=8.5, handlelength=1.3, handleheight=1.1,
           labelspacing=0.6, borderaxespad=0.9)

fig.text(0.5, 0.212,
         "图 1\u2002\u2002六类图件要素检测：规则法基线与 FasterRCNN 的测试集结果",
         ha="center", fontsize=10.5)
fig.text(0.085, 0.152,
         "测试集 100 张、1169×827 合成图件，IoU 0.5、得分阈值 0.30、全点积分；"
         f"规则法 mAP {rule['mAP50']:.4f}，模型 mAP {model['mAP50']:.4f}。\n"
         "模型为 FasterRCNN + MobileNetV3-Large-FPN（冻结主干），输入短边 400 px、batch 2，累计 600 步；"
         "CPU 训练约 11 min，单图推理 0.6 s。\n"
         f"（b）规则法按版式判定取槽位，版式判错即漏检：图例漏 {rule['classes']['legend']['missing_n']}/{rule['classes']['legend']['missing_total']}、"
         f"比例尺漏 {rule['classes']['scalebar']['missing_n']}/{rule['classes']['scalebar']['missing_total']}、"
         f"指北针漏 {rule['classes']['north']['missing_n']}/{rule['classes']['north']['missing_total']}、"
         f"色标漏 {rule['classes']['colorbar']['missing_n']}/{rule['classes']['colorbar']['missing_total']}；模型六类均无漏检。\n"
         f"（d）规则法把底图色带当作色标，{100 - rule['classes']['colorbar']['missing_total']} 张无色标图全部报框（100%）；"
         f"指北针一类规则法在 {rule['classes']['north']['fp_image_rate']:.0%} 的本无指北针图上报框；模型六类均无误报。\n"
         "局限：测试集与训练集同分布、未含跨版式样本；真实图件（不同 dpi、截图缩放）尚未验证，以上数字仅代表本合成集。",
         ha="left", va="top", fontsize=6.9, linespacing=1.85)

fig.savefig("docs/fig_results.png", dpi=200)
print("写出 docs/fig_results.png")
