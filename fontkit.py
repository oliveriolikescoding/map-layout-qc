# -*- coding: utf-8 -*-
"""字体准备：从 simsun.ttc 抽出宋体字面并去掉内嵌点阵表，注册到 matplotlib。

本机 simsun.ttc 的 EBLC/EBDT 点阵表会让 9.5 pt 以上的汉字不出字形，删表后正常。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fontTools.ttLib import TTCollection
from matplotlib.font_manager import fontManager

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
SRC = r"C:\Windows\Fonts\simsun.ttc"


def ensure_simsun():
    os.makedirs(FONT_DIR, exist_ok=True)
    path = os.path.join(FONT_DIR, "SimSun.ttf")
    if not os.path.exists(path):
        ttc = TTCollection(SRC)
        face = ttc.fonts[0]
        for tag in ("EBLC", "EBDT", "EBSC", "bhed", "bloc"):
            if tag in face:
                del face[tag]
        face.save(path)
    fontManager.addfont(path)
    return path


def setup(family=("Times New Roman", "SimSun"), size=9):
    ensure_simsun()
    plt.rcParams.update({
        "font.family": list(family),
        "axes.unicode_minus": False,
        "font.size": size,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })
