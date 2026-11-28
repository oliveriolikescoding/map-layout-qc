"""图件体检 CLI：一张图进，一份报告出。

做的事只有一件——把已有的三段链路串成一条命令：
    版面闸门（page_gate_cls）→ 分块检测（detect --tiles）→ OCR 文字分支（text_layout）
然后按「六类要素齐不齐」出结论，不猜、不补、不美化。

用法：
    python figure_doctor.py --image X.png                 # 出报告到终端 + build/doctor/X.md
    python figure_doctor.py --image X.png --json-only     # 只留机器可读结果
    python figure_doctor.py --image X.png --no-gate       # 跳过闸门（已知是地图页时）
    python figure_doctor.py --image X.png --md out.md     # 指定报告落点

判定口径（写死在 REQUIRED / OPTIONAL，改口径就改这两行）：
    legend / caption / scalebar / north  —— 缺一即「不通过」
    note / colorkey                      —— 缺了只「建议补」，不判不通过
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["legend", "north", "scalebar", "caption", "note", "colorkey"]
LABEL = {"legend": "图例", "north": "指北针", "scalebar": "比例尺",
         "caption": "图题", "note": "图注", "colorkey": "色标"}
REQUIRED = ["legend", "caption", "scalebar", "north"]
OPTIONAL = ["note", "colorkey"]

# 缺失项对应的检索问句（问的是「这类要素为什么常缺、怎么补」，用自己文档里的说法）
CITE_QUERY = {
    "legend": "图例挪到右下避让比例尺",
    "north": "指北针误报怎么按形状排除",
    "scalebar": "窄比例尺漏检",
    "caption": "图题靠什么识别",
    "note": "图注宽度按什么判定",
    "colorkey": "分级设色色带怎么选",
    "gate": "版面闸门阈值多少",
}


def cite(classes, enabled=True):
    """到 geo-qa 语料里给每个缺失项找一段讲这事儿的文档，返回 {类: 出处}。

    找不到就留空，不编出处；geo-qa 不在或跑不起来时整体降级为空，不影响体检结论。
    """
    if not enabled:
        return {}
    geo = os.path.join(os.path.dirname(HERE), "geo-qa")
    if not os.path.isdir(geo):
        return {}
    try:
        if geo not in sys.path:
            sys.path.insert(0, geo)
        import ask as geo_ask

        bm = geo_ask.search.BM25(geo_ask.search.load())
        geo_ask.pick_sentences.bm = bm
        out = {}
        for c in classes:
            q = CITE_QUERY.get(c)
            if not q:
                continue
            rows = bm.search_docs(q, k=1)
            if not rows or rows[0]["score"] < geo_ask.MIN_SCORE:
                continue
            out[c] = {"repo": rows[0]["repo"], "file": rows[0]["source"],
                      "section": rows[0]["title"], "score": rows[0]["score"]}
        return out
    except Exception:  # 引用只是附加信息，任何异常都不该让体检失败
        return {}


def run_detect(image, weights="model_mix/best.pt", tiles=2, infer_size=400,
               gate=True, thr=0.3, python=None, gate_impl="cls", panels=False):
    """调 detect.py 跑一遍完整链路，返回它落盘的 JSON。"""
    py = python or sys.executable
    out = os.path.join(tempfile.gettempdir(), f"doctor_{int(time.time() * 1000)}.json")
    cmd = [py, os.path.join(HERE, "detect.py"), "--infer", "--image", image,
           "--weights", weights, "--tiles", str(tiles), "--infer-size", str(infer_size),
           "--merge-text", "--ocr-text", "--out", out]
    if gate:
        cmd.append("--page-gate")
        cmd += ["--gate-impl", gate_impl, "--gate-thr", str(thr)]
        if panels:
            cmd.append("--gate-panels")
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"detect.py 失败：{r.stderr.strip()[-400:]}")
    with open(out, encoding="utf-8") as fh:
        res = json.load(fh)
    os.remove(out)
    return res


def verdict(res):
    """按六类齐备情况给结论。闸门判非地图时直接不通过，不再看框。"""
    gate = res.get("page_gate") or {}
    if gate and not gate.get("has_map"):
        return {"pass": False, "reason": f"版面闸门判为非地图页（p_map={gate.get('p_map')}）",
                "missing": [], "optional_missing": []}
    found = {d["category"] for d in res.get("detections", [])}
    missing = [c for c in REQUIRED if c not in found]
    optional_missing = [c for c in OPTIONAL if c not in found]
    if missing:
        return {"pass": False, "reason": "缺必需要素：" + "、".join(LABEL[c] for c in missing),
                "missing": missing, "optional_missing": optional_missing}
    return {"pass": True, "reason": "四类必需要素齐备", "missing": [],
            "optional_missing": optional_missing}


def _cite_line(hit):
    """把一条检索出处写成报告里的一行附注；没有就返回空串（不编）。"""
    if not hit:
        return ""
    rel = hit["file"]
    if rel.startswith(hit["repo"] + "/"):
        rel = rel[len(hit["repo"]) + 1:]
    return f" → 参考：{hit['repo']}/{rel} §{hit['section']}"


def report_md(res, v, image, cites=None):
    """Markdown 报告：只写观察到的事实，不写「表现良好」。"""
    cites = cites or {}
    gate = res.get("page_gate") or {}
    size = os.path.getsize(image) / 1024 if os.path.exists(image) else float("nan")
    lines = [f"# 图件体检报告 · {os.path.basename(image)}", "",
             f"- 尺寸：{res['width']}×{res['height']} px（{size:.0f} KB）",
             f"- 推理：短边 {res.get('infer_short_side')} px，{res.get('tiles')}×{res.get('tiles')} 分块，"
             f"OCR 文字分支{'开' if res.get('ocr_text') else '关'}",
             f"- 版面闸门：{'放行' if gate.get('has_map') else '拦下'}"
             + (f"（p_map={gate.get('p_map')}，阈值 {gate.get('thr')}）"
                if gate.get("p_map") is not None else
                f"（{gate.get('impl') or 'cls'} 实现，判据 {gate.get('reason')}）")
             + (f"；图廓 {gate.get('frame')}" if gate.get("frame") else "")
             if gate else "（本次未启用）",
             f"- 结论：**{'通过' if v['pass'] else '不通过'}** —— {v['reason']}"
             + (f"（面板归属疑点 {len(res['panel_assign']['warn'])} 条，见下节）"
                if res.get("panel_assign", {}).get("warn") else ""), ""]

    lines += ["## 六类要素", "", "| 要素 | 状态 | 置信度 | 框（x, y, w, h） |", "|---|---|---|---|"]
    by = {}
    for d in res.get("detections", []):
        by.setdefault(d["category"], []).append(d)
    for cls in CLASSES:
        got = by.get(cls)
        need = "必需" if cls in REQUIRED else "可选"
        if not got:
            lines.append(f"| {LABEL[cls]}（{need}） | 缺 | — | — |")
            continue
        d = max(got, key=lambda x: x["score"])
        bx = ", ".join(str(round(t, 1)) for t in d["bbox"])
        extra = f"（共 {len(got)} 个框，列最高分）" if len(got) > 1 else ""
        src = "OCR" if d.get("source") == "ocr" else "检测器"
        lines.append(f"| {LABEL[cls]}（{need}） | 有 | {d['score']:.3f}（{src}）{extra} | {bx} |")

    if assign := res.get("panel_assign"):
        lines += ["", "## 面板归属", "",
                  "| 面板 | 框 | 面积占比 | 判为地图 | 检到的类 |", "|---|---|---|---|---|"]
        for i, p in enumerate(assign["panels"], 1):
            bx = ", ".join(str(v) for v in p["frame"])
            found = "、".join(LABEL.get(c, c) for c in p["found"]) or "—"
            lines.append(f"| 第 {i} 栏 | {bx} | {p.get('area_ratio', '—')} | "
                         f"{'是' if p.get('is_map') else '否'} | {found} |")
        if assign.get("page_level_found"):
            lines.append("| 页级（图廓外） | — | — | — | "
                         + "、".join(LABEL.get(c, c) for c in assign["page_level_found"]) + " |")
        if assign.get("warn"):
            lines += ["", "归属疑点："]
            for w in assign["warn"]:
                lines.append(f"- {w}")

    if v["missing"]:
        lines += ["", "## 需要处理", ""]
        for c in v["missing"]:
            lines.append(f"- 缺{LABEL[c]}：该要素在本次链路里没有任何框。" + _cite_line(cites.get(c)))
    if v["optional_missing"]:
        lines += ["", "## 建议补", ""]
        for c in v["optional_missing"]:
            lines.append(f"- 缺{LABEL[c]}：不是必需要素，但读者通常需要它。" + _cite_line(cites.get(c)))
    if not v["missing"] and not v["optional_missing"] and gate and not gate.get("has_map"):
        lines += ["", "## 需要处理", "",
                  f"- 闸门判为非地图页（p_map={gate.get('p_map')}）：不进入要素检查，六类一律记缺。"
                  + _cite_line(cites.get("gate"))]
    elif not v["missing"] and not v["optional_missing"]:
        lines += ["", "## 需要处理", "", "- 无。"]
    lines += ["", "> 判定口径：图例 / 图题 / 比例尺 / 指北针缺一即不通过；图注与色标缺失只作建议。", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default="model_mix/best.pt")
    ap.add_argument("--tiles", type=int, default=2)
    ap.add_argument("--infer-size", dest="infer_size", type=int, default=400)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--gate", dest="gate", action="store_true", default=True)
    ap.add_argument("--no-gate", dest="gate", action="store_false")
    ap.add_argument("--md", default="")
    ap.add_argument("--json-only", dest="json_only", action="store_true")
    ap.add_argument("--cite", dest="cite", action="store_true", default=True,
                    help="缺失项附上 geo-qa 语料里的相关文档段（默认开）")
    ap.add_argument("--no-cite", dest="cite", action="store_false")
    ap.add_argument("--gate-impl", dest="gate_impl", default="cls", choices=["cls", "frame", "both"],
                    help="闸门实现：cls 分类器（默认）/ frame 框级几何 / both 两版都过")
    ap.add_argument("--panels", action="store_true",
                    help="拼图页按面板归类（配合 --gate-impl frame/both），报告里多一节归属")
    args = ap.parse_args()
    if not os.path.isabs(args.image):
        args.image = os.path.join(HERE, args.image)

    res = run_detect(args.image, args.weights, args.tiles, args.infer_size, args.gate, args.thr,
                     gate_impl=args.gate_impl, panels=args.panels)
    v = verdict(res)
    res["verdict"] = v
    need = list(v["missing"]) + list(v["optional_missing"])
    if gate := res.get("page_gate"):
        if not gate.get("has_map"):
            need.append("gate")
    res["citations"] = cite(need, enabled=args.cite)
    if args.panels and res.get("page_gate", {}).get("panels"):
        import page_gate_frame
        gate = res["page_gate"]
        res["panel_assign"] = page_gate_frame.assign(res.get("detections", []), gate["panels"])
    md = report_md(res, v, args.image, res["citations"])

    out_md = args.md or os.path.join(HERE, "build", "doctor",
                                     os.path.splitext(os.path.basename(args.image))[0] + ".md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write(md)
    if not args.json_only:
        print(md)
    print(f"→ 报告已写入 {out_md}")
    return 0 if v["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
