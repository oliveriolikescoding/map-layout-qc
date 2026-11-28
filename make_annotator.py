"""生成一个本地标注页：拖框 + 数字微调 + 导出 GT JSON。

产出 `annotate_frame.html`（单文件，双击用浏览器打开）：左侧列要标的页，中间是图，
鼠标拖出一个框就是一条 GT；四个数字框可以按 ±1 px 微调；导出得到
`frame_gt.json`，再由 `merge_frame_gt.py` 灌进 `build/frame_manual.json`。

原图只读：HTML 只是把图显示出来画一层半透明层，不写回任何文件。

    python make_annotator.py          # 生成 annotate_frame.html
"""
import json
import os

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MANUAL = os.path.join(HERE, "build", "frame_manual.json")
IMAGES = os.path.join(HERE, "data_realpages", "images")
OUT = os.path.join(HERE, "annotate_frame.html")

TEMPLATE = """<!doctype html>
<html lang="zh">
<meta charset="utf-8">
<title>图廓框标注</title>
<style>
  body { margin: 0; font: 13px/1.5 "Microsoft YaHei", system-ui, sans-serif; color: #222; background: #f6f6f4; }
  .bar { position: sticky; top: 0; z-index: 5; display: flex; gap: 10px; align-items: center;
         padding: 8px 12px; background: #fff; border-bottom: 1px solid #ddd; flex-wrap: wrap; }
  .bar b { font-weight: 600; }
  .bar button { padding: 5px 10px; border: 1px solid #bbb; background: #fafafa; border-radius: 4px; cursor: pointer; }
  .bar button:hover { background: #f0f0ee; }
  .bar input[type=number] { width: 74px; padding: 3px 5px; border: 1px solid #ccc; border-radius: 4px; }
  .wrap { padding: 12px; }
  .stage { display: flex; gap: 12px; align-items: flex-start; }
  .list { width: 260px; max-height: 78vh; overflow: auto; background: #fff; border: 1px solid #ddd; border-radius: 6px; }
  .item { padding: 6px 9px; border-bottom: 1px solid #eee; cursor: pointer; font-size: 12px; word-break: break-all; }
  .item:hover { background: #f3f3ef; }
  .item.on { background: #e9f0ff; }
  .item .tag { float: right; color: #888; }
  .item.done .tag { color: #1a7f37; font-weight: 600; }
  .viewer { flex: 1; overflow: auto; background: #fff; border: 1px solid #ddd; border-radius: 6px; max-height: 78vh; }
  #sheet { position: relative; display: inline-block; }
  #sheet img { display: block; }
  #box { position: absolute; border: 1px solid #d00; background: rgba(220, 0, 0, .10); pointer-events: none; }
  #ref { position: absolute; border: 1px dashed #06c; pointer-events: none; }
  #probe { position: absolute; border: 1px dashed #0a7; pointer-events: none; }
  .hint { color: #666; font-size: 12px; }
</style>
<div class="bar">
  <b>图廓框标注</b>
  <button id="prev">上一张 (p)</button>
  <button id="next">下一张 (n)</button>
  <button id="use">用闸门框</button>
  <button id="clear">清空</button>
  <label>缩放 <select id="zoom">
    <option value="1">适应宽度</option><option value="1.5">1.5×</option>
    <option value="2">2×</option><option value="3">3×</option><option value="4">4×</option>
  </select></label>
  <span>x <input type="number" id="ix" step="1"> y <input type="number" id="iy" step="1">
        w <input type="number" id="iw" step="1"> h <input type="number" id="ih" step="1"></span>
  <button id="save">导出 frame_gt.json</button>
  <span class="hint" id="stat"></span>
</div>
<div class="wrap">
  <div class="stage">
    <div class="list" id="list"></div>
    <div class="viewer" id="viewer">
      <div id="sheet"><img id="img" alt=""><div id="ref"></div><div id="box"></div><div id="probe"></div></div>
    </div>
  </div>
  <div class="hint">
    拖拽画框；数值框可按 ↑↓ 微调 1 px；<b>空框表示该页没有图廓</b>（不是漏标）。
    蓝虚线是闸门框（只作参考，点「用闸门框」可一键采纳）。原图只读：这里画的框不会写回图片，导出的是坐标 JSON。
  </div>
</div>
<script>
const PAGES = __PAGES__;
const IMG_BASE = "data_realpages/images/";
let cur = 0;
const state = {};
for (const p of PAGES) state[p.file] = null;      // 从空开始：没标 = 没标，不继承闸门框

const $ = id => document.getElementById(id);
const img = $("img"), box = $("box"), ref = $("ref"), probe = $("probe"), viewer = $("viewer"), sheet = $("sheet");

function scale() { return img.naturalWidth / img.clientWidth || 1; }

function place(el, f) {
  const s = scale();
  el.style.left = (f[0] / s) + "px"; el.style.top = (f[1] / s) + "px";
  el.style.width = (f[2] / s) + "px"; el.style.height = (f[3] / s) + "px";
}

function draw() {
  const f = state[PAGES[cur].file];
  const p = PAGES[cur].proposed;
  if (p) { ref.style.display = "block"; place(ref, p); } else ref.style.display = "none";
  if (!f) { box.style.display = "none"; }
  else { box.style.display = "block"; place(box, f); }
  for (const k of ["ix", "iy", "iw", "ih"]) $(k).disabled = !f;
  if (f) { $("ix").value = f[0]; $("iy").value = f[1]; $("iw").value = f[2]; $("ih").value = f[3]; }
  $("stat").textContent = `${cur + 1}/${PAGES.length}　已标 ${Object.values(state).filter(Boolean).length} 张`;
  renderList();
}

function renderList() {
  $("list").innerHTML = PAGES.map((p, i) => {
    const done = !!state[p.file];
    return `<div class="item ${i === cur ? "on" : ""} ${done ? "done" : ""}" data-i="${i}">
      ${p.file}<span class="tag">${done ? "已标" : "未标"}</span></div>`;
  }).join("");
  [...$("list").children].forEach(el => el.onclick = () => { cur = +el.dataset.i; load(); });
}

function load() {
  const p = PAGES[cur];
  img.onload = () => { applyZoom(); draw(); };
  img.src = IMG_BASE + encodeURIComponent(p.file) + "?t=" + Date.now();
  $("img").style.width = "";
}

function applyZoom() {
  const z = parseFloat($("zoom").value);
  img.style.width = (viewer.clientWidth - 24) * z + "px";
  draw();
}

$("zoom").onchange = applyZoom;

let drag = null;
sheet.addEventListener("mousedown", e => {
  if (e.target !== img) return;
  const r = img.getBoundingClientRect(), s = scale();
  drag = { x0: (e.clientX - r.left) * s, y0: (e.clientY - r.top) * s };
  e.preventDefault();
});
window.addEventListener("mousemove", e => {
  const r = img.getBoundingClientRect(), s = scale();
  if (e.target === img || drag) {
    probe.style.display = "block";
    const cx = Math.round((e.clientX - r.left) * s), cy = Math.round((e.clientY - r.top) * s);
    probe.style.left = (e.clientX - r.left) + "px"; probe.style.top = (e.clientY - r.top) + "px";
    probe.style.width = "1px"; probe.style.height = "1px";
    probe.title = cx + "," + cy;
  }
  if (!drag) return;
  const x1 = Math.min(drag.x0, (e.clientX - r.left) * s), y1 = Math.min(drag.y0, (e.clientY - r.top) * s);
  const x2 = Math.max(drag.x0, (e.clientX - r.left) * s), y2 = Math.max(drag.y0, (e.clientY - r.top) * s);
  state[PAGES[cur].file] = [Math.round(x1), Math.round(y1), Math.round(x2 - x1), Math.round(y2 - y1)];
  draw();
});
window.addEventListener("mouseup", () => { drag = null; });

for (const k of ["ix", "iy", "iw", "ih"]) {
  $(k).oninput = () => {
    const f = [+$("ix").value, +$("iy").value, +$("iw").value, +$("ih").value];
    if (f.every(v => Number.isFinite(v))) { state[PAGES[cur].file] = f; draw(); }
  };
}

$("use").onclick = () => { const p = PAGES[cur]; if (p.proposed) { state[p.file] = p.proposed.slice(); draw(); } };
$("clear").onclick = () => { state[PAGES[cur].file] = null; draw(); };
$("prev").onclick = () => { cur = Math.max(0, cur - 1); load(); };
$("next").onclick = () => { cur = Math.min(PAGES.length - 1, cur + 1); load(); };
$("save").onclick = () => {
  const out = { note: "gt 为空 = 该页无图廓", pages: PAGES.map(p => ({ file: p.file, gt: state[p.file] })) };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: "application/json" }));
  a.download = "frame_gt.json"; a.click();
};
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "n") $("next").click();
  if (e.key === "p") $("prev").click();
});
load();
</script>
</html>
"""


def main():
    doc = json.load(open(MANUAL, encoding="utf-8"))
    pages = []
    for p in doc["pages"]:
        if p["status"] in ("无图廓", "已核-误框"):
            continue
        im = Image.open(os.path.join(IMAGES, p["file"]))
        pages.append({"file": p["file"], "w": im.size[0], "h": im.size[1],
                      "proposed": p["proposed_frame"]})
    html = TEMPLATE.replace("__PAGES__", json.dumps(pages, ensure_ascii=False))
    open(OUT, "w", encoding="utf-8").write(html)
    print(f"{len(pages)} 张待标 → {OUT}")


if __name__ == "__main__":
    main()
