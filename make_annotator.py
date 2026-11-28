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
  #loupe { position: fixed; right: 16px; bottom: 16px; width: 200px; padding: 6px;
           background: #fff; border: 1px solid #bbb; border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,.12); }
  #loupe canvas { display: block; width: 188px; height: 188px; image-rendering: pixelated; }
  #loupe .lc { font: 12px/1.4 "Microsoft YaHei", system-ui, sans-serif; color: #444; text-align: center; }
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
  <span class="hint" id="kind"></span>
  <span class="hint" id="stat"></span>
</div>
<div id="loupe"><canvas id="lcanvas" width="188" height="188"></canvas>
  <div class="lc" id="lcoord">把鼠标移到图面上，这里显示 6× 放大</div></div>
<div class="wrap">
  <div class="stage">
    <div class="list" id="list"></div>
    <div class="viewer" id="viewer">
      <div id="sheet"><img id="img" alt=""><div id="ref"></div><div id="box"></div><div id="probe"></div></div>
    </div>
  </div>
  <div class="hint">
    拖拽画框；数值框可按 ↑↓ 微调 1 px；<b>空框表示该页没有图廓</b>（不是漏标）。
    找不到边线时用右下角 6× 放大镜：<b>框的是「地图内容停止处」</b>（底图纹理/填色消失、变成纯白的那一列行），
    不是等画出来的边框线；图面渐隐就取最后一个还有纹理的像素；整页都是图面则留空框。
    蓝虚线是闸门框（只作参考，点「用闸门框」可一键采纳）。框会被自动夹在图像范围内，拖出界也不会留下误差。原图只读：这里画的框不会写回图片，导出的是坐标 JSON。
  </div>
</div>
<script>
const PAGES = __PAGES__;
const IMG_BASE = "data_realpages/images/";
let cur = 0;
// 已经标过的页（含「标成无图廓」）带着上次的结论回来，不用重标；done 区分「标了空框」和「没标」
const state = {}, done = {};
for (const p of PAGES) { state[p.file] = p.gt || null; done[p.file] = !!p.done; }

const $ = id => document.getElementById(id);
const img = $("img"), box = $("box"), ref = $("ref"), probe = $("probe"), viewer = $("viewer"), sheet = $("sheet");

function scale() { return img.naturalWidth / img.clientWidth || 1; }

const lctx = document.getElementById("lcanvas").getContext("2d");
lctx.imageSmoothingEnabled = false;

function loupe(cx, cy) {
  // cx, cy 是原图坐标；取 32×32 原图像素，放大到 188（≈6×），并画出十字对准光标
  const src = 32, dst = 188;
  const sx = Math.max(0, Math.min(img.naturalWidth - src, Math.round(cx - src / 2)));
  const sy = Math.max(0, Math.min(img.naturalHeight - src, Math.round(cy - src / 2)));
  lctx.clearRect(0, 0, dst, dst);
  if (img.naturalWidth) lctx.drawImage(img, sx, sy, src, src, 0, 0, dst, dst);
  const k = dst / src;
  const px = (cx - sx) * k, py = (cy - sy) * k;
  lctx.strokeStyle = "rgba(220,0,0,.9)"; lctx.lineWidth = 1;
  lctx.beginPath();
  lctx.moveTo(px, 0); lctx.lineTo(px, dst);
  lctx.moveTo(0, py); lctx.lineTo(dst, py);
  lctx.stroke();
  document.getElementById("lcoord").textContent = `x=${cx}  y=${cy}  （6× 放大，十字对准光标）`;
}

function clampBox(f, pg) {                   // 框限制在图像内，避免拖出边界产生 1~N px 的伪误差
  const p = pg || PAGES[cur], W = p.w, H = p.h;
  let [x, y, w, h] = f.map(Math.round);
  x = Math.min(Math.max(x, 0), W - 1); y = Math.min(Math.max(y, 0), H - 1);
  w = Math.max(2, Math.min(w, W - x)); h = Math.max(2, Math.min(h, H - y));
  return [x, y, w, h];
}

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
  const n = PAGES.filter(q => done[q.file]).length;
  $("stat").textContent = `${cur + 1}/${PAGES.length}　已完成 ${n} 张`;
  $("kind").textContent = PAGES[cur].kind || "";
  renderList();
}

function renderList() {
  $("list").innerHTML = PAGES.map((p, i) => {
    const d = done[p.file], has = !!state[p.file];
    const tag = !d ? "未标" : (has ? "已标" : "无图廓");
    return `<div class="item ${i === cur ? "on" : ""} ${d ? "done" : ""}" data-i="${i}">
      ${p.file}<span class="tag">${tag}</span></div>`;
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
    loupe(cx, cy);
  }
  if (!drag) return;
  const x1 = Math.min(drag.x0, (e.clientX - r.left) * s), y1 = Math.min(drag.y0, (e.clientY - r.top) * s);
  const x2 = Math.max(drag.x0, (e.clientX - r.left) * s), y2 = Math.max(drag.y0, (e.clientY - r.top) * s);
  state[PAGES[cur].file] = clampBox([Math.round(x1), Math.round(y1), Math.round(x2 - x1), Math.round(y2 - y1)]); done[PAGES[cur].file] = true;
  draw();
});
window.addEventListener("mouseup", () => { drag = null; });

for (const k of ["ix", "iy", "iw", "ih"]) {
  $(k).oninput = () => {
    const f = [+$("ix").value, +$("iy").value, +$("iw").value, +$("ih").value];
    if (f.every(v => Number.isFinite(v))) { state[PAGES[cur].file] = clampBox(f); done[PAGES[cur].file] = true; draw(); }
  };
}

$("use").onclick = () => { const p = PAGES[cur]; if (p.proposed) { state[p.file] = clampBox(p.proposed.slice()); done[p.file] = true; draw(); } };
$("clear").onclick = () => { state[PAGES[cur].file] = null; done[PAGES[cur].file] = false; draw(); };
$("prev").onclick = () => { cur = Math.max(0, cur - 1); load(); };
$("next").onclick = () => { cur = Math.min(PAGES.length - 1, cur + 1); load(); };
$("save").onclick = () => {
  const out = { note: "gt 为空 = 该页无图廓；done=false 表示这页还没标", pages: PAGES.map(p => ({ file: p.file, kind: p.kind, gt: state[p.file] ? clampBox(state[p.file], p) : null, done: done[p.file] })) };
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
    """页源 = build/realpages.json 里 kind==map 的页（14 张）。

    闸门框、上一轮已给的人工 GT 都从 build/ 里读回来：已标过的页带着结论回来，
    改一改就重导，不用从头再点一遍。
    """
    rows = json.load(open(os.path.join(HERE, "build", "realpages.json"),
                          encoding="utf-8"))["rows"]
    manual = {}
    if os.path.exists(MANUAL):
        manual = {p["file"]: p for p in json.load(open(MANUAL, encoding="utf-8"))["pages"]}
    gts = {}
    gt_path = os.path.join(HERE, "build", "frame_gt.json")
    if os.path.exists(gt_path):
        for p in json.load(open(gt_path, encoding="utf-8"))["pages"]:
            gts[p["file"]] = p

    pages = []
    for r in rows:
        if r.get("kind") != "map" or not r.get("file"):
            continue                                  # 跳过海报/图表/去重丢弃的那条
        f = r["file"]
        m = manual.get(f, {})
        g = gts.get(f, {})
        im = Image.open(os.path.join(IMAGES, f))
        # 有 proposed 但上一轮判成「无图廓」的页：参考框不给，避免诱导
        proposed = None if m.get("status") == "无图廓" else m.get("proposed_frame")
        done = bool(g.get("done", g.get("gt") is not None))
        pages.append({"file": f, "kind": r["kind"], "w": im.size[0], "h": im.size[1],
                      "proposed": proposed,
                      "gt": g.get("gt"), "done": done, "note": r.get("note")})
    pages.sort(key=lambda p: (not p["done"], p["file"]))   # 没标的排前面

    html = TEMPLATE.replace("__PAGES__", json.dumps(pages, ensure_ascii=False))
    open(OUT, "w", encoding="utf-8").write(html)
    print(f"{len(pages)} 张地图页 → {OUT}（已完成 {sum(p['done'] for p in pages)}，待标 "
          f"{sum(not p['done'] for p in pages)}）")


if __name__ == "__main__":
    main()
