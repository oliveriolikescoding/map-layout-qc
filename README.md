# map-layout-qc

合成数据训练的地图图件要素检测器。输入一张图件图像，输出图题、图例、比例尺、指北针、色标、图注六类要素的位置框与置信度，并判断版式中声明应有、实际缺失的要素。

当前状态：数据、规则法基线、检测器与评测均已跑通。800 张合成图件（train 600 / val 100 / test 100）、3988 个框；测试集上规则法 mAP@0.5 = 0.8142，FasterRCNN（MobileNetV3-Large-FPN，冻结主干，累计 600 步）mAP@0.5 = 1.0000。

## 一、为什么是合成数据

样本由本仓脚本渲染产出，标注由渲染器直接给出，不需要人工勾框。每张图的版式参数由随机种子决定，同一随机种子可复现同一张图与同一组框。

外部遥感检测数据集（DOTA、VisDrone、RSOD）需要申请许可或大体积下载，本机可用的计算资源为 CPU（`torch 2.15.0+cpu`，`cuda` 不可用），因此不列入本仓的数据来源。

## 二、生成方式

```bash
python make_data.py --n 600 --split train --out data --seed 42
python make_data.py --n 100 --split val   --out data --seed 7
python make_data.py --n 100 --split test  --out data --seed 13
python check_data.py train
```

真图风格增训（可选的第二套训练集，字体黑体、图题加粗、图注多行、带经纬度刻度，JPEG 质量 78–92）：

```bash
python make_data.py --n 300 --split train --seed 2027 --out data_real --style real
python mix_data.py --base data --extra data_real --out data_mix   # 硬链接合图，900 图 / 4499 框
```

输出：

- `data/images/<split>_XXXX.jpg`：A4 横版，11.69 × 8.27 英寸，100 dpi，1169 × 827 像素
- `data/meta/<split>_XXXX.json`：版式参数、六类要素的无/有记录、每个框的像素坐标
- `data/annotations/<split>.json`：COCO 结构，`category_id` 按 `caption, legend, scalebar, north, colorbar, note` 顺序编号 0–5

`data/raw/` 下为底图与属性数据：四川省市州边界（`四川省.geojson`，21 个市州，取自 DataV.GeoAtlas，非法定界线）与常住人口（`四川人口.csv`，单位万人，成都 2093.78、南充 560.76、甘孜 110.74、阿坝 82.26）。

## 三、版式随机变量

| 变量 | 取值 | 说明 |
|---|---|---|
| 图例位置 | 图外右栏 / 图内左下 / 图下列 | 图内左下时比例尺移至右下，避免遮挡 |
| 图题 | 90% 出现 | 图下图题，格式为「图 N　题名」 |
| 指北针 | 80% 出现 | 图廓内右上角，细三角 + N |
| 比例尺 | 85% 出现 | 双段黑白条，0 / 100 / 200 km |
| 色标 | 70% 出现 | 图内右中部纵向连续色标，标 82 与 2094 |
| 图注 | 75% 出现 | 图下底行，数据来源与口径 |
| 底图色阶 | 四套六档顺序色阶 | OrRd、Blues、Greens、PuBu |

分档固定为 82–143 / 143–281 / 281–346 / 346–487 / 487–561 / 561–2094 万人，与 `sichuan-population-map` 的自然间断点一致。

## 四、自检结果（800 张，seed 42 / 7 / 13）

| 项 | 结果 |
|---|---|
| 图像 | 800 张（train 600 / val 100 / test 100），1169 × 827 |
| 标注框 | 3988 个（train 2990 / val 497 / test 501） |
| 越界或零面积框 | 0 |
| 单张渲染耗时 | 0.6–0.9 s |

训练集各类出现率：图题 88.7%、图例 100%、比例尺 86.5%、指北针 80.3%、色标 68.0%、图注 74.8%，与第二节的设定值一致。逐类明细见 `docs/data_stats.csv`。

## 五、训练与评测

```bash
python derive_slots.py              # 由训练集统计三种版式的槽位，写 slots.json
python rule_baseline.py --split test --out build/preds_rule_test.json
python eval.py --pred build/preds_rule_test.json --split test --out build/eval_rule_test.json

python detect.py --train --epochs 3 --limit 600 --max-iters 200 --batch 2 --size 400 --model-dir model
python detect.py --infer --split test --weights model/best.pt --out build/preds_model_test.json
python eval.py --pred build/preds_model_test.json --split test --out build/eval_model_test.json
python figs.py                      # 出 docs/fig_results.png（A4 横版、200 dpi）
```

单张图件推理（不需要标注，用于自己的真实图件）：

```bash
python detect.py --infer --image 某图.png --weights model/best.pt --out build/real_x.json
python detect.py --infer --image 某图.png --weights model/best.pt --infer-size 640 --out build/real_x.json
```

输出 JSON 含原图宽高、`n_boxes` 与逐框 `category`/`bbox`（原图像素坐标，左上角 + 宽高）/`score`。`--infer-size` 覆盖训练时的短边 400 px，真实图件分辨率高时可放大输入，代价是耗时上升。

**GPU 训练（2026-11-28 补齐）**：`detect.py` 原先没有设备概念——`build_model()` 建在 CPU、训练循环里不做 `.to()`、`torch.load` 写死 `map_location="cpu"`，所以即使 `conda activate gpu` 再跑也还是 CPU 训练（600 步 2.1 s/it）。现在加了 `--device auto|cuda|cpu`（默认 auto）、`--workers`、`--amp`、`--pin`，训练与三条推理入口（`--infer`、`--image`、`--tiles`）都跟设备走。

```bash
# 独立环境 gpu（conda，Python 3.10 + torch 2.6.0+cu124），不动 base 的 cpu 版 torch
C:\Users\kitagawa\anaconda3\envs\gpu\python.exe detect.py --train --epochs 3 --limit 900 --max-iters 200 --batch 4 --size 800 --workers 4 --data data_mix --model-dir model_mix
```

实测（RTX 2070 8 GB）：

| 配置 | 单步 | 峰值显存 |
|---|---|---|
| CPU `torch 2.15.0+cpu`，batch 2 @400 | 2.10 s | — |
| CUDA，batch 4 @400，workers 0 | 0.34 s | 0.97 GB |
| CUDA，batch 4 @800，workers 4 | 0.20 s | 1.00 GB |
| CUDA + `--amp`，batch 2 @400 | 0.30 s | 0.53 GB |

- 显存不是约束（8 GB 里只用 1 GB），DataLoader 才是：`num_workers=0` 时 PIL 解码 + 缩放占掉大半单步时间，`--workers 4` 后单步从 0.34 s 降到 0.20 s（约 10 倍于 CPU）。
- `--amp` 在 800 px / batch 4 会 CUDA OOM（检测头 ROI 分支的 fp16 临时张量），400 px / batch 2 可用且稳定。
- `--pin`（锁页内存）默认关：本机提交内存余量只有约 4 GB，`workers=4` 同时开锁页会 `cublasCreate` 报 CUBLAS_STATUS_ALLOC_FAILED，关掉即正常。
- GPU 推理与 CPU 结果逐框一致：test 100 张、501 框、mAP@0.5 = 1.0000，留证 `build/eval_model_gpu_verify.json`。

出图字体由 `fontkit.py` 准备：从 `simsun.ttc` 抽出字面并删掉内嵌点阵表（EBLC/EBDT）后注册，`figs.py` 调 `fontkit.setup()` 启用 `["Times New Roman", "SimSun"]` 逐字回退，汉字宋体、数字与西文 Times。

规则法：先用图廓线判定三种版式，再在 `slots.json` 的槽位内按像素结构判断要素有无（文字看暗像素密度、图例看色块计数、比例尺看长暗条、色标看纵向明度梯度、指北针看暗像素占比），槽位命中即按槽位框输出。

模型：`fasterrcnn_mobilenet_v3_large_fpn(weights='DEFAULT')`，换成 6 类头，冻结 backbone 前段；输入短边 400 px，batch 2，SGD lr 0.005、momentum 0.9，累计 600 步（3 轮 × 200 步）。

## 六、结果（测试集 100 张，IoU 0.5，得分阈值 0.30）

| 类别 | 真值框 | 规则法 AP | 模型 AP | 规则法漏检率 | 模型漏检率 |
|---|---|---|---|---|---|
| 图题 caption | 85 | 1.000 | 1.000 | 0.0% | 0.0% |
| 图例 legend | 100 | 0.790 | 1.000 | 21.0% | 0.0% |
| 比例尺 scalebar | 88 | 0.852 | 1.000 | 14.8% | 0.0% |
| 指北针 north | 74 | 0.797 | 1.000 | 20.3% | 0.0% |
| 色标 colorbar | 79 | 0.446 | 1.000 | 38.0% | 0.0% |
| 图注 note | 75 | 1.000 | 1.000 | 0.0% | 0.0% |
| **mAP@0.5** | 501 | **0.8142** | **1.0000** | — | — |

- 规则法先用图廓线判版式，再按 `slots.json` 的槽位取框：版式判错或槽位内像素结构不显著即漏检，图例漏 21/100、比例尺漏 13/88、指北针漏 15/74、色标漏 30/79。
- 规则法在色标上表现为低精度：21 张本无色标的图全部报框（误检率 100%），原因是从底图色带里测到纵向明度梯度；指北针在 15.4% 的无指北针图上报框。
- 模型在测试集上输出 501 个框，与 501 个真值一一对应，六类 AP 均为 1.000，无漏报、无多报。该结果是同分布合成数据上的表现，不代表真实图件。
- 训练耗时：600 步约 21 min（CPU，1.8–2.5 s/步）；单图推理 0.6 s。平均损失 0.322 → 0.106。
- 图 = `docs/fig_results.png`，代码 = `eval.py`（自实现全点积分 AP 与缺件漏检率）。

## 六之二、图件

四张图均由脚本生成，A4 横版、200 dpi，`fontkit.setup()` 统一字体（汉字宋体、数字与西文 Times New Roman）。

| 文件 | 内容 | 生成脚本 |
|---|---|---|
| `docs/fig_dataset.png` | 3×3 测试样例网格，三种图例版式 × 要素齐全/缺件，框按类着色 | `fig_extras.py` |
| `docs/fig_results.png` | 每类 AP、漏检率、误检率、训练损失四栏 | `figs.py` |
| `docs/fig_pr.png` | 六类 PR 曲线，规则法（灰虚线）与模型（蓝实线）并列 | `fig_extras.py` |
| `docs/fig_cases.png` | 四个案例：模型全检对、规则法漏指北针、规则法漏图例、规则法把色带判成色标 | `fig_extras.py` |

```bash
python figs.py && python fig_extras.py
```

## 六之三、域外验证

两组样本都只在测试阶段使用，未参与训练。

**跨版式（`data_cross/`，25 张，seed 99）**：用 `--variant inside_r` 渲染，图例固定放在图内右下、比例尺移到左下，该组合在训练集与测试集均未出现。

```bash
python make_data.py --n 25 --split test --seed 99 --out data_cross --variant inside_r
python rule_baseline.py --split test --data data_cross --out build/preds_cross_rule.json
python detect.py --infer --split test --data data_cross --weights model/best.pt --out build/preds_cross_model.json
```

| 类别 | 真值框 | 规则法 AP | 模型 AP |
|---|---|---|---|
| 图题 | 23 | 1.000 | 1.000 |
| 图例 | 25 | 0.000 | 1.000 |
| 比例尺 | 22 | 0.000 | 1.000 |
| 指北针 | 20 | 0.600 | 1.000 |
| 色标 | 15 | 0.732 | 1.000 |
| 图注 | 21 | 1.000 | 1.000 |
| **mAP@0.5** | 126 | **0.5554** | **1.0000** |

规则法掉到 0.5554 的原因是版式判错：它按图廓外接框面积比判版式，inside 帧宽 728/1169 ≈ 0.62 落入“right”型，图例与比例尺取到空槽位，全漏（另 10 张判 right、15 张判 inside，无一张判对 inside_r）。模型在这种未见的组合上仍全检对，说明学的是要素本身而非版式槽位。

**真实图件（3 张，`build/real_samples.json`）**：本人在其他作品里的图件，宋体/黑体混排、分辨率 3507–4320 px、含三栏拼图版式，阈值 0.30。两组设置对照：

| 图件 | 应有要素 | 单图推理（短边 640，原模型） | 2×2 分块 + 文字合并 | 2×2 分块 + OCR 补图题图注 |
|---|---|---|---|---|
| 四川人口图3 | 图题、图例、比例尺、指北针、图注 | 2/5：图例 0.97、指北针 0.98 | 3/5：图例 0.96、指北针 0.87、比例尺 0.40 | **5/5**：图题 0.89、图注 0.90 改由 OCR 给 |
| life_circle_map | 同上（三栏拼图） | 0/5 | 4/5：指北针 0.92、比例尺 0.84、图题 0.78、图例 0.74 | **5/5**：图例框落在右侧面板小图例上（类型对、位置错） |
| ndvi_map | 图题、图例、比例尺、图注（三栏拼图） | 3/4：图例 0.87、图题片段 0.57 | 2/4：图例 0.87、图题合并成整行 0.57 | **3/4**：比例尺仍漏 |
| 合计 | 14 | **5/14** | **9/14** | **13/14**（严格按位置算 12/14） |

```bash
# 块状要素走检测（分块放大到训练尺度），文字类要素走 OCR
python detect.py --infer --image 某图.png --weights model_mix/best.pt     --tiles 2 --infer-size 400 --merge-text --ocr-text --out build/full_x.json
```

- 分块推理是有效的一招：`life_circle_map` 的指北针与比例尺在整图缩放下完全消失，切块回到训练尺度后就检出。3×3 反而更差（图面里的城市注记块被误判成指北针），**2×2 是当前可用上限**。
- 无标注的域随机化（黑体、图题加粗、图注多行、经纬度刻度、300 张混训）在单图推理上**没有改善**（4/14 → 4/14）：真实图注缩到训练尺度只剩 3–4 px 高，瓶颈是分辨率不是字形。混训模型在合成测试集与跨版式上仍是 1.0000，没有退化。
- **图题与图注交给 OCR 之后，这一环才补上**：`text_layout.py` 用 RapidOCR 出文字行，按「图 N」编号认图题、按左起宽行认图注、按纵向相接把多行并成一段。三张真实图件的图题、图注全部命中（0.89–0.90），合成测试集上同一分支也不掉分（caption AP 1.000、平均 IoU 0.875；note AP 1.000、平均 IoU 0.797）。
- 仍漏：`ndvi_map` 的比例尺（在图内栅格左下、深色条压在绿色底图上）。`life_circle_map` 的图例框指到了右侧面板的小图例，不是左下角的主图例。过程见 `docs/W14-域适配记录.md`。

## 六之四、版面闸门

反向对照（`build/negative_control.json`）说明：同一套流水线跑在图表页上，图题图注 7/7 正确，但块状要素照样被认出来——图例 4/7、指北针 4/7、比例尺 2/7。检测器只认形状、不看版面，所以交付前需要一道闸门：**整页不是地图版面时，一个框都不输出。**

几何规则先试，不可用：`page_gate.py` 找闭合图廓矩形 + 框内贯穿横线密度 + 框内色数，真实图件的图廓是浅灰细线、还会被经纬度刻度打断，三张全判「没有闭合图廓」；放宽阈值后又把 `fig_confusion`（面积比 0.466）、`fig_gradcam`（0.299）、`fig_cv_gap`（0.328）放回来。

现用 `page_gate_cls.py`：resnet18 二分类，判整页。正样本 1403 张（`data/` 合成页、`data_real/` 真图风格页、`data_comp/` 地图+两栏拼图页、3 张真实图件），负样本 307 张（7 张本机真实图表页 + 300 张 `data_chart/` 合成图表页）。阈值 0.25。

| 页面 | 张数 | 判为地图 |
|---|---|---|
| 真实图表页 | 7 | 0（p_map 0.0001–0.0781） |
| 合成图表页 | 33（抽查） | 0 |
| 合成地图页 / 拼图页 | 5 | 5（0.9989–1.0000） |
| 真实图件 | 3 | 3（四川 1.0000、ndvi 0.9488、life 0.4495） |

```bash
# 出框前先判版面；判为非地图页则整页 0 框
python detect.py --infer --image 某图.png --weights model_mix/best.pt     --tiles 2 --infer-size 400 --merge-text --ocr-text --page-gate --out build/pg_x.json
```

闸门权重 `model_gate/best.pt`（44 MB）不入仓，换机器用 `python gate_cls.py --epochs 8` 重训（GPU 约 5 分钟，`data_chart/`、`data_comp/` 由 `make_chart_pages.py`、`make_comp.py` 生成）。过程与判据见 `docs/W14-域适配记录.md` 三之四。

## 六之四之二、框级闸门（W16，`page_gate_frame.py`）

分类器版只给 p_map，说不清为什么；W16 补了可解释的框级版：**先判图廓，再给框**。

- 标注由渲染器直出（`make_frame_annots.py`）：合成 800 张 + 拟真 20 张，每图 1 个图廓框，
  走 `ax.get_window_extent(renderer)` 拿绘制后的真实轴框（`set_aspect` 会改动 axrect，不能直接算）。
- 闸门三步：闭合矩形（四边覆盖率 ≥ 0.55、长宽比 0.5–2.6、面积 ≥ 0.10）→ 框内像不像地图
  （贯穿横线 < 0.30、成片色块 ≥ 4、边缘强度 ≥ 1.3、白底占比 ≤ 0.60）→ 亮灰发丝图廓兜底（最大非白连通块，色块 ≥ 4 且边缘 ≥ 4）。
- 实测：合成 train/val/test 与拟真 20 张**放行率 1.000、IoU 0.9957–0.9958、IoU≥0.75 占比 1.000**；
  真图 3/3 放行（`life`、`ndvi` 走亮灰兜底）；反例 300 张图表页 frame 单独误放 3.0%，
  与分类器版组合（`--gate-impl both`）**误放 0.0%**。

```bash
.\run.ps1 frames                                            # 标注 + 三套评测一把跑
python page_gate_frame.py --image 某图.png --panels         # 拼图页各面板各一框
python page_gate_frame.py --image 某图.png --assign build/rp_real_x.json   # 框按面板归类 + 归属疑点
python realpages.py collect                                 # 真图集收集 + 分类 + 复核工单 + 缩略图
python make_annotator.py                                    # 生成 annotate_frame.html（14 张地图页，已标页带结论回来，框自动夹在页内）
python merge_frame_gt.py --gt build/frame_gt.json           # GT 灌进工单 + 出「绿GT vs 红检出」对照图
python eval_real_frames.py                                 # 14 张真图按 GT 算召回/错给（应给框 7 张、应无框 7 张）
python page_gate_frame.py --image X.png                    # 单页判图廓（默认自动：能 import torch 就走分类器）
python page_gate_frame.py --no-cls --image X.png           # 强制纯几何 + 结构判据（无 torch 环境/回退用）
python gate_cls_real.py --epochs 4 --out model_gate/real_v2.pt   # 闸门重训（真图进训练集）
python detect.py --infer --image X.png --page-gate --gate-impl both
python figure_doctor.py --image X.png --gate-impl frame
```

拼图页现在能数面板（`life.png` 3 栏：地图 1 栏判为地图、两个图表栏判掉），
并把检出框分到「某面板 / 页级」两桶；必需类不在地图面板时直接报归属疑点——这是 W15「图例框指错面板」的正面解。

真图集（本仓 26 张成品图）把阈值从「合成自洽」拉回现实：地图 14 张里**有图廓的 7 张只对了 4、无图廓的 7 张错框 1**，
图表 9 张误放 1。**框内白底占比 ≤ 0.60** 是唯一从真图统计出来、能压误放又不伤合成的判据（合成反例 3.7% → 3.0%）。
漏检与误框同源：都卡在「框内成片色块 2–3 块 < 阈值 4」——再往深处量（内切半径、块方正度）也分不开，这两条本就是合成渲染器的风格特征。

真正的病根在模型侧：原权重对合成页 p_map≈1.00，对自家真图页多数 <0.1（`dem_hillshade` 0.002）。
`gate_cls_real.py` 把真图 13 页（8 正 5 负）加进训练集重训后：合成 test 1.000、**真图留出 7 正 4 负全对**、
合成图表 300 零误放，全量 23 张真图 14 正 ≥0.98 / 9 负 ≤0.003。`model_gate/best.pt` 已换成新权重（旧权重备份 `best_synth.pt`）。
模型管「是不是地图页」，框级闸门管「框在哪」，产品口径走 `--gate-impl both`。
人工核验（2026-11-28）：4 张出框的页全过（`life_circle_layout` 目测 1 px），`对照-改版前` 判误框，其余标无图廓。

注意 `--gate-clip` 默认不要开：图题、图注本来在图廓外，裁了就丢必需要素（sichuan 实测 5 框掉到 1 框）。
细节与局限见 `docs/W16-框级闸门.md`。

## 六之五、体检 CLI（`figure_doctor.py`）

把上面这条链路包成一条命令：一张图进，一份 Markdown 报告出，报告里写尺寸、闸门结论、六类逐项状态与框坐标，没有形容词。

```bash
python figure_doctor.py --image 某图.png                 # 报告打到终端，同时落 build/doctor/<图名>.md
python figure_doctor.py --image 某图.png --no-gate         # 已知是地图页，跳过闸门
python figure_doctor.py --image 某图.png --md out.md --json-only
python figure_doctor.py --image 某图.png --no-cite         # 缺项不带参考出处
```

判定口径写死在文件头两行常量里：图例 / 图题 / 比例尺 / 指北针缺一即**不通过**（退出码 1）；图注与色标缺失只列「建议补」。闸门判非地图页时直接不通过，不再检查要素。

**缺项带出处（`--cite`，默认开）**：报告里每个缺失项后面跟一行「→ 参考：`docs/某记录.md` §某节」，出处由兄弟仓 `geo-qa` 的语料检索给出（问句写在 `CITE_QUERY` 里，一类一句，如比例尺问「窄比例尺漏检」）。找不到相关段就不写这一行，不编出处；`geo-qa` 不在或缺语料时整体降级为空，体检结论不受影响。副作用是每次多约 0.3 秒建索引。

样例输出见 `docs/体检报告样例.md`（一份地图页通过、一份图表页被闸门拦下）。五条单测在 `tests/test_figure_doctor.py`，`python -m pytest tests -q` 约 18 秒。

## 七、已知局限

1. 跨版式只验了一种变体（`inside_r`）：模型全检对，但样本仅 25 张、且仍属同一渲染器；换渲染器、换制图软件、图例竖排等未验证。
2. 域外泛化有限：3 张真实图件上，纯检测单图 5/14、加 2×2 分块 9/14、再把图题图注交给 OCR 到 13/14；比例尺在栅底图上仍会漏，图例可能指到面板小图例。模型不能直接当作对真实图件的验收工具。
3. 无标注的域随机化无效：真图风格（黑体、图题加粗、图注多行）混训 300 张，在真实图件上没有改善，瓶颈是图注被缩到 3–4 px 时的分辨率，不是字形；要治图注只能上真实标注，或把文字类要素拆给 OCR 行检测。
4. 字体：本机 `simsun.ttc` 带内嵌点阵表（EBLC/EBDT），matplotlib 3.11.2 在 ≥9.5 pt 时不输出汉字；`fontkit.py` 抽出字面并删点阵表后恢复正常。该现象未在其他机器验证，换机器需重跑 `fontkit.ensure_simsun()`。
5. 色标与图例同在图廓内右侧时，色标的数值标注与底图色块相邻，框可能部分落在图廓外沿，训练时按原始框使用，不做裁剪。
6. 版面闸门的真实图件准确率**没有独立验证**：本机带图廓的真实地图页只有 3 张，全部进了训练（`data_realmap/`），没有留出样本；`life_circle_map` 的 p_map 0.4495 只靠阈值 0.25 的余量过线。闸门能拦下 7/7 图表页，但「换成没见过的真实地图页还能不能放行」这件事没测过。工具有效边界：只判「是不是地图版面」，不判「这张地图画得对不对」。

## 八、依赖

`matplotlib`、`numpy`、`scipy`、`Pillow`、`torch`、`torchvision`，走 OCR 分支时另需 `rapidocr-onnxruntime`（模型随包内置，首次调用不必联网）。base 环境是 CPU 版：matplotlib 3.11.2、numpy 2.5.5、scipy 1.18.1、torch 2.15.0+cpu、torchvision 0.29.2+cpu；训练走独立 `gpu` 环境（conda，Python 3.10 + torch 2.6.0+cu124，RTX 2070 8 GB，`--device auto`）。本机页面文件只有 4.2 GB、提交内存余量约 4 GB，所以 `--pin`（锁页内存）默认关闭：开锁页再叠 `workers>0` 会 `cublasCreate` 失败；只开 `--workers 4`、不锁页则正常（1455 报错是锁页 + 多 worker 一起时的表现）。

## 九、一键复跑（`run.ps1`）

依赖清单在 `requirements.txt`（base 环境 CPU 也够跑数据、规则基线、推理；`geopandas` 只在重渲拟真图件时需要）。

```powershell
.\run.ps1 env        # 查解释器与依赖（缺哪个会直接点名）
.\run.ps1 synth      # 重渲 800 张合成图件 + 数据自检
.\run.ps1 rules      # 规则法基线 + 评测，无需权重，CPU 约 1 min（复现 mAP@0.5 = 0.8142）
.\run.ps1 train      # 训练 600 步（有卡自动用卡，CPU 约 21 min）
.\run.ps1 eval       # 模型在 test 上的评测（需 model/best.pt）
.\run.ps1 cross      # 跨版式 25 张（inside_r）
.\run.ps1 fakereal   # 重渲 20 张拟真图件 + 闸门留出验证
.\run.ps1 doctor     # 体检 CLI 跑一张样例
.\run.ps1 test       # 单测（5 条）
```

权重（`model/best.pt` 等 145 MB）与合成图件都不入仓：新机器要复现模型指标，路径是 `synth` → `train` → `eval`；只想验规则法跑 `rules` 一步就够。`run.cmd` 是同一脚本的 cmd 薄壳，`run.cmd rules` 等价。

