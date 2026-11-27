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

python detect.py --train --epochs 3 --limit 600 --max-iters 160 --batch 2 --size 400 --resume --model-dir model
python detect.py --infer --split test --weights model/best.pt --out build/preds_model_test.json
python eval.py --pred build/preds_model_test.json --split test --out build/eval_model_test.json
python figs.py                      # 出 docs/fig_results.png（A4 横版、200 dpi）
```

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

## 七、已知局限

1. 测试集与训练集版式分布一致，没有跨版式样本：三种图例位置在训练集都已出现，模型实际是在同分布上评测，换一种版式（图例居中、比例尺竖排）未验证。
2. 合成域与真实图件存在差异：真实图件来自不同 dpi、不同制图软件与截图缩放，检测器在域外会掉分，需用真实图件单独验证并如实报告。
3. 字体：本机 `simsun.ttc` 带内嵌点阵表（EBLC/EBDT），matplotlib 3.11.2 在 ≥9.5 pt 时不输出汉字；`fontkit.py` 抽出字面并删点阵表后恢复正常。该现象未在其他机器验证，换机器需重跑 `fontkit.ensure_simsun()`。
4. 色标与图例同在图廓内右侧时，色标的数值标注与底图色块相邻，框可能部分落在图廓外沿，训练时按原始框使用，不做裁剪。

## 八、依赖

`matplotlib`、`numpy`、`scipy`、`Pillow`、`torch` 与 `torchvision`。当前机器版本：matplotlib 3.11.2、numpy 2.5.5、scipy 1.18.1、torch 2.15.0+cpu、torchvision 0.29.2+cpu。
