# Inputs and measurements · 数据与测量

[Home](../README.md) · [中文首页](../README.zh-CN.md) · [Reproduction](reproduction.md)

## One calibrated leaf

Use an upright RGB leaf crop at **60 pixels per millimetre**. Do not resize an arbitrary photograph to match the example dimensions. The model accepts variable image sizes. Its length estimates, component area cutoffs and grading rules assume the calibrated scale. The example runs without a dataset manifest.

```bash
python predict.py --image examples/leaf.png --output-dir outputs/example
```

| Output | Meaning |
| --- | --- |
| `mask.png` | Native single-channel labels. 0 background, 1 healthy, 2 susceptible (S), 3 resistant (R) |
| `preview.png` | Grey background, green healthy tissue, red susceptible lesions (S) and gold resistant lesions (R) |
| `measurements.json` | Lesion counts, lengths, area fractions, grade and per-component measurements |
| `tiles.json` | Scale, windows, RLoc crops, checkpoint digests, device and precision |

The example [image](../examples/leaf.png) is the unmodified BlastLeaf test crop `rectified_509_res59__leaf_003.png`. The [reference output](../examples/mask.png) is a prediction from seed 100 on an RTX 5070 Ti. The [overview](../examples/prediction.png) displays the same data horizontally. The image is credited to the [HiBlastNet / BlastLeaf authors](https://github.com/Ethan-Zhu-code/HiBlastNet), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The outlined regions in the two strips correspond to the three aligned detail panels below. The middle enlargement overlays lesion classes on the RGB crop. The right panel shows the unfiltered class map. To rebuild the figure from the bundled files, install `requirements-research.txt` and run `python -m reproduction.plot_example` in the project root. No weights are needed. The figure uses Georgia and Segoe UI when available, with DejaVu Serif and DejaVu Sans as fallbacks.

Use `--device cpu` for FP32 inference. Full CUDA inference requires BF16 support. Individual pixels can vary across devices.

## A4 board photograph

Print the [A4 board](../examples/reference-board-a4.svg) at actual size and verify that a marker is 16 mm wide. Place detached leaves flat, without overlap. Keep both marker columns visible.

```bash
python predict.py --photo board.jpg --output-dir outputs/board
```

Inspect `rectified_preview.jpg` and `leaf_locations.jpg` before interpreting `summary.csv`. Each `leaves/leaf_*/` folder holds the crop, raw labels, overlay, geometry and measurements. Calibration failure stops the pipeline. A crop with no predicted leaf has no grade.

## BlastLeaf

BlastLeaf supplies the images, pixel labels and splits for training and testing. Its 707 leaves contain 71,255 annotated S and R components. The [supporting data](reproduction.md#verify-the-supporting-data) include standalone checks of the paper tables. The [repository analyses and sampling replay](reproduction.md#recalculate-the-archived-results) also use the records in `reproduction/protocol/`.

| Resource | OneDrive | Baidu Netdisk |
| --- | --- | --- |
| 707 calibrated leaves, masks and geometry | [Dataset](https://1drv.ms/u/c/1495c176035c0989/IQCrwwXhApP_TpZNFzTIXQelAe2YA5BwKQ68frvLGekOpbQ?e=dtETWr) | [Download](https://pan.baidu.com/s/1K6AEge89TWjPSs5MAovVrg?pwd=p1p6) · `p1p6` |
| 30 original board photographs, optional | [Photos](https://1drv.ms/u/c/1495c176035c0989/IQBtNABm1JC3SIWQSa1nlXPRAYTeY_4OhdFh1d5rHNjfLeA?e=g9yzBJ) | [Download](https://pan.baidu.com/s/1EUgH1kOioeeU1JFz02Q_cw?pwd=ek4a) · `ek4a` |

Place the folder containing `manifest.csv` and `split_summary.json` at `data/blastleaf/` or pass `--dataset-root PATH`. Each of `train/`, `val/` and `test/` contains `images/`, `masks/` and `relations/`. Keep file names and relative paths. The splits contain 503, 104 and 100 leaves from 198, 43 and 42 source photographs respectively. Leaves from one photograph stay together.

The photograph split used seed **`20260711`** (`split_seed` in `split_summary.json`). To reproduce it, sort the 283 unique source photograph IDs in ascending order by `hashlib.sha256(f"20260711\0{source_id}".encode("utf-8")).digest()`. Assign the first 198 photographs to training, the next 43 to validation and the last 42 to testing.

## Reporting rules

The default count and length threshold is 24 pixels per 8-connected same-class component. Use `--min-component-area-px 72` for the sensitivity analysis. The raw class map and raw lesion fraction retain all pixels. The area fraction uses the leaf area of the same mask. See [the grading rule](../hiblastnet/leaf_grading.py) for the 0–9 decision boundaries.

## 中文速查

- 单叶图长轴竖直，标定为 60 像素/mm。任意照片直接缩放到示例尺寸无法保证尺度正确。
- 标定板按 A4 实际尺寸打印，标记边长应为 16 mm。叶片平铺、不重叠，两列标记均需可见。评级前先核对叶片定位图。
- `mask.png` 是 0–3 的原始标签图，普通看图软件中接近全黑。`preview.png` 用浅灰色表示背景、绿色表示健康组织、红色表示感病型病斑（S）、金黄色表示抗病型病斑（R）。`measurements.json` 记录测量值、等级和病斑明细。
- 示例图蓝框标出同一区域，放大后从左到右依次为原图、病斑叠加图和未过滤的预测掩膜。安装 `requirements-research.txt` 后，在项目根目录运行 `python -m reproduction.plot_example` 即可用随附文件重新绘图，无需权重。
- 评估数据集时，将含 `manifest.csv` 的目录放到 `data/blastleaf/`。上表第二组原图仅用于测试整板流程。
