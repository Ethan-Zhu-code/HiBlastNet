![HiBlastNet 水稻叶瘟病斑分割](.github/media/hiblastnet-banner-clean.png)

[English](README.md) · [BlastLeaf 数据集](docs/dataset.md#blastleaf) · [训练说明](docs/training.md) · [论文复现](docs/reproduction.md) · [补充数据](https://github.com/Ethan-Zhu-code/HiBlastNet/releases/latest/download/HiBlastNet_supporting_data.zip)

**HiBlastNet** 从标定后的水稻整叶图像中分割稻瘟病斑，分别测量感病型（S）和抗病型（R）病斑，并评定苗期病级（0–9 级）。

## 快速开始

从 [OneDrive](https://1drv.ms/u/c/1495c176035c0989/IQDySW3vjRLiTL4dIZnHhW9UARolikX_-QEtZeCO9bSZT7Y?e=0CPgN5) 或[百度网盘](https://pan.baidu.com/s/1nzSYsZE9Kc0D1mM_XQ-w9w?pwd=prcd)（提取码 `prcd`）下载 `HiBlastNet_Weights.zip`（125.41 MB）。解压到项目根目录，确认权重文件位于 `weights/` 下。

使用 Python 3.11，在 CPU 上运行仓库自带的示例。

```bash
python -m pip install -r requirements.txt
python predict.py --image examples/leaf.png --device cpu
```

示例叶片检出 **18 个感病型病斑、9 个抗病型病斑，病级为 5 级**。掩膜、预览图和测量结果保存在 `outputs/` 下。

![整叶图像、预测掩膜和局部放大图。红色为感病型病斑，金色为抗病型病斑。](examples/prediction.png)

处理自己的图像时，请参阅[标定指南](docs/dataset.md)或使用[可打印的 A4 标定板](examples/reference-board-a4.svg)。

---

[MIT 许可](LICENSE) · [第三方条款](THIRD_PARTY_NOTICES.md) · [示例图像来源](docs/dataset.md#one-calibrated-leaf)
