![HiBlastNet — Rice leaf blast lesion segmentation](.github/media/hiblastnet-banner-clean.png)

[简体中文](README.zh-CN.md) · [BlastLeaf dataset](docs/dataset.md#blastleaf) · [Training](docs/training.md) · [Reproduction](docs/reproduction.md) · [Supporting data](https://github.com/Ethan-Zhu-code/HiBlastNet/releases/latest/download/HiBlastNet_supporting_data.zip)

**HiBlastNet** segments rice blast lesions on calibrated whole-leaf images. It measures susceptible-type (S) and resistant-type (R) lesions separately and assigns a seedling severity grade from 0 to 9.

## Quick start

Download `HiBlastNet_Weights.zip` (125.41 MB) from [OneDrive](https://1drv.ms/u/c/1495c176035c0989/IQDySW3vjRLiTL4dIZnHhW9UARolikX_-QEtZeCO9bSZT7Y?e=0CPgN5) or [Baidu Netdisk](https://pan.baidu.com/s/1nzSYsZE9Kc0D1mM_XQ-w9w?pwd=prcd) (code `prcd`). Extract it into the project root so the checkpoints are in `weights/`.

With Python 3.11, run the included example on CPU.

```bash
python -m pip install -r requirements.txt
python predict.py --image examples/leaf.png --device cpu
```

The example gives **18 S lesions, 9 R lesions and grade 5**. The mask, preview and measurements are saved in `outputs/`.

![Example leaf, predicted mask and enlarged lesions. Red marks S lesions and gold marks R lesions.](examples/prediction.png)

For your own images, follow the [calibration guide](docs/dataset.md) or use the [printable A4 board](examples/reference-board-a4.svg).

---

[MIT license](LICENSE) · [Third-party terms](THIRD_PARTY_NOTICES.md) · [Example image credit](docs/dataset.md#one-calibrated-leaf)
