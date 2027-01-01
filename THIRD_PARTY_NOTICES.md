# Third-party notices

Parts of this repository are adapted from the open-source projects below. Each remains under its own license; the full texts are in [`licenses/`](licenses/).

| Component | Files | Upstream | License |
| --- | --- | --- | --- |
| GCNet (backbone of HiBlastNet) | `hiblastnet/models/gcnet.py` (GCNet-S backbone; the BC-MSRR branch and auxiliary heads are new) | [gyyang23/GCNet](https://github.com/gyyang23/GCNet) | MIT, [`licenses/GCNET_LICENSE.txt`](licenses/GCNET_LICENSE.txt) |
| PIDNet | `hiblastnet/models/pidnet.py` | [XuJiacong/PIDNet](https://github.com/XuJiacong/PIDNet) | MIT, [`licenses/PIDNET_LICENSE.txt`](licenses/PIDNET_LICENSE.txt) |
| SCTNet | `hiblastnet/models/sctnet.py` | [xzz777/SCTNet](https://github.com/xzz777/SCTNet) | MIT, [`licenses/SCTNET_LICENSE.txt`](licenses/SCTNET_LICENSE.txt) |
| EfficientViT | `hiblastnet/models/efficientvit.py` | [mit-han-lab/efficientvit](https://github.com/mit-han-lab/efficientvit) | Apache 2.0, [`licenses/EFFICIENTVIT_LICENSE.txt`](licenses/EFFICIENTVIT_LICENSE.txt) |
| SegFormer | `hiblastnet/models/segformer*.py` | [NVlabs/SegFormer](https://github.com/NVlabs/SegFormer) | NVIDIA Source Code License, non-commercial research and evaluation use only, [`licenses/SEGFORMER_LICENSE.txt`](licenses/SEGFORMER_LICENSE.txt) |
| DeepLabV3-ResNet50 | provided by torchvision | [pytorch/vision](https://github.com/pytorch/vision) | BSD 3-Clause (installed package) |

The SegFormer files may be used only for non-commercial research or evaluation. Users who need commercial use should remove the SegFormer comparison model.

The U-Net comparison model (`hiblastnet/models/unet.py`) is an independent implementation of the architecture of Ronneberger et al. (2015) written for this repository.

## SCTNet

`hiblastnet/models/sctnet.py` is adapted from the official SCTNet implementation, Copyright (c) 2024 Zhengze Xu, MIT License.

## EfficientViT

`hiblastnet/models/efficientvit.py` is adapted from the official EfficientViT implementation, Copyright 2023 Han Cai, licensed under the Apache License, Version 2.0.

## LRFormer-S

`hiblastnet/models/lrformer.py` adapts the encoder and LRHead from
[LRFormer](https://github.com/yuhuan-wu/LRFormer/tree/59f276481f48acfd99168aa211fa20442d342cb8)
for the local PyTorch training and inference interfaces. The [Apache License, Version 2.0](licenses/EFFICIENTVIT_LICENSE.txt) is included in this repository.

## C₂BPNet-Small

`hiblastnet/models/c2bpnet.py` and `hiblastnet/models/c2bpnet_head.py` implement the
MSCANgcaa encoder and DSCS decoder described in
[C₂BPNet](https://github.com/JLab724/C2BPNet/tree/09bc61b9c49933fd7f7643261090da6dea2ce60e).
Copyright (c) OpenMMLab. All rights reserved.

## SegMAN-S

`hiblastnet/models/segman.py` and `hiblastnet/models/segman_scan.py` implement the
S encoder and 144-channel ADE decoder following
[SegMAN](https://github.com/yunxiangfu2001/SegMAN/tree/33c9c261a26d80853f4e50930877ca2863016ae4).
The upstream decoder carries this notice.

> Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
>
> This work is licensed under the NVIDIA Source Code License

The two neighborhood attention implementations share the PyTorch operations
in `c2bpnet_head.py`. [NATTEN 0.17.3](https://github.com/SHI-Labs/NATTEN/releases/tag/v0.17.3)
and the SegMAN oflex CUDA kernels are optional and distributed separately.
The [build helper](reproduction/build_segman_oflex.py) uses a local SegMAN checkout.
