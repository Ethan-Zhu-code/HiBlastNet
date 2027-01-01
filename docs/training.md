# Training HiBlastNet

[Home](../README.md) · [Dataset](dataset.md) · [Evaluation](reproduction.md)

Training has three parts. The main network and local refiner share a seed. The resistant-lesion localizer (RLoc) uses a common bank of held-out predictions. If you only need predictions or reported statistics, use the [evaluation commands](reproduction.md).

The commands below assume the [BlastLeaf layout](dataset.md), `requirements-research.txt` and a CUDA GPU with BF16 support. Use separate output folders for each seed. The examples use seed 100.

## 1. Main network

```bash
python train.py --config configs/hiblastnet.yaml --seed 100
```

[The configuration](../configs/hiblastnet.yaml) trains GCNet-S with BC-MSRR and the LCJS objective. Each of 140 epochs uses 2,000 online crops of 1024 × 640 pixels. The optimizer is Adam with three warm-up epochs and cosine decay. Validation every five epochs selects the EMA with the highest full-leaf lesion Dice. The trainer saves a resumable checkpoint and a deployment export named `current_bc_lcjs_seed100.pth`.

In the next commands, replace `outputs/own100` with the directory that contains your deployment export. Paths in a training YAML are relative to that file. Command-line paths are relative to the working directory.

## 2. Local refiner

```bash
python reproduction/train_refiners.py local --seed 100 --custom-weights --weights-dir outputs/own100 --output-dir outputs/own100
```

The main network stays frozen. L starts with zero correction and learns to transfer logit mass between healthy and resistant tissue. It uses FP16, Adam, batch size four, 500 warm-up updates and cosine decay. `L_100.pth` holds the EMA after 5,000 updates and records the matching main network's tensor digest.

## 3. Shared out-of-fold bank

The [fold assignments](../reproduction/protocol/oof_folds.csv) divide 198 training photographs into three disjoint groups. Each fold fits a main-network model for 40 epochs on 132 photographs and produces predictions for the other 66. The bank uses only the 503 training leaves in [the input list](../reproduction/protocol/refiner_inputs.csv).

The following two checks perform no optimization.

```bash
python reproduction/prepare_refiners.py check --dataset-root data/blastleaf
python reproduction/prepare_refiners.py folds --dataset-root data/blastleaf
```

If you need to fit new fold models, run the next three commands. You can skip these fits when you have the three original `OOF-N/latest.pth` checkpoints.

```bash
python reproduction/train_refiners.py fold --fold 1 --output-dir outputs/folds
python reproduction/train_refiners.py fold --fold 2 --output-dir outputs/folds
python reproduction/train_refiners.py fold --fold 3 --output-dir outputs/folds
```

Use an empty bank directory. Omit `--custom-folds` for the original [recorded checkpoint hashes](../reproduction/protocol/additional_checkpoints.json).

```bash
python reproduction/prepare_refiners.py bank --folds-dir outputs/folds --custom-folds --bank-dir outputs/rloc_bank
```

This computes native-resolution logits and targets. A newly built bank generates its own sampling locations. The optional archived coordinates are used only when explicitly replaying the original schedule.

## 4. RLoc and evaluation

```bash
python reproduction/train_refiners.py rloc --bank-dir outputs/rloc_bank --seed 100 --output-dir outputs/own100
python evaluate.py --seed 100 --custom-weights --weights-dir outputs/own100
```

RLoc uses 256 × 256 views, a 32-pixel halo and a supervised 192 × 192 core. Training uses AdamW, BF16, gradient clipping at 5 and 24 epochs of 320 updates. The final EMA at update 7,680 is `RLoc_100.pth`. See [the refiner objectives](../hiblastnet/training/refiners/heads.py) and [sampling rules](../hiblastnet/training/refiners/sampling.py).

For seeds 101 and 102, repeat the main network, L and RLoc fits with the new seed. Reuse the same fold bank. Deployment loads three matching files and never needs the bank.

## Other experiments

Run `python train.py --config PATH` with a [baseline](../configs/baselines/) or [ablation](../configs/ablations/) YAML. For the Blob loss, use `python reproduction/train_blob_loss.py --config configs/ablations/gcnet_bc_blob.yaml --blob-weight 0.3`. The whole-leaf resize experiment uses `configs/ablations/gcnet_resize.yaml` and seed 100.

The reference environment used Linux, PyTorch 2.5.1+cu121 and an RTX 4080. Initialization fingerprints can differ across platforms and PyTorch versions. The sampling replay checks crop locations and epoch plans independently of these fingerprints.

## Comparison models

SegMAN-S, LRFormer-S and C₂BPNet-Small use the same 1024 × 640 crops, 140 epochs, 2,000 crops per epoch and cross-entropy plus Dice loss as the SegFormer-B1 comparison. They start from random weights. Choose one command and repeat it with seeds 101 and 102 for the other runs.

~~~bash
python train.py --config configs/baselines/segman_s.yaml --seed 100
python train.py --config configs/baselines/lrformer_s.yaml --seed 100
python train.py --config configs/baselines/c2bpnet_small.yaml --seed 100
~~~

At the best validation score, comparison runs with EMA save `checkpoint_best_ema.pth` for [evaluation](reproduction.md#comparison-models). Use `checkpoint_best.pth` to resume training.

All three use ordinary PyTorch operations by default. No Transformers package is required. The two optional acceleration settings below apply to training, prediction and evaluation. The default path accepts the same model weights, but its speed, memory use and floating-point results can differ.

## Optional CUDA operators

Only SegMAN-S and C₂BPNet-Small use these extensions. Leave the variables unset for the PyTorch implementations. For the accelerated runs, use the following settings only for the relevant process.

| Model | Additional operators | Environment variable |
| --- | --- | --- |
| C₂BPNet-Small | NATTEN 0.17.3 | `BLASTSEG_C2BPNET_ATTENTION=natten` |
| SegMAN-S | NATTEN 0.17.3 and `selective_scan_cuda_oflex` | `BLASTSEG_SEGMAN_BACKEND=cuda` |

The reference GPU runs used Linux x86-64, Python 3.10 and PyTorch 2.5.1+cu121. Choose a compatible [NATTEN 0.17.3 wheel](https://github.com/SHI-Labs/NATTEN/releases/tag/v0.17.3) for the Python, PyTorch and CUDA versions in your environment. On Linux, set `WHEEL` to its local file path. The following commands unpack the wheel in a separate directory and enable it for one run.

~~~bash
ops="$PWD/outputs/comparison_ops"
python -m zipfile -e "$WHEEL" "$ops"
PYTHONPATH="$ops${PYTHONPATH:+:$PYTHONPATH}" BLASTSEG_C2BPNET_ATTENTION=natten \
  python train.py --config configs/baselines/c2bpnet_small.yaml --seed 100
~~~

For SegMAN-S, also put a compatible `selective_scan_cuda_oflex.so` in that directory. To build it, set `SEGMAN_SRC` to a local checkout of [SegMAN at 33c9c26](https://github.com/yunxiangfu2001/SegMAN/tree/33c9c261a26d80853f4e50930877ca2863016ae4) and use a compatible CUDA toolkit, C++ compiler and Ninja. Skip the build command if the extension is already present.

~~~bash
python reproduction/build_segman_oflex.py --source "$SEGMAN_SRC" --output "$ops"
PYTHONPATH="$ops${PYTHONPATH:+:$PYTHONPATH}" BLASTSEG_SEGMAN_BACKEND=cuda \
  python train.py --config configs/baselines/segman_s.yaml --seed 100
~~~
