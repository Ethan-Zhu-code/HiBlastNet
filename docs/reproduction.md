# Reproducing the experiments

[Home](../README.md) · [Input format](dataset.md) · [Training recipes](training.md)

## Downloads

Choose the files for your task and extract them into the project root. No files are fetched automatically.

| Task | Required files |
| --- | --- |
| Run HiBlastNet on the example | [HiBlastNet weights](../README.md#quick-start) for seeds 100, 101 and 102. The ZIP places nine checkpoints in `weights/`. |
| Recalculate the paper tables | [Supporting data](https://github.com/Ethan-Zhu-code/HiBlastNet/releases/latest/download/HiBlastNet_supporting_data.zip) and [SHA256SUMS](https://github.com/Ethan-Zhu-code/HiBlastNet/releases/latest/download/SHA256SUMS) for the data ZIP. No weights or images are needed. |
| Run inference on the test set | [BlastLeaf](dataset.md#blastleaf) and checkpoints for the selected model. |

The SHA-256 digest of `HiBlastNet_Weights.zip` (125,407,868 bytes) is `07766e7a9da4507d0b321f4ce0e4cba7a060d965763b305c5c38512d193879d9`.

Only HiBlastNet weights are distributed. The nine comparison models have [training configurations](../configs/baselines/) and implementations. The [checkpoint index](../configs/checkpoints.json) records reference paths and digests for experiment verification.

## Verify the supporting data

For standalone verification, extract `HiBlastNet_supporting_data.zip` anywhere. Run these commands inside the extracted `HiBlastNet_supporting_data/` directory containing `README.md` and `verify.py`. The quick check needs only Python 3.10 or later. Full verification uses NumPy to recompute the formal comparison, ablation and timing intervals.

```bash
python verify.py --quick
python -m pip install numpy
python verify.py
```

The ten-model comparison is in `segmentation/model_comparison.csv`. The other directories cover `expert_assessment/`, `ablations/`, `measurements/`, `timing/`, `statistics/` and `reproducibility/`. The [repository checks](#recalculate-the-archived-results) also use the scale and localizer records in [reproduction/protocol/](../reproduction/protocol/).

## Run the benchmark

Install `python -m pip install -r requirements-research.txt` and set up [BlastLeaf](dataset.md). All commands on this page are inference or analysis only.

```bash
python evaluate.py --list
python evaluate.py --seed all --split test
python evaluate.py --stage A --seed 100
python evaluate.py --method hiblastnet_h0 --seed 100
```

Each run writes a new directory under `outputs/evaluation/` with raw masks, window records, model and dataset fingerprints, per-leaf results and `metrics.json`. The `paper` field reports percentages where appropriate. `--seed all` produces `summary.csv` with the three runs, arithmetic means and sample standard deviations. `--visualize` adds qualitative panels.

Use `--model-path FILE` for a standalone checkpoint with architecture metadata. To load a complete model that you trained, pass `--custom-weights --weights-dir DIR` with the same three filenames per seed. Custom outputs are stored separately. Load only trusted checkpoints.

### Training and inference selectors

| Selector | Network |
| --- | --- |
| `--method gcnet` | Adapted GCNet-S baseline |
| `--method gcnet_bc` | BC-MSRR control with auxiliary boundary supervision |
| `--method gcnet_lcjs` | LCJS only |
| `--method hiblastnet_h0` | HiBlastNet w/o refiners (BC-MSRR and LCJS) |
| `--stage A` | HiBlastNet w/o refiners, with BatchNorm folded |
| `--stage B` | A with local refiner L |
| `--stage C` | A with G-RLoc |
| `--stage D` | A with L and RLoc, pixel cutoff only |
| `--stage E` or no selector | HiBlastNet with L and G-RLoc |

The main network and L use overlapping 1024 × 640 windows, strides of 768 × 480, batch size four and FP32 Hann fusion. CUDA uses FP16 for the first two modules and BF16 for RLoc. The localizer revisits resistant-lesion candidates at native resolution. Its eight-pixel admission criterion is separate from the 24-pixel reporting cutoff.

Weights for the first three training controls are not distributed. Their [training configurations](../configs/ablations/) and archived statistics are included. To run fresh inference for those rows, supply matching checkpoints. The weights archive supports all remaining rows. For an external model, use the method name shown by `--list` and the matching weights.

### Comparison models

Prepare [BlastLeaf](dataset.md#blastleaf) and train a comparator using its [configuration](../configs/baselines/). For example, run LRFormer-S with seed 100 and pass its best EMA export to evaluation.

```bash
python train.py --config configs/baselines/lrformer_s.yaml --seed 100
python evaluate.py --method lrformer_s --model-path PATH/TO/checkpoint_best_ema.pth
```

Replace `PATH/TO` with the training run directory. For three seeds, preview the expected filenames with `python evaluate.py --method lrformer_s --seed all --dry-run`. Place the three EMA exports at those paths and run `python evaluate.py --method lrformer_s --seed all --custom-weights`. See [training examples](training.md#comparison-models) and [optional CUDA operators](training.md#optional-cuda-operators).

### Resolution and latency

```bash
python reproduction/evaluate_resolution.py
python reproduction/benchmark_latency.py --method hiblastnet
```

The first command checks annotation retention after resizing. Fresh scale comparisons require separate checkpoints for the native baseline (`--arm native`) and resized model (`--arm resized --resized-model FILE`). The weights archive excludes both and the three out-of-fold training checkpoints. Use `tables.py` below to recalculate the published scale comparison.

For latency use an idle CUDA device. The RTX 4080 benchmark used seed 100. The paper used 104 validation leaves in each direction, with a full warm-up, from PNG decoding to synchronized CPU labels. `--smoke` runs two leaves to test the interface. It does not estimate paper latency.

For one comparator, run `python reproduction/benchmark_latency.py --method lrformer_s` or substitute a method from `evaluate.py --list`. The `--method all` option times the ten formal models and four inference controls in Table S8. Supply the nine comparator checkpoints from the [reference index](../configs/checkpoints.json) for this timing run. For the original SegMAN-S and C₂BPNet-Small timing settings, enable the [optional CUDA operators](training.md#optional-cuda-operators).

## Recalculate the archived results

Install the research dependencies and extract `HiBlastNet_supporting_data.zip` into the project root. Confirm that `HiBlastNet_supporting_data/verify.py` sits one level below `evaluate.py`. Leave `reproduction/protocol/rloc_centers.csv.gz` compressed. Run these commands from the project root without a GPU, dataset or weights.

```bash
python reproduction/tables.py
python reproduction/training_ablation.py
python reproduction/prepare_refiners.py check --replay-sampling
python -m unittest discover -s tests
```

- `tables.py` checks 520 test summaries, 468 paired contrasts, two scale controls and 14 timing series.
- `training_ablation.py` checks 56 summaries and 16 paired contrasts for the baseline, BC-MSRR alone, LCJS alone and the folded main network (stage A). It pools unfiltered counts within each seed before computing one-to-one scores. Run `verify.py` in the supporting data for all 15 internal configurations.
- `prepare_refiners.py` checks 127,917 crop locations and 72 epoch plans from the repository. Tests requiring the external archive are skipped if it is absent.

## Interpretation

- **Accuracy.** Lesion Dice averages the S and R Dice scores. One-to-one matching pairs predictions with references within each leaf and class before grouping by size. All-size F1 uses IoU ≥ 0.50. Small recall uses IoU ≥ 0.10 for the 351 references of at most 32 pixels. Both use unfiltered predictions. In the separate 24-pixel detection analysis, only predictions are filtered. Counts and maximum lengths apply the cutoff to both sides. Raw area fractions retain every component.
- **Boundary F1.** Compute the harmonic mean of boundary precision and recall per leaf and class with a two-pixel tolerance. Two empty boundaries score one. A single empty boundary or no matches score zero. Average over leaves and classes within each seed. With LCJS alone (BC-MSRR disabled), the three-seed mean ± sample SD is **71.68 ± 0.68%**.
- **Uncertainty.** Report means and sample SDs over seeds 100, 101 and 102. Paired 95% intervals use 10,000 resamples of the 42 test photographs, shared across methods and seeds (training bootstrap seed 20261030). Two candidate configurations were compared on the internal test set before selection. The intervals do not account for this choice.
- **Grading.** Five blinded experts scored 100 external leaves from 89 photographs. With the 24-pixel cutoff, the fixed seed-100 model achieved mean QWK 0.975 against the rounded mean grade of four experts, rotating the held-out expert. This measures grading agreement. External pixel-level generalization remains untested.
