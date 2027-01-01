"""Explicit fitting commands. Nothing in this module is run by evaluation or verification."""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ... import train
from ...metrics.benchmark import write_csv
from ...inference.network import model_from_checkpoint
from ...utils.release import resolve_weight, state_digest
from .heads import objective
from .prepare import load_bank, save_new
from .protocol import assignments, local_head, rloc_head, training_args
from .sampling import EPOCHS, STEPS, Batches, samples


def setup(seed):
    if not torch.cuda.is_available():
        raise RuntimeError("The original fitting recipes require CUDA.")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    train.seed_everything(seed)


def learning_rate(step, *, warmup, total, initial, peak, minimum):
    if not 0 <= step < total:
        raise ValueError("Update outside the fixed schedule")
    if step < warmup:
        return peak * (initial + (1 - initial) * step / (warmup - 1))
    t = (step - warmup) / (total - warmup - 1)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * t))


def loader(args, fold=None):
    groups, cases = assignments()
    expected = {c["sample_id"] for c in cases if int(c["fold"]) != fold}
    held = {source for source, n in groups.items() if n == fold}
    data = train.build_dataloaders(args, training_only=True, excluded_sources=held)
    if data["val_records"] or {r.sample_id for r in data["train_records"]} != expected:
        raise ValueError("Unexpected split in the training loader")
    result = data["train_loader"]
    if len(result) != 500 or result.batch_size != 4:
        raise ValueError("Expected 500 updates with 4 crops each")
    return result


def fit_fold(dataset_root, output, fold):
    """Fit one training-only B0 model for a held-out source group. No model selection."""
    setup(100)
    dest = output / f"OOF-{fold}"
    dest.mkdir(parents=True, exist_ok=False)
    args = training_args(dataset_root, dest, 100)
    args.epochs = 40
    batches = loader(args, fold)
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    net = train.build_training_model(args).cuda()
    ema = train.ModelEMA(net)
    optimizer = train.build_optimizer(
        args.optimizer, net.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = train.build_scheduler(args.scheduler, optimizer, epochs=args.epochs, min_lr=args.min_lr)
    criterion = train.build_loss(args.loss, **train.loss_kwargs_from_args(args)).cuda()
    scaler = torch.amp.GradScaler("cuda")
    history = []
    for epoch in range(1, args.epochs + 1):
        batches.dataset.set_epoch(epoch)
        criterion.cpmr_output_scale = min(1.0, epoch / 3.0)
        result = train.train_one_epoch(
            net,
            batches,
            optimizer,
            criterion,
            scaler,
            torch.device("cuda"),
            epoch,
            args.num_classes,
            amp_enabled=True,
            non_blocking=args.non_blocking,
            ema=ema,
            warmup_epochs=args.warmup_epochs,
            warmup_bias_lr=args.warmup_bias_lr,
            warmup_momentum=args.warmup_momentum,
        )
        if not math.isfinite(result["loss"]) or ema.updates != 500 * epoch:
            raise RuntimeError(f"OOF-{fold} failed at epoch {epoch}")
        history.append(
            dict(epoch=epoch, updates=ema.updates, loss=result["loss"], lr=optimizer.param_groups[0]["lr"])
        )
        write_csv(dest / "epochs.csv", history)
        print(history[-1], flush=True)
        scheduler.step()
    save_new(
        dict(init=dict(fold=fold, seed=100, validation_count=0), epoch=40, ema=ema.state_dict()),
        dest / "latest.pth",
    )


def fit_local(dataset_root, weights_dir, output, seed, *, custom=False):
    """Refine H/R logits with the seed-matched deployed H0 frozen throughout."""
    setup(seed)
    path, digest = resolve_weight(weights_dir, "hiblastnet_h0", seed, custom=custom)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not ck.get("model_deploy")
        or ck.get("seed", seed) != seed
        or not ck["model_config"]["gcnet_multiscale_detail_refinement"]
    ):
        raise ValueError("Expected the deployed H0 of the same seed")
    work = output / f"fit_L_{seed}"
    work.mkdir(parents=True, exist_ok=False)
    args = training_args(dataset_root, work, seed)
    batches = loader(args)
    trunk = model_from_checkpoint(ck, "cuda").eval().requires_grad_(False)
    h0 = state_digest(trunk)
    settings = train.loss_kwargs_from_args(args)
    # Train on corrected logits only. Main-network auxiliary predictions are frozen.
    settings.update(lesion_aux_weight=0.0, gcnet_refinement_boundary_weight=0.0)
    criterion = train.build_loss(args.loss, **settings).cuda()
    head = local_head().cuda().train()
    ema = train.ModelEMA(head)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    history = []
    for epoch in range(1, 11):
        batches.dataset.set_epoch(epoch)
        criterion.cpmr_output_scale = min(1.0, epoch / 3.0)
        losses = []
        skips = 0
        for index, batch in enumerate(batches):
            step = (epoch - 1) * 500 + index
            x, y = batch["image"].cuda(), batch["mask"].cuda()
            meta = {k: batch[k].cuda() for k in ("small_instance_weight", "component_labels")}
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = learning_rate(
                step, warmup=500, total=5000, initial=0.1, peak=1e-4, minimum=1e-6
            )
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                base = trunk(x)["out"]
            with torch.autocast("cuda", dtype=torch.float16):
                corrected = head(x, base)
                loss, _, parts = criterion.compute_from_output({"out": corrected}, y, meta)
            if step == 0:
                required = {
                    "main",
                    "tversky",
                    "small_instance",
                    "cpmr_direct",
                    "cpmr_healthy",
                    "lesion_boundary",
                }
                if not torch.equal(corrected, base) or not required.issubset(parts):
                    raise RuntimeError("Check L initialization and LCJS configuration")
            scaler.scale(loss).backward()
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skips += int(scaler.get_scale() < before)
            ema.update(head)
            losses.append(loss.detach().float())
        mean = torch.stack(losses).mean().item()
        if not math.isfinite(mean) or skips >= 25:
            raise RuntimeError(f"L failed at epoch {epoch}")
        history.append(dict(epoch=epoch, loss=mean, updates=ema.updates, amp_skips=skips))
        write_csv(work / "epochs.csv", history)
        print(history[-1], flush=True)
    if h0 != state_digest(trunk) or ema.updates != 5000:
        raise RuntimeError("Unexpected trunk or number of updates")
    save_new(
        dict(name="L", seed=seed, updates=ema.updates, h0=h0, source_sha256=digest, ema=ema.ema.state_dict()),
        output / f"L_{seed}.pth",
    )


@torch.no_grad()
def update_average(average, model, updates):
    beta = min(0.995, 1.0 - 1.0 / (updates + 2.0))
    state = model.state_dict()
    for key, value in average.state_dict().items():
        if value.is_floating_point():
            value.lerp_(state[key], 1 - beta)
        else:
            value.copy_(state[key])


def fit_rloc(bank, output, seed, workers):
    """Use one shared set of out-of-fold B0 features for all three RLoc seeds."""
    setup(seed)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required for RLoc fitting")
    files, pool = load_bank(bank)
    work = output / f"fit_RLoc_{seed}"
    work.mkdir(parents=True, exist_ok=False)
    net = rloc_head(seed).cuda().to(memory_format=torch.channels_last)
    ema = deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01, fused=True)
    plans = [samples(pool, epoch, seed) for epoch in range(1, EPOCHS + 1)]

    loader = DataLoader(
        Batches(files, np.concatenate(plans)),
        batch_size=None,
        num_workers=workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
    )
    iterator = iter(loader)
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        losses = []
        for index in range(STEPS):
            step = (epoch - 1) * STEPS + index
            batch = next(iterator).cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = learning_rate(
                step, warmup=STEPS, total=STEPS * EPOCHS, initial=0.06, peak=0.0015, minimum=0.000015
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = net(batch[..., :11])
            loss, _ = objective(predictions, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            update_average(ema, net, step + 1)
            losses.append(loss.detach())
        value = torch.stack(losses).mean().item()
        if not math.isfinite(value):
            raise RuntimeError(f"RLoc failed at epoch {epoch}")
        history.append(
            dict(
                epoch=epoch,
                updates=epoch * STEPS,
                loss=value,
                plan=hashlib.sha256(plans[epoch - 1].tobytes()).hexdigest(),
            )
        )
        write_csv(work / "epochs.csv", history)
        print(history[-1], flush=True)
    save_new(
        dict(stage="full", seed=seed, steps=EPOCHS * STEPS, ema=ema.state_dict()), output / f"RLoc_{seed}.pth"
    )
