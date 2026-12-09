#!/usr/bin/env python3
"""Scratch RGB restoration with frozen prototypes and trained optional text input."""

import argparse
from contextlib import nullcontext
import csv
import json
import math
import os
from pathlib import Path
import random
import time

from utils.rsh_data import (CLASSES, PairedImages, collect_pairs, counts, manifest,
                            evaluation_indices, reject_overlap, require_validation_counts,
                            validate_pairs)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data-root", default="/dataset/yk/semiwir_rsh")
    result.add_argument("--output", default="runs/rsh_joint")
    result.add_argument("--prototype-checkpoint", default=(
        "logs/embedder_resnet18_bs64_optadamw_lr1.00e-05_cw1.0_conw0.1_temp0.07_20260101-190539.pt"))
    result.add_argument("--check-data-only", action="store_true")
    result.add_argument("--check-overlap-hashes", action="store_true",
                        help="Reject identical decoded GT pixels across train/val (reads all GTs)")
    result.add_argument("--warmup-epochs", type=int, default=2)
    length = result.add_mutually_exclusive_group()
    length.add_argument("--max-epochs", type=int,
                        help="Total epoch budget INCLUDING preparation (default: 100)")
    length.add_argument("--joint-epochs", type=int,
                        help="Legacy alternative: joint epochs, excluding preparation")
    result.add_argument("--val-interval", type=int, default=5,
                        help="Validate both modes every N total epochs after preparation; always at the end")
    result.add_argument("--batch-size", type=int, default=4, help="Per GPU")
    result.add_argument("--workers", type=int, default=4)
    result.add_argument("--crop-size", type=int, default=256)
    result.add_argument("--embedder-size", type=int, default=224)
    result.add_argument("--encoder-lr", type=float, default=1e-4)
    result.add_argument("--restorer-lr", type=float, default=2e-4)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--class-weight", type=float, default=0.1)
    result.add_argument("--alignment-weight", type=float, default=0.01)
    result.add_argument("--temperature", type=float, default=0.07)
    result.add_argument("--edge-weight", type=float, default=0.1)
    result.add_argument("--range-weight", type=float, default=0.01)
    result.add_argument("--grad-clip", type=float, default=5.0)
    result.add_argument("--shifted-windows", action="store_true",
                        help="Off by default to match the supplied old trainer's constructor")
    result.add_argument("--val-tile-size", type=int, default=512, help="0 uses full images")
    result.add_argument("--val-tile-overlap", type=int, default=32)
    result.add_argument("--amp", action="store_true")
    result.add_argument("--seed", type=int, default=100)
    result.add_argument("--resume", help="Resume one of this trainer's complete checkpoints")
    result.add_argument("--eval-only", action="store_true")
    result.add_argument("--checkpoint", help="Required with --eval-only")
    result.add_argument("--conditioning", choices=("dual", "rgb_only"), default="dual",
                        help="Train both RGB-only and RGB+text paths, or the RGB-only ablation")
    result.add_argument("--eval-modes", choices=("both", "rgb_only", "rgb_text"), default="both",
                        help="Modes reported during --eval-only; both requires dual training")
    result.add_argument("--expected-val-per-weather", type=int, default=1250,
                        help="Require all 1250 pairs/weather; 0 disables only the count assertion")
    result.add_argument("--prediction-dir", help="Save validation RGB outputs during --eval-only")
    return result


def resolve_epoch_schedule(args):
    if args.max_epochs is None:
        args.max_epochs = (args.warmup_epochs + args.joint_epochs
                           if args.joint_epochs is not None else 100)
    if args.warmup_epochs < 0 or args.max_epochs <= args.warmup_epochs:
        raise ValueError("max-epochs must exceed warmup-epochs, with warmup-epochs>=0")
    if args.val_interval < 1:
        raise ValueError("val-interval must be >=1")
    args.joint_epochs = args.max_epochs - args.warmup_epochs
    return args


def should_validate(epoch, args):
    """Epoch is one-based; preparation never reports an untrained restorer."""
    return epoch > args.warmup_epochs and (epoch % args.val_interval == 0 or epoch == args.max_epochs)


def seed_worker(_):
    import numpy as np
    import torch
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def context(args, device):
    import torch
    if not args.amp or device.type != "cuda":
        return nullcontext()
    autocast = getattr(torch, "autocast", None)
    if autocast is not None:
        return autocast("cuda", dtype=torch.float16)
    return torch.cuda.amp.autocast(dtype=torch.float16)


def make_grad_scaler(enabled):
    """Use the current AMP API when available, otherwise the legacy CUDA API."""
    import torch
    factory = getattr(getattr(torch, "amp", None), "GradScaler", None)
    if factory is not None:
        return factory("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def restore_tiled(model, image, embedding, tile, overlap):
    import torch
    height, width = image.shape[-2:]
    if tile == 0 or (height <= tile and width <= tile):
        return model.restore(image, embedding).clamp(0, 1)

    def positions(length):
        if length <= tile:
            return [0]
        values = list(range(0, length - tile + 1, tile - overlap))
        if values[-1] != length - tile:
            values.append(length - tile)
        return values

    output = torch.zeros_like(image, dtype=torch.float32)
    weights = torch.zeros_like(image[:, :1], dtype=torch.float32)
    for top in positions(height):
        for left in positions(width):
            patch = image[..., top:top + tile, left:left + tile]
            prediction = model.restore(patch, embedding).clamp(0, 1).float()
            h, w = patch.shape[-2:]
            output[..., top:top + h, left:left + w] += prediction
            weights[..., top:top + h, left:left + w] += 1
    return output / weights.clamp_min(1)


def validation_modes(args, has_text_fusion, warmup=False):
    if warmup:
        return ["rgb_only"]
    if not args.eval_only:
        return ["rgb_only", "rgb_text"] if has_text_fusion else ["rgb_only"]
    modes = ["rgb_only", "rgb_text"] if args.eval_modes == "both" else [args.eval_modes]
    if "rgb_text" in modes and not has_text_fusion:
        raise ValueError("RGB+text requires a dual-trained checkpoint. For a legacy RGB-only "
                         "checkpoint use --eval-modes rgb_only, or train with --conditioning dual.")
    return modes


def report_delta(reports):
    if "rgb_only" not in reports or "rgb_text" not in reports:
        return None
    return {name: {metric: reports["rgb_text"][name][metric] - reports["rgb_only"][name][metric]
                   for metric in ("psnr", "ssim")}
            for name in (*CLASSES, "macro", "micro")}


def validate(model, loader, args, device, warmup, rank, world, expected_counts):
    import numpy as np
    import torch
    import torch.distributed as dist
    from skimage.metrics import structural_similarity

    model.eval()
    # Keep all ranks on the same BN state; val shards can have different lengths.
    if world > 1:
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
    modes = validation_modes(args, model.text_fusion is not None, warmup)
    totals = torch.zeros((len(modes), len(CLASSES), 4), dtype=torch.float64, device=device)
    per_image = []
    with torch.inference_mode():
        for batch in loader:
            image = batch["input"].to(device)
            target = batch["target"].to(device)
            condition = batch["condition"].to(device)
            label = int(batch["label"].item())
            with context(args, device):
                embedding = model.encode(condition)
            logits = embedding.float() @ model.prototypes.float().T
            correct = int(logits.argmax(1).item() == label)
            for mode_index, mode in enumerate(modes):
                totals[mode_index, label, 2] += correct
                totals[mode_index, label, 3] += 1
                if warmup:
                    continue
                with context(args, device):
                    # Only the oracle-text path gets the known weather label.
                    if mode == "rgb_only":
                        restore_condition = (model.condition_without_text(embedding)
                                             if hasattr(model, "condition_without_text") else embedding)
                    else:
                        restore_condition = model.condition_with_text(embedding, batch["label"].to(device))
                    prediction = restore_tiled(model, image, restore_condition,
                                               args.val_tile_size, args.val_tile_overlap)
                mse = float((prediction.float() - target.float()).square().mean().item())
                psnr = -10 * math.log10(max(mse, 1e-12))
                pred_np = prediction[0].float().cpu().permute(1, 2, 0).numpy()
                gt_np = target[0].float().cpu().permute(1, 2, 0).numpy()
                minimum = min(gt_np.shape[:2])
                window = min(7, minimum if minimum % 2 else minimum - 1)
                if window < 3:
                    raise ValueError(f"Validation image too small for SSIM: {batch['name'][0]}")
                ssim = float(structural_similarity(
                    gt_np, pred_np, data_range=1.0, channel_axis=-1, win_size=window))
                totals[mode_index, label, 0] += psnr
                totals[mode_index, label, 1] += ssim
                if args.eval_only:
                    per_image.append({"mode": mode, "weather": CLASSES[label],
                                      "name": batch["name"][0], "psnr": psnr, "ssim": ssim})
                if args.prediction_dir:
                    from PIL import Image
                    path = (Path(args.prediction_dir) / mode / CLASSES[label]
                            / Path(batch["name"][0]).with_suffix(".png"))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(np.rint(pred_np * 255).clip(0, 255).astype(np.uint8)).save(path)
    if world > 1:
        dist.all_reduce(totals)
    reports = {}
    for mode, mode_totals in zip(modes, totals.cpu().tolist()):
        rows = {}
        for weather, values in zip(CLASSES, mode_totals):
            psnr, ssim, correct, count = values
            if count != expected_counts[weather] or count == 0:
                raise ValueError(f"{mode}/{weather}: evaluated {int(count)}, expected {expected_counts[weather]}")
            rows[weather] = {"n": int(count), "accuracy": correct / count}
            if not warmup:
                rows[weather].update(psnr=psnr / count, ssim=ssim / count)
        keys = ("accuracy",) if warmup else ("accuracy", "psnr", "ssim")
        rows["macro"] = {key: sum(rows[name][key] for name in CLASSES) / len(CLASSES) for key in keys}
        rows["micro"] = {key: sum(rows[name][key] * rows[name]["n"] for name in CLASSES)
                          / sum(rows[name]["n"] for name in CLASSES) for key in keys}
        rows["macro"]["n"] = rows["micro"]["n"] = sum(rows[name]["n"] for name in CLASSES)
        reports[mode] = rows
    if args.eval_only:
        if world > 1:
            parts = [None] * world if rank == 0 else None
            dist.gather_object(per_image, parts, dst=0)
            per_image = [row for part in parts for row in part] if rank == 0 else []
        if rank == 0:
            with (Path(args.output) / "validation_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("mode", "weather", "name", "psnr", "ssim"))
                writer.writeheader()
                writer.writerows(sorted(per_image, key=lambda row: (row["mode"], row["weather"], row["name"])))
    if rank == 0:
        print(json.dumps({"validation": reports}, indent=2), flush=True)
    return reports


def losses(prediction, embedding, labels, prototypes, target, args, warmup):
    import torch
    from torch.nn import functional as F
    embedding = F.normalize(embedding.float(), dim=-1)
    logits = embedding @ prototypes.float().T / args.temperature
    classification = F.cross_entropy(logits, labels)
    alignment = (1 - (embedding * prototypes[labels]).sum(-1)).mean()
    auxiliary = args.class_weight * classification + args.alignment_weight * alignment
    if warmup:
        return auxiliary
    predictions = prediction if isinstance(prediction, tuple) else (prediction,)
    restoration = embedding.new_zeros(())
    target = target.float()
    for output in predictions:
        output = output.float()
        pixel = ((output - target).square() + 1e-6).sqrt().mean()
        edge = (F.l1_loss(output[..., 1:, :] - output[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
                + F.l1_loss(output[..., :, 1:] - output[..., :, :-1], target[..., :, 1:] - target[..., :, :-1]))
        range_loss = F.relu(-output).mean() + F.relu(output - 1).mean()
        restoration = restoration + pixel + args.edge_weight * edge + args.range_weight * range_loss
    # Both conditions are trained on the same pairs with the same shared RGB model.
    return restoration / len(predictions) + auxiliary


def run(args, train_pairs, val_pairs):
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler, Subset
    from model.rsh_joint import JointRestorer, load_prototypes

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + rank)
        saved = None
        saved_path = args.checkpoint if args.eval_only else args.resume
        if saved_path:
            saved = torch.load(saved_path, map_location="cpu", weights_only=True)
            if saved.get("format") not in ("rsh_joint_rgb_v1", "rsh_joint_v2") or saved.get("class_names") != list(CLASSES):
                raise ValueError("Expected a complete RSH joint checkpoint (v1 or v2)")
            saved_conditioning = saved["args"].get("conditioning", "rgb_only")
            if args.eval_only:
                args.embedder_size = saved["args"]["embedder_size"]
                args.shifted_windows = saved["args"]["shifted_windows"]
                args.conditioning = saved_conditioning
            else:
                fixed = ("warmup_epochs", "joint_epochs", "crop_size", "embedder_size",
                         "shifted_windows", "encoder_lr", "restorer_lr", "weight_decay",
                         "class_weight", "alignment_weight", "temperature", "edge_weight", "range_weight")
                for key in fixed:
                    if saved["args"][key] != getattr(args, key):
                        raise ValueError(f"Resume option {key} differs from checkpoint: {saved['args'][key]}")
                if args.conditioning != saved_conditioning:
                    raise ValueError(f"Resume conditioning must match the checkpoint: {saved_conditioning}")
            prototypes = saved["model"]["prototypes"]
        else:
            prototypes = load_prototypes(args.prototype_checkpoint)
        model = JointRestorer(prototypes, args.shifted_windows,
                              text_fusion=args.conditioning == "dual").to(device)
        if saved:
            model.load_state_dict(saved["model"], strict=True)
        if model.prototypes.requires_grad or "prototypes" in dict(model.named_parameters()):
            raise RuntimeError("Prototypes must remain a frozen buffer")
        output = Path(args.output)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
            if not args.eval_only:
                (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
                (output / "train_pairs.json").write_text(json.dumps(manifest(train_pairs), indent=2), encoding="utf-8")
                (output / "val_pairs.json").write_text(json.dumps(manifest(val_pairs), indent=2), encoding="utf-8")
            print(f"device={device}, world_size={world}, train={counts(train_pairs)}, val={counts(val_pairs)}", flush=True)
            print("Prototype cosine similarity:\n", (model.prototypes @ model.prototypes.T).cpu(), flush=True)
        val_data = PairedImages(val_pairs, False, args.crop_size, args.embedder_size)
        # No repeated padding samples and no per-forward DDP collectives in validation.
        val_subset = Subset(val_data, evaluation_indices(len(val_data), rank, world))
        val_loader = DataLoader(val_subset, batch_size=1, num_workers=args.workers,
                                pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
        if args.eval_only:
            report = validate(model, val_loader, args, device, False, rank, world, counts(val_pairs))
            if rank == 0:
                (output / "validation_report.json").write_text(json.dumps({
                    "checkpoint": str(Path(args.checkpoint).resolve()), "validation": report,
                    "text_condition": "ground-truth weather label -> frozen prototype",
                    "delta_text_minus_rgb": report_delta(report),
                    "psnr": "RGB [0,1], per-image mean, 120dB ceiling",
                    "val_tile_size": args.val_tile_size, "val_tile_overlap": args.val_tile_overlap,
                }, indent=2), encoding="utf-8")
                for mode, rows in report.items():
                    (output / f"validation_{mode}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            return
        train_data = PairedImages(train_pairs, True, args.crop_size, args.embedder_size)
        sampler = DistributedSampler(train_data, num_replicas=world, rank=rank, shuffle=True,
                                     seed=args.seed, drop_last=True) if world > 1 else None
        loader = DataLoader(train_data, batch_size=args.batch_size, sampler=sampler,
                            shuffle=sampler is None, num_workers=args.workers, drop_last=True,
                            pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
        if len(loader) == 0:
            raise ValueError("Not enough training images for the batch size / GPU count")
        parameter_groups = [
            {"params": model.encoder.parameters(), "lr": args.encoder_lr},
            {"params": model.restorer.parameters(), "lr": args.restorer_lr},
        ]
        if model.text_fusion is not None:
            parameter_groups.append({"params": model.text_fusion.parameters(), "lr": args.restorer_lr})
        optimizer = torch.optim.AdamW(parameter_groups, weight_decay=args.weight_decay)
        epochs = args.max_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = make_grad_scaler(enabled=args.amp and device.type == "cuda")
        start, best_psnr = 0, -float("inf")
        if saved:
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            start, best_psnr = saved["epoch"] + 1, saved["best_psnr"]
        wrapped = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None,
                                          broadcast_buffers=False, find_unused_parameters=True) if world > 1 else model
        frozen_reference = model.prototypes.detach().clone()
        if rank == 0:
            print(f"schedule: max_epochs={epochs} (preparation={args.warmup_epochs}, "
                  f"joint={args.joint_epochs}), validation_interval={args.val_interval}, "
                  f"global_batch_size={args.batch_size * world}, steps_per_epoch={len(loader)}", flush=True)
        for epoch in range(start, epochs):
            warmup = epoch < args.warmup_epochs
            if sampler is not None:
                sampler.set_epoch(epoch)
            wrapped.train()
            total = torch.zeros(2, device=device, dtype=torch.float64)
            started = time.time()
            for step, batch in enumerate(loader):
                image, target = batch["input"].to(device), batch["target"].to(device)
                condition, labels = batch["condition"].to(device), batch["label"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with context(args, device):
                    prediction, embedding = wrapped(image, condition, warmup, labels)
                loss = losses(prediction, embedding, labels, model.prototypes, target, args, warmup)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, step {step + 1}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                total[0] += loss.detach().double() * labels.numel()
                total[1] += labels.numel()
                if rank == 0 and (step == 0 or (step + 1) % 50 == 0):
                    print(f"epoch={epoch + 1}/{epochs} stage={'warmup' if warmup else 'joint'} "
                          f"batch={step + 1}/{len(loader)} loss={loss.item():.5f}", flush=True)
            if world > 1:
                dist.all_reduce(total)
            scheduler.step()
            if not torch.equal(model.prototypes, frozen_reference):
                raise RuntimeError("Frozen prototypes changed during training")
            report = (validate(model, val_loader, args, device, False, rank, world, counts(val_pairs))
                      if should_validate(epoch + 1, args) else None)
            rgb_macro = report["rgb_only"]["macro"] if report else {}
            improved = report is not None and rgb_macro["psnr"] > best_psnr
            if improved:
                best_psnr = rgb_macro["psnr"]
            if rank == 0:
                if report is None:
                    print(f"epoch={epoch + 1}: validation skipped (interval={args.val_interval})", flush=True)
                else:
                    history_dir = output / "validation"
                    history_dir.mkdir(parents=True, exist_ok=True)
                    (history_dir / f"epoch_{epoch + 1:04d}.json").write_text(json.dumps({
                        "epoch": epoch + 1, "validation": report,
                        "delta_text_minus_rgb": report_delta(report),
                    }, indent=2), encoding="utf-8")
                payload = {"format": "rsh_joint_v2", "epoch": epoch, "stage": "warmup" if warmup else "joint",
                           "class_names": list(CLASSES), "model": model.state_dict(),
                           "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                           "scaler": scaler.state_dict(), "best_psnr": best_psnr,
                           "validation": report, "validation_epoch": epoch + 1 if report else None,
                           "args": vars(args)}
                torch.save(payload, output / "last.pt")
                if improved:
                    torch.save(payload, output / "best.pt")
                    (output / "best_validation.json").write_text(json.dumps({
                        "validation": report, "delta_text_minus_rgb": report_delta(report),
                        "selection_criterion": "rgb_only_macro_psnr",
                    }, indent=2), encoding="utf-8")
                with (output / "metrics_v2.csv").open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    if handle.tell() == 0:
                        writer.writerow(["epoch", "stage", "train_loss", "seconds", "val_accuracy",
                                         "rgb_only_psnr", "rgb_only_ssim", "rgb_text_psnr", "rgb_text_ssim"])
                    writer.writerow([epoch + 1, payload["stage"], (total[0] / total[1]).item(),
                                     time.time() - started, rgb_macro.get("accuracy", ""),
                                     rgb_macro.get("psnr", ""), rgb_macro.get("ssim", ""),
                                     (report or {}).get("rgb_text", {}).get("macro", {}).get("psnr", ""),
                                     (report or {}).get("rgb_text", {}).get("macro", {}).get("ssim", "")])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        resolve_epoch_schedule(args)
    except ValueError as error:
        cli.error(str(error))
    if args.warmup_epochs < 0 or args.joint_epochs < 1 or args.batch_size < 1 or args.workers < 0:
        cli.error("Need warmup>=0, joint epochs>=1, batch size>=1, workers>=0")
    if args.crop_size < 8 or args.crop_size % 8 or args.embedder_size < 32:
        cli.error("crop-size must be a multiple of 8, embedder-size must be >=32")
    if args.temperature <= 0 or min(args.encoder_lr, args.restorer_lr) <= 0:
        cli.error("Temperature and learning rates must be positive")
    if min(args.class_weight, args.alignment_weight, args.edge_weight, args.range_weight,
           args.weight_decay) < 0 or args.grad_clip <= 0:
        cli.error("Loss weights/weight decay must be nonnegative; gradient clip must be positive")
    if args.val_tile_size < 0 or args.val_tile_overlap < 0 or (
            args.val_tile_size and args.val_tile_size <= args.val_tile_overlap):
        cli.error("Need tile-size=0 or tile-size>tile-overlap>=0")
    if args.eval_only and not args.checkpoint:
        cli.error("--eval-only requires --checkpoint")
    if args.expected_val_per_weather < 0:
        cli.error("--expected-val-per-weather must be nonnegative")
    if args.prediction_dir and not args.eval_only:
        cli.error("--prediction-dir is only supported during --eval-only")
    if args.checkpoint and not args.eval_only:
        cli.error("Use --resume to resume training; --checkpoint is for --eval-only")
    train = [] if args.eval_only else collect_pairs(args.data_root, "train")
    val = collect_pairs(args.data_root, "val")
    require_validation_counts(val, args.expected_val_per_weather)
    validate_pairs(train + val)
    reject_overlap(train, val, args.check_overlap_hashes)
    if args.check_data_only:
        print(json.dumps({"train": counts(train), "val": counts(val)}, indent=2))
        return
    if not args.eval_only and not args.resume and (Path(args.output) / "last.pt").exists():
        cli.error("Output already has last.pt; use --resume or a new --output directory")
    run(args, train, val)


if __name__ == "__main__":
    main()
