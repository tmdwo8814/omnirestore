#!/usr/bin/env python3
"""RSH v3: ImageNet encoder adaptation, then frozen-encoder dual restoration."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import time

from train_rsh_joint import context, make_grad_scaler, report_delta, seed_worker, validate
from utils.rsh_data import (CLASSES, PairedImages, collect_pairs, counts, evaluation_indices,
                            manifest, reject_overlap, require_validation_counts, validate_pairs)
from utils.rsh_staged_data import EncoderImages, PROMPTS


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("prepare", "stage1", "stage2", "eval"), required=True)
    cli.add_argument("--data-root", default="/dataset/yk/semiwir_rsh")
    cli.add_argument("--output", default="runs/rsh_staged_v3")
    cli.add_argument("--text-cache", default="runs/rsh_staged_v3/clip_text_features.pt")
    cli.add_argument("--clip-arch", default="ViT-B-32")
    cli.add_argument("--clip-pretrained", default="openai")
    cli.add_argument("--stage1-checkpoint")
    cli.add_argument("--checkpoint", help="Complete stage-2 checkpoint for evaluation")
    cli.add_argument("--resume", help="Resume this stage's own last.pt")
    cli.add_argument("--max-epochs", type=int, default=200, help="Maximum epochs for THIS stage")
    cli.add_argument("--val-interval", type=int, default=20)
    cli.add_argument("--batch-size", type=int, default=8, help="Per GPU (3 GPUs -> global batch 24)")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--crop-size", type=int, default=256)
    cli.add_argument("--embedder-size", type=int, default=224)
    cli.add_argument("--encoder-lr", type=float, default=1e-5)
    cli.add_argument("--head-lr", type=float, default=1e-4)
    cli.add_argument("--restorer-lr", type=float, default=2e-4)
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--temperature", type=float, default=0.07)
    cli.add_argument("--alignment-weight", type=float, default=0.1)
    cli.add_argument("--anchor-weight", type=float, default=0.01)
    cli.add_argument("--perturb-noise-std", type=float, default=0.01)
    cli.add_argument("--perturb-brightness", type=float, default=0.03)
    cli.add_argument("--perturb-contrast", type=float, default=0.05)
    cli.add_argument("--edge-weight", type=float, default=0.1)
    cli.add_argument("--range-weight", type=float, default=0.01)
    cli.add_argument("--grad-clip", type=float, default=5.0)
    cli.add_argument("--rgb-only-condition", choices=("zero", "predicted"), default="zero")
    cli.add_argument("--shifted-windows", action="store_true")
    cli.add_argument("--val-tile-size", type=int, default=512)
    cli.add_argument("--val-tile-overlap", type=int, default=32)
    cli.add_argument("--eval-modes", choices=("both", "rgb_only", "rgb_text"), default="both")
    cli.add_argument("--expected-val-per-weather", type=int, default=1250)
    cli.add_argument("--check-data-only", action="store_true")
    cli.add_argument("--check-overlap-hashes", action="store_true")
    cli.add_argument("--prediction-dir")
    cli.add_argument("--amp", action="store_true")
    cli.add_argument("--seed", type=int, default=100)
    return cli


def evaluation_epoch(epoch, maximum, interval):
    return epoch % interval == 0 or epoch == maximum


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def save(path, payload):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def text_features(payload):
    import torch
    features = payload.get("features")
    if (payload.get("format") != "rsh_clip_features_v3" or payload.get("class_names") != list(CLASSES)
            or not isinstance(features, torch.Tensor) or features.shape != (3, 512)
            or not torch.isfinite(features).all() or (features.norm(dim=-1) < 1e-8).any()):
        raise ValueError("Invalid CLIP text feature cache or class order")
    return features.float()


def prepare(args):
    """One frozen CLIP text encoding, independent of dataset access."""
    import torch
    from torch.nn import functional as F
    path = Path(args.text_cache)
    if path.exists():
        cached = load(path)
        text_features(cached)
        if cached.get("clip_arch") != args.clip_arch or cached.get("clip_pretrained") != args.clip_pretrained:
            raise ValueError("Existing cache uses a different CLIP model; select a new --text-cache")
        if cached.get("prompts") != PROMPTS:
            raise ValueError("Existing cache uses a different prompt bank; select a new --text-cache")
        print(f"Using existing frozen CLIP text feature cache: {path}", flush=True)
        return
    try:
        import open_clip
    except ImportError as error:
        raise ImportError("Install prepare-stage dependencies: python -m pip install -r requirements-rsh-staged.txt") from error
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, _, _ = open_clip.create_model_and_transforms(args.clip_arch, pretrained=args.clip_pretrained)
    model = model.to(device).eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(args.clip_arch)
    features = []
    with torch.no_grad():
        for weather in CLASSES:
            encoded = model.encode_text(tokenizer(list(PROMPTS[weather])).to(device)).float()
            features.append(F.normalize(F.normalize(encoded, dim=-1).mean(0), dim=-1))
    payload = {"format": "rsh_clip_features_v3", "class_names": list(CLASSES),
               "features": torch.stack(features).cpu(), "prompts": PROMPTS,
               "clip_arch": args.clip_arch, "clip_pretrained": args.clip_pretrained}
    text_features(payload)
    save(path, payload)
    print(f"Saved frozen CLIP text features: {path}", flush=True)


def classification_objective(embedding, prototypes, base, labels, args):
    from torch.nn import functional as F
    logits = embedding.float() @ prototypes.float().T / args.temperature
    ce = F.cross_entropy(logits, labels)
    alignment = (1 - (embedding.float() * prototypes[labels]).sum(-1)).mean()
    anchor = (1 - (prototypes * base).sum(-1)).mean()
    return ce + args.alignment_weight * alignment + args.anchor_weight * anchor


def restoration_objective(predictions, target, args):
    from torch.nn import functional as F
    losses = []
    for prediction in predictions:
        prediction, gt = prediction.float(), target.float()
        pixel = ((prediction - gt).square() + 1e-6).sqrt().mean()
        edge = (F.l1_loss(prediction[..., 1:, :] - prediction[..., :-1, :], gt[..., 1:, :] - gt[..., :-1, :])
                + F.l1_loss(prediction[..., :, 1:] - prediction[..., :, :-1], gt[..., :, 1:] - gt[..., :, :-1]))
        range_loss = F.relu(-prediction).mean() + F.relu(prediction - 1).mean()
        losses.append(pixel + args.edge_weight * edge + args.range_weight * range_loss)
    if len(losses) != 2:
        raise ValueError("Stage 2 must optimize both RGB-only and RGB+text reconstructions")
    return (losses[0] + losses[1]) / 2


def validate_classifier(model, loader, args, device, rank, world, expected):
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    model.eval()
    if world > 1:
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
    totals = torch.zeros((3, 3), device=device, dtype=torch.float64)
    with torch.inference_mode():
        for batch in loader:
            rgb, labels = batch["condition"].to(device), batch["label"].to(device)
            with context(args, device):
                embedding, prototypes = model(rgb)
            logits = embedding.float() @ prototypes.float().T / args.temperature
            ce = F.cross_entropy(logits, labels, reduction="none")
            correct = logits.argmax(-1) == labels
            for index in range(3):
                mask = labels == index
                totals[index, 0] += ce[mask].double().sum()
                totals[index, 1] += correct[mask].double().sum()
                totals[index, 2] += mask.sum()
    if world > 1:
        dist.all_reduce(totals)
    rows = {}
    for weather, (ce, correct, n) in zip(CLASSES, totals.cpu().tolist()):
        if n != expected[weather] or n == 0:
            raise ValueError(f"Stage1 validation count mismatch: {weather}={n}, expected {expected[weather]}")
        rows[weather] = {"n": int(n), "accuracy": correct / n, "cross_entropy": ce / n}
    rows["macro"] = {key: sum(rows[name][key] for name in CLASSES) / 3
                     for key in ("accuracy", "cross_entropy")}
    rows["macro"]["n"] = sum(rows[name]["n"] for name in CLASSES)
    if rank == 0:
        print(json.dumps({"stage1_validation_clean_rgb": rows}, indent=2), flush=True)
    return rows


def check_checkpoint(payload, stage):
    expected = "rsh_stage1_v3" if stage == "stage1" else "rsh_stage2_v3"
    if payload.get("format") != expected or payload.get("class_names") != list(CLASSES):
        raise ValueError(f"Expected {expected} with class order {CLASSES}")


def run(args, train_pairs, val_pairs):
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler, Subset
    from model.rsh_staged import AdaptedEmbedder, StagedRestorer

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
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
        saved_path = args.checkpoint if args.eval_only else args.resume
        saved = load(saved_path) if saved_path else None
        if saved:
            check_checkpoint(saved, "stage2" if args.eval_only else args.stage)
            if args.eval_only:
                for key in ("embedder_size", "shifted_windows", "rgb_only_condition"):
                    setattr(args, key, saved["args"][key])
            else:
                fixed = ("stage", "max_epochs", "embedder_size", "crop_size", "rgb_only_condition",
                         "shifted_windows", "encoder_lr", "head_lr", "restorer_lr", "temperature",
                         "alignment_weight", "anchor_weight", "perturb_noise_std", "perturb_brightness",
                         "perturb_contrast", "edge_weight", "range_weight", "weight_decay")
                for key in fixed:
                    if saved["args"][key] != getattr(args, key):
                        raise ValueError(f"Resume option {key} must equal checkpoint value {saved['args'][key]}")
        stage1 = args.stage == "stage1"
        if stage1:
            features = saved["model"]["base_text_features"] if saved else text_features(load(args.text_cache))
            # Only rank 0 fetches ImageNet weights; DDP broadcasts initialization to all ranks.
            model = AdaptedEmbedder(features, pretrained=saved is None and rank == 0).to(device)
        else:
            source = saved if saved else load(args.stage1_checkpoint)
            if saved:
                features = source["model"]["embedder.base_text_features"]
            else:
                check_checkpoint(source, "stage1")
                if source["args"]["embedder_size"] != args.embedder_size:
                    raise ValueError("Stage 2 embedder-size must match the trained Stage 1 encoder")
                features = source["model"]["base_text_features"]
            embedder = AdaptedEmbedder(features, pretrained=False)
            if not saved:
                embedder.load_state_dict(source["model"], strict=True)
            model = StagedRestorer(embedder, args.shifted_windows, args.rgb_only_condition).to(device)
        if saved:
            model.load_state_dict(saved["model"], strict=True)
        output = Path(args.output)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
            (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
            (output / "val_pairs.json").write_text(json.dumps(manifest(val_pairs), indent=2), encoding="utf-8")
            if not args.eval_only:
                (output / "train_pairs.json").write_text(json.dumps(manifest(train_pairs), indent=2), encoding="utf-8")
            print(f"stage={args.stage} world_size={world} train={counts(train_pairs)} val={counts(val_pairs)}", flush=True)
            print(f"RGB-only policy: {args.rgb_only_condition}; per-GPU batch={args.batch_size}; "
                  f"global batch={args.batch_size * world}", flush=True)
            if stage1:
                print("ImageNet ResNet18 fine-tuning; fixed CLIP base + learnable text_delta. "
                      f"Training perturbation: noise={args.perturb_noise_std}, "
                      f"brightness={args.perturb_brightness}, contrast={args.perturb_contrast}", flush=True)
            else:
                print("Stage 1 encoder/prototypes/BN are frozen. No photometric RGB perturbation. "
                      "Training conditions use Linear([T,z]) and the mean of both reconstruction losses.", flush=True)
        if stage1:
            val_data = EncoderImages(val_pairs, False, args.embedder_size)
        else:
            val_data = PairedImages(val_pairs, False, args.crop_size, args.embedder_size)
        subset = Subset(val_data, evaluation_indices(len(val_data), rank, world))
        val_loader = DataLoader(subset, batch_size=args.batch_size if stage1 else 1,
                                num_workers=args.workers, worker_init_fn=seed_worker,
                                pin_memory=device.type == "cuda")
        if args.eval_only:
            report = validate(model, val_loader, args, device, False, rank, world, counts(val_pairs))
            if rank == 0:
                (output / "validation_report.json").write_text(json.dumps({
                    "checkpoint": str(Path(args.checkpoint).resolve()), "validation": report,
                    "rgb_only_condition": args.rgb_only_condition,
                    "text_condition": "known weather label -> adapted prototype",
                    "delta_text_minus_rgb": report_delta(report),
                }, indent=2), encoding="utf-8")
                for mode, rows in report.items():
                    (output / f"validation_{mode}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            return
        if stage1:
            train_data = EncoderImages(train_pairs, True, args.embedder_size, args.perturb_noise_std,
                                       args.perturb_brightness, args.perturb_contrast)
            groups = [{"params": model.rgb.backbone.parameters(), "lr": args.encoder_lr},
                      {"params": list(model.rgb.proj.parameters()) + list(model.rgb.final.parameters())
                                  + [model.text_delta], "lr": args.head_lr}]
        else:
            train_data = PairedImages(train_pairs, True, args.crop_size, args.embedder_size)
            groups = [{"params": list(model.restorer.parameters()) + list(model.text_fusion.parameters()),
                       "lr": args.restorer_lr}]
            if any(p.requires_grad for p in model.embedder.parameters()):
                raise RuntimeError("Stage 2 must freeze the entire Stage 1 embedder")
        sampler = DistributedSampler(train_data, num_replicas=world, rank=rank, shuffle=True,
                                     seed=args.seed, drop_last=True) if world > 1 else None
        loader = DataLoader(train_data, batch_size=args.batch_size, sampler=sampler,
                            shuffle=sampler is None, num_workers=args.workers, drop_last=True,
                            worker_init_fn=seed_worker, pin_memory=device.type == "cuda")
        if not len(loader):
            raise ValueError("Training dataset is smaller than the distributed batch")
        optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.max_epochs, eta_min=min(group["lr"] for group in groups) * 0.01)
        scaler = make_grad_scaler(enabled=args.amp and device.type == "cuda")
        start, best_primary, best_secondary = 0, -float("inf"), float("inf")
        if saved:
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            start = saved["epoch"] + 1
            best_primary = saved["best_primary"]
            best_secondary = saved.get("best_secondary", float("inf"))
        wrapped = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                      broadcast_buffers=False) if world > 1 else model
        if world > 1:
            # Rank 0 alone initialized ImageNet weights, including the pretrained BN buffers.
            for buffer in model.buffers():
                dist.broadcast(buffer, src=0)
        for epoch in range(start, args.max_epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            wrapped.train()
            totals = torch.zeros(2, device=device, dtype=torch.float64)
            started = time.time()
            for step, batch in enumerate(loader):
                optimizer.zero_grad(set_to_none=True)
                condition = batch["condition"].to(device)
                labels = batch["label"].to(device)
                with context(args, device):
                    if stage1:
                        embedding, prototypes = wrapped(condition)
                    else:
                        # No stage-1 noise/brightness/contrast perturbation is called here.
                        predictions = wrapped(batch["input"].to(device), condition, labels)
                if stage1:
                    loss = classification_objective(embedding, prototypes, model.base_text_features, labels, args)
                else:
                    loss = restoration_objective(predictions, batch["target"].to(device), args)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite {args.stage} loss at epoch {epoch + 1}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                totals[0] += loss.detach().double() * labels.numel()
                totals[1] += labels.numel()
                if rank == 0 and (step == 0 or (step + 1) % 50 == 0):
                    print(f"{args.stage} epoch={epoch + 1}/{args.max_epochs} "
                          f"batch={step + 1}/{len(loader)} loss={loss.item():.5f}", flush=True)
            if world > 1:
                dist.all_reduce(totals)
            scheduler.step()
            report, improved = None, False
            if evaluation_epoch(epoch + 1, args.max_epochs, args.val_interval):
                if stage1:
                    report = validate_classifier(model, val_loader, args, device, rank, world, counts(val_pairs))
                    primary, secondary = report["macro"]["accuracy"], report["macro"]["cross_entropy"]
                    improved = primary > best_primary or (primary == best_primary and secondary < best_secondary)
                else:
                    report = validate(model, val_loader, args, device, False, rank, world, counts(val_pairs))
                    primary, secondary = report["rgb_only"]["macro"]["psnr"], 0.0
                    improved = primary > best_primary
                if improved:
                    best_primary, best_secondary = primary, secondary
            if rank == 0:
                payload = {"format": "rsh_stage1_v3" if stage1 else "rsh_stage2_v3",
                           "class_names": list(CLASSES), "epoch": epoch, "model": model.state_dict(),
                           "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                           "scaler": scaler.state_dict(), "best_primary": best_primary,
                           "best_secondary": best_secondary, "validation": report,
                           "validation_epoch": epoch + 1 if report else None, "args": vars(args),
                           "resnet_initialization": "imagenet1k_v1", "clip_base_frozen": True,
                           "stage2_embedder_frozen": not stage1}
                save(output / "last.pt", payload)
                if improved:
                    save(output / "best.pt", payload)
                if report is not None:
                    history = output / "validation"
                    history.mkdir(parents=True, exist_ok=True)
                    (history / f"epoch_{epoch + 1:04d}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                with (output / "metrics.csv").open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    if handle.tell() == 0:
                        writer.writerow(["epoch", "train_loss", "seconds", "val_accuracy", "val_ce",
                                         "rgb_only_psnr", "rgb_only_ssim", "rgb_text_psnr", "rgb_text_ssim"])
                    rgb = report.get("rgb_only", {}).get("macro", {}) if report and not stage1 else {}
                    text = report.get("rgb_text", {}).get("macro", {}) if report and not stage1 else {}
                    cls = report.get("macro", {}) if report and stage1 else {}
                    writer.writerow([epoch + 1, (totals[0] / totals[1]).item(), time.time() - started,
                                     cls.get("accuracy", ""), cls.get("cross_entropy", ""), rgb.get("psnr", ""),
                                     rgb.get("ssim", ""), text.get("psnr", ""), text.get("ssim", "")])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    cli = parser()
    args = cli.parse_args()
    args.eval_only = args.stage == "eval"
    if args.max_epochs < 1 or args.val_interval < 1 or args.batch_size < 1 or args.workers < 0:
        cli.error("Epochs, validation interval and batch must be positive; workers must be nonnegative")
    if args.crop_size < 8 or args.crop_size % 8 or args.embedder_size < 32:
        cli.error("crop-size must be a multiple of 8; embedder-size must be >=32")
    if args.temperature <= 0 or min(args.encoder_lr, args.head_lr, args.restorer_lr, args.grad_clip) <= 0:
        cli.error("Temperature, learning rates and gradient clipping must be positive")
    if min(args.alignment_weight, args.anchor_weight, args.perturb_noise_std, args.perturb_brightness,
           args.perturb_contrast, args.edge_weight, args.range_weight, args.weight_decay) < 0:
        cli.error("Loss weights, perturbation magnitudes and weight decay must be nonnegative")
    if args.perturb_contrast > 1 or args.expected_val_per_weather < 0:
        cli.error("Contrast perturbation must be <=1; expected counts must be nonnegative")
    if args.val_tile_size < 0 or args.val_tile_overlap < 0 or (args.val_tile_size and args.val_tile_size <= args.val_tile_overlap):
        cli.error("Need tile-size=0 or tile-size>overlap>=0")
    if args.eval_only and (not args.checkpoint or args.resume):
        cli.error("Evaluation needs --checkpoint and does not accept --resume")
    if args.stage == "stage2" and not args.resume and not args.stage1_checkpoint:
        cli.error("Stage 2 needs --stage1-checkpoint (or --resume)")
    if args.stage == "prepare":
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            cli.error("Run prepare with python, not torchrun")
        prepare(args)
        return
    train = [] if args.eval_only else collect_pairs(args.data_root, "train")
    val = collect_pairs(args.data_root, "val")
    require_validation_counts(val, args.expected_val_per_weather)
    validate_pairs(train + val)
    reject_overlap(train, val, args.check_overlap_hashes)
    if args.check_data_only:
        print(json.dumps({"train": counts(train), "val": counts(val)}, indent=2))
        return
    if not args.eval_only and not args.resume and (Path(args.output) / "last.pt").exists():
        cli.error("Output contains last.pt; choose a new directory or explicitly --resume")
    run(args, train, val)


if __name__ == "__main__":
    main()
