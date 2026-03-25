"""
train.py
─────────────────────────────────────────────────────────────────────────────
End-to-end training script for the trajectory prediction models.

Usage:
    # Train Social Transformer (default, recommended)
    python train.py

    # Train Social LSTM baseline
    python train.py --model social_lstm

    # Use real nuScenes data
    python train.py --dataroot /path/to/nuscenes --version v1.0-trainval

    # Resume from checkpoint
    python train.py --resume checkpoints/best.pt
"""

import argparse
import os
import random
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.tensorboard import SummaryWriter

# ── Project imports ──────────────────────────────────────────────────────────
import sys
sys.path.append(str(Path(__file__).parent))

from config import MODEL_CFG, TRAIN_CFG, EVAL_CFG, CHECKPOINT_DIR, LOG_DIR
from data.nuscenes_dataset import build_dataloaders
from models.social_lstm import SocialLSTM
from models.social_transformer import SocialTransformer
from utils.metrics import WinnerTakesAllLoss, MetricTracker, compute_all_metrics

try:
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    from rich.table import Table
    RICH = True
    console = Console()
except ImportError:
    RICH = False


# ─── Helpers ─────────────────────────────────────────────────────────────────

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(setting: str = "auto") -> torch.device:
    if setting == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(setting)


def build_model(model_type: str = MODEL_CFG.model_type) -> torch.nn.Module:
    if model_type == "social_transformer":
        return SocialTransformer(MODEL_CFG)
    elif model_type == "social_lstm":
        return SocialLSTM(MODEL_CFG)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def build_scheduler(optimizer, cfg=TRAIN_CFG):
    if cfg.lr_scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=1e-6)
    elif cfg.lr_scheduler == "step":
        return StepLR(optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma)
    elif cfg.lr_scheduler == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    else:
        raise ValueError(f"Unknown scheduler: {cfg.lr_scheduler}")


def log_print(msg: str):
    if RICH:
        console.print(msg)
    else:
        print(msg)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─── Training step ─────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device, grad_clip=1.0,
                epoch=0, writer=None) -> Dict[str, float]:
    model.train()
    tracker = MetricTracker()
    total_steps = len(loader)

    for step, batch in enumerate(loader):
        # Move to device
        batch = {k: v.to(device) for k, v in batch.items()}
        gt = batch["pred"]   # (B, pred_len, 2)

        # Forward
        trajs, mode_probs = model(batch)             # (B, K, pred_len, 2), (B, K)

        # Loss
        loss, breakdown = criterion(trajs, gt, mode_probs)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # Track
        metrics = {k: v.item() for k, v in breakdown.items()}
        tracker.update(metrics, n=gt.shape[0])

        # TensorBoard
        if writer and step % 50 == 0:
            global_step = epoch * total_steps + step
            writer.add_scalar("train/loss", loss.item(), global_step)
            for k, v in breakdown.items():
                writer.add_scalar(f"train/{k}", v.item(), global_step)

    return tracker.averages()


# ─── Validation step ──────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device,
             miss_threshold: float = 2.0) -> Dict[str, float]:
    model.eval()
    loss_tracker = MetricTracker()
    metric_tracker = MetricTracker()

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        gt    = batch["pred"]

        trajs, mode_probs = model(batch)
        _, breakdown = criterion(trajs, gt, mode_probs)

        loss_metrics = {k: v.item() for k, v in breakdown.items()}
        eval_metrics = compute_all_metrics(trajs, gt, miss_threshold)

        B = gt.shape[0]
        loss_tracker.update(loss_metrics, n=B)
        metric_tracker.update(eval_metrics, n=B)

    return {**loss_tracker.averages(), **metric_tracker.averages()}


# ─── Main training loop ────────────────────────────────────────────────────────
def train(args):
    seed_everything(TRAIN_CFG.seed)
    device = get_device(TRAIN_CFG.device)
    log_print(f"\n[bold cyan]🚀 Starting training on {device}[/bold cyan]" if RICH
              else f"\n🚀 Starting training on {device}")

    # Dirs
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    # Data
    log_print("📦 Loading data …")
    train_dl, val_dl, test_dl = build_dataloaders(
        dataroot=args.dataroot,
        version=args.version,
        batch_size=TRAIN_CFG.batch_size,
        num_workers=TRAIN_CFG.num_workers,
        use_synthetic=args.synthetic,
    )
    log_print(f"   Train batches: {len(train_dl)} | Val: {len(val_dl)} | Test: {len(test_dl)}")

    # Model
    MODEL_CFG.model_type = args.model
    model = build_model(args.model).to(device)
    n_params = count_parameters(model)
    log_print(f"🧠 Model: [bold]{args.model}[/bold] | Parameters: {n_params:,}" if RICH
              else f"🧠 Model: {args.model} | Parameters: {n_params:,}")

    # Optimizer & scheduler
    optimizer = optim.AdamW(model.parameters(),
                            lr=TRAIN_CFG.learning_rate,
                            weight_decay=TRAIN_CFG.weight_decay)
    scheduler = build_scheduler(optimizer)
    criterion = WinnerTakesAllLoss(
        ade_weight=TRAIN_CFG.ade_weight,
        fde_weight=TRAIN_CFG.fde_weight,
        nll_weight=TRAIN_CFG.nll_weight,
        diversity_weight=TRAIN_CFG.diversity_weight,
    )

    # TensorBoard
    writer = SummaryWriter(log_dir=LOG_DIR)

    # Resume
    start_epoch = 0
    best_minFDE = float("inf")
    patience_counter = 0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_minFDE = ckpt.get("best_minFDE", float("inf"))
        log_print(f"✅ Resumed from epoch {start_epoch}")

    # ── Epoch loop ────────────────────────────────────────────────────────────
    history = {"train_loss": [], "val_minADE": [], "val_minFDE": [], "val_MR": []}

    for epoch in range(start_epoch, TRAIN_CFG.num_epochs):
        t0 = time.time()

        # Train
        train_metrics = train_epoch(
            model, train_dl, optimizer, criterion, device,
            grad_clip=TRAIN_CFG.gradient_clip, epoch=epoch, writer=writer,
        )

        # Validate
        if (epoch + 1) % TRAIN_CFG.val_freq == 0:
            val_metrics = validate(model, val_dl, criterion, device,
                                   EVAL_CFG.miss_threshold)
        else:
            val_metrics = {}

        # LR scheduling
        if TRAIN_CFG.lr_scheduler == "plateau" and val_metrics:
            scheduler.step(val_metrics.get("total", 0))
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        # ── Print epoch summary ────────────────────────────────────────────
        _print_epoch(epoch, TRAIN_CFG.num_epochs, train_metrics, val_metrics,
                     current_lr, elapsed)

        # ── TensorBoard ────────────────────────────────────────────────────
        if val_metrics:
            for k, v in val_metrics.items():
                writer.add_scalar(f"val/{k}", v, epoch)
        writer.add_scalar("lr", current_lr, epoch)

        # ── Checkpointing ──────────────────────────────────────────────────
        val_fde = val_metrics.get("minFDE", float("inf"))
        if val_fde < best_minFDE and TRAIN_CFG.save_best:
            best_minFDE = val_fde
            patience_counter = 0
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_minFDE": best_minFDE,
                "config": MODEL_CFG,
            }
            torch.save(ckpt, f"{CHECKPOINT_DIR}/best.pt")
            log_print(f"  💾 Saved best model (minFDE={best_minFDE:.4f})" if not RICH
                      else f"  [green]💾 Saved best model (minFDE={best_minFDE:.4f})[/green]")
        else:
            patience_counter += 1

        # Always save latest
        latest_ckpt = {"epoch": epoch, "model": model.state_dict()}
        torch.save(latest_ckpt, f"{CHECKPOINT_DIR}/latest.pt")

        # ── Early stopping ─────────────────────────────────────────────────
        if patience_counter >= TRAIN_CFG.early_stopping_patience:
            log_print(f"⏹  Early stopping at epoch {epoch}.")
            break

        # History
        history["train_loss"].append(train_metrics.get("total", 0))
        if val_metrics:
            history["val_minADE"].append(val_metrics.get("minADE", 0))
            history["val_minFDE"].append(val_metrics.get("minFDE", 0))
            history["val_MR"].append(val_metrics.get("MR", 0))

    writer.close()

    # ── Final test evaluation ─────────────────────────────────────────────────
    log_print("\n🧪 Running final test evaluation …")
    best_ckpt = torch.load(f"{CHECKPOINT_DIR}/best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    test_metrics = validate(model, test_dl, criterion, device, EVAL_CFG.miss_threshold)

    log_print("\n" + "═" * 55)
    log_print("FINAL TEST RESULTS")
    log_print("═" * 55)
    for k, v in test_metrics.items():
        log_print(f"  {k:>12s}: {v:.4f}")
    log_print("═" * 55)

    # Save history
    import json
    Path(CHECKPOINT_DIR).mkdir(exist_ok=True)
    with open(f"{CHECKPOINT_DIR}/history.json", "w") as f:
        json.dump(history, f, indent=2)

    return model, history, test_metrics


def _print_epoch(epoch, total, train, val, lr, elapsed):
    train_loss = train.get("total", 0)
    val_ade    = val.get("minADE", 0)
    val_fde    = val.get("minFDE", 0)
    val_mr     = val.get("MR", 0)
    msg = (f"Epoch [{epoch+1:3d}/{total}] "
           f"| loss={train_loss:.4f} "
           f"| minADE={val_ade:.4f} minFDE={val_fde:.4f} MR={val_mr:.3f} "
           f"| lr={lr:.2e} | {elapsed:.1f}s")
    log_print(msg)


# ─── CLI ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Train trajectory prediction model")
    p.add_argument("--model",    default="social_transformer",
                   choices=["social_transformer", "social_lstm"])
    p.add_argument("--dataroot", default="./data/nuscenes")
    p.add_argument("--version",  default="v1.0-mini")
    p.add_argument("--resume",   default=None, help="Path to checkpoint to resume from")
    p.add_argument("--synthetic", action="store_true",
                   help="Use synthetic data (no nuScenes required)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
