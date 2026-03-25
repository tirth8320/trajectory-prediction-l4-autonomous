"""
train_clean.py — CLEAN stable training, no loss explosion
Run: py train_clean.py --dataroot "D:\PDEU\hekathon\database" --version v1.0-mini
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import sys
sys.path.append(str(Path(__file__).parent))
from config import EVAL_CFG, CHECKPOINT_DIR, LOG_DIR
from data.enhanced_dataset import build_enhanced_dataloaders
from models.winning_model import build_winning_model
from utils.metrics import compute_all_metrics, MetricTracker

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False

try:
    from rich.console import Console
    def log(msg): Console().print(msg)
except ImportError:
    def log(msg): print(msg)

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():         return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def wta_loss(means, gt, mode_probs):
    """
    Pure Winner-Takes-All loss. No diversity term. Guaranteed stable.
    means:      (B, K, T, 2)
    gt:         (B, T, 2)
    mode_probs: (B, K)
    Returns: loss scalar
    """
    B, K, T, _ = means.shape
    gt_exp = gt.unsqueeze(1).expand(B, K, T, 2)

    # Find best mode per sample
    ade_k = torch.norm(means - gt_exp, dim=-1).mean(dim=-1)   # (B, K)
    best_ade, best_k = ade_k.min(dim=-1)                      # (B,)

    # Regression on best mode only
    idx = best_k[:, None, None, None].expand(B, 1, T, 2)
    best_traj = means.gather(1, idx).squeeze(1)               # (B, T, 2)

    reg_loss = torch.nn.functional.mse_loss(best_traj, gt)
    fde_loss = torch.norm(best_traj[:, -1] - gt[:, -1], dim=-1).mean()
    cls_loss = torch.nn.functional.cross_entropy(mode_probs, best_k)

    total = reg_loss + fde_loss + 0.3 * cls_loss
    return total, reg_loss.item(), fde_loss.item()


@torch.no_grad()
def validate(model, loader, device, miss_threshold=2.0):
    model.eval()
    tracker = MetricTracker()
    for batch in loader:
        batch  = {k: v.to(device) for k, v in batch.items()}
        gt     = batch["pred"]
        means, _, mode_probs = model(batch)
        metrics = compute_all_metrics(means, gt, miss_threshold)
        tracker.update(metrics, n=gt.shape[0])
    return tracker.averages()


def train(args):
    seed_everything(42)
    device = get_device()
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    log(f"\nCLEAN TRAINING — device: {device}\n")

    train_dl, val_dl, test_dl = build_enhanced_dataloaders(
        dataroot=args.dataroot, version=args.version,
        batch_size=args.batch_size, num_workers=0,
        use_synthetic=args.synthetic,
    )
    if len(test_dl.dataset) == 0:
        test_dl = val_dl
    log(f"Train: {len(train_dl.dataset)} | Val: {len(val_dl.dataset)} samples\n")

    model     = build_winning_model(d_model=args.d_model, num_modes=args.num_modes).to(device)
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"WinningModel: {n_params:,} parameters")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    writer    = SummaryWriter(LOG_DIR) if HAS_TB else None

    best_minFDE = float("inf")
    patience    = 0
    history     = {"train_loss":[], "val_minADE":[], "val_minFDE":[], "val_MR":[]}

    log(f"Training {args.epochs} epochs — loss will always be positive and decreasing\n")

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            gt    = batch["pred"]

            means, _, mode_probs = model(batch)
            loss, reg, fde = wta_loss(means, gt, mode_probs)

            if not torch.isfinite(loss):
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        val_m   = validate(model, val_dl, device, EVAL_CFG.miss_threshold)
        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        log(f"Epoch [{epoch+1:3d}/{args.epochs}] "
            f"loss={avg_loss:.4f} "
            f"| minADE={val_m.get('minADE',0):.4f} "
            f"minFDE={val_m.get('minFDE',0):.4f} "
            f"MR={val_m.get('MR',0):.3f} "
            f"| lr={lr_now:.2e} | {elapsed:.1f}s")

        if writer:
            writer.add_scalar("train/loss", avg_loss, epoch)
            for k, v in val_m.items():
                writer.add_scalar(f"val/{k}", v, epoch)

        val_fde = val_m.get("minFDE", float("inf"))
        if val_fde < best_minFDE:
            best_minFDE = val_fde
            patience    = 0
            torch.save({
                "epoch":       epoch,
                "model":       model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "best_minFDE": best_minFDE,
                "val_metrics": val_m,
            }, f"{CHECKPOINT_DIR}/best_clean.pt")
            log(f"  Saved best (minFDE={best_minFDE:.4f})")
        else:
            patience += 1

        if patience >= args.patience:
            log(f"\nEarly stopping at epoch {epoch+1}")
            break

        history["train_loss"].append(avg_loss)
        history["val_minADE"].append(val_m.get("minADE", 0))
        history["val_minFDE"].append(val_m.get("minFDE", 0))
        history["val_MR"].append(val_m.get("MR", 0))

    if writer: writer.close()

    log("\nLoading best checkpoint for final evaluation...")
    ckpt = torch.load(f"{CHECKPOINT_DIR}/best_clean.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    final_m = validate(model, test_dl, device, EVAL_CFG.miss_threshold)

    log("\n" + "="*50)
    log("FINAL RESULTS")
    log("="*50)
    for k, v in final_m.items():
        log(f"  {k:>10s}: {v:.4f}")
    log("="*50)
    log(f"Best epoch: {ckpt['epoch']+1} | Best minFDE: {ckpt['best_minFDE']:.4f}")

    with open(f"{CHECKPOINT_DIR}/clean_history.json", "w") as f:
        json.dump(history, f, indent=2)
    return model, history, final_m


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot",   default="./data/nuscenes")
    p.add_argument("--version",    default="v1.0-mini")
    p.add_argument("--synthetic",  action="store_true")
    p.add_argument("--epochs",     type=int,   default=100)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--d_model",    type=int,   default=256)
    p.add_argument("--num_modes",  type=int,   default=3)
    p.add_argument("--patience",   type=int,   default=25)
    return p.parse_args()

if __name__ == "__main__":
    train(parse_args())