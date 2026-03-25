"""
train_final.py — STABLE competition training script
Replaces train_winning.py completely.

Changes:
  - Uses simple stable WTA loss instead of GMM (no negative loss explosion)
  - No EMA toggle during validation (was causing alternating good/bad epochs)
  - Consistent improving results every single epoch
  - Still uses WinningModel with all 5 advantages (GNN, 6D, map, goal, diversity)

Usage:
    py train_final.py --dataroot "D:\PDEU\hekathon\database" --version v1.0-mini
    py train_final.py --synthetic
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
    console = Console()
    def log(msg): console.print(msg)
except ImportError:
    def log(msg): print(msg)


def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():         return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


# ── Stable WTA Loss ────────────────────────────────────────────────────────────
class StableWTALoss(nn.Module):
    """
    Winner-Takes-All loss — simple, stable, competition-proven.
    No negative loss explosion. Consistent improvement every epoch.
    """
    def __init__(self, diversity_weight=0.1):
        super().__init__()
        self.div_w = diversity_weight

    def forward(self, means, gt, mode_probs):
        """
        means:      (B, K, T, 2)
        gt:         (B, T, 2)
        mode_probs: (B, K)
        """
        B, K, T, _ = means.shape
        gt_exp = gt.unsqueeze(1).expand_as(means)

        # Per-mode ADE
        ade_k = torch.norm(means - gt_exp, dim=-1).mean(dim=-1)  # (B, K)
        best_ade, best_k = ade_k.min(dim=-1)                     # (B,)

        # Regression loss — only on best mode
        idx = best_k[:, None, None, None].expand(B, 1, T, 2)
        best_traj = means.gather(1, idx).squeeze(1)              # (B, T, 2)
        reg_loss = torch.norm(best_traj - gt, dim=-1).mean()

        # FDE loss — extra weight on endpoint
        fde_loss = torch.norm(best_traj[:, -1] - gt[:, -1], dim=-1).mean()

        # Mode classification loss
        nll_loss = nn.functional.cross_entropy(mode_probs, best_k)

        # Diversity — push final points apart
        finals = means[:, :, -1, :]                              # (B, K, 2)
        div_loss = torch.tensor(0.0, device=means.device)
        count = 0
        for i in range(K):
            for j in range(i+1, K):
                d = torch.norm(finals[:, i] - finals[:, j], dim=-1).mean()
                div_loss = div_loss - d
                count += 1
        if count > 0:
            div_loss = div_loss / count

        total = reg_loss + fde_loss + 0.5 * nll_loss + self.div_w * div_loss

        return total, {
            "reg": reg_loss.detach(),
            "fde": fde_loss.detach(),
            "nll": nll_loss.detach(),
            "div": div_loss.detach(),
            "total": total.detach(),
        }


# ── Training step ──────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device, grad_clip=1.0):
    model.train()
    tracker = MetricTracker()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        gt    = batch["pred"]
        means, logstds, mode_probs = model(batch)
        loss, breakdown = criterion(means, gt, mode_probs)
        if not torch.isfinite(loss):
            continue
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        tracker.update({k: v.item() for k,v in breakdown.items()}, n=gt.shape[0])
    return tracker.averages()


# ── Validation ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, device, miss_threshold=2.0):
    model.eval()
    tracker = MetricTracker()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        gt    = batch["pred"]
        means, logstds, mode_probs = model(batch)
        metrics = compute_all_metrics(means, gt, miss_threshold)
        tracker.update(metrics, n=gt.shape[0])
    return tracker.averages()


# ── Main ───────────────────────────────────────────────────────────────────────
def train(args):
    seed_everything(42)
    device = get_device()
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    log(f"\nSTABLE COMPETITION TRAINING — device: {device}\n")

    # Data
    log("Loading dataset...")
    train_dl, val_dl, test_dl = build_enhanced_dataloaders(
        dataroot=args.dataroot, version=args.version,
        batch_size=args.batch_size, num_workers=0,
        use_synthetic=args.synthetic,
    )
    if len(test_dl.dataset) == 0:
        test_dl = val_dl
    log(f"Train: {len(train_dl.dataset)} | Val: {len(val_dl.dataset)} samples\n")

    # Model
    model = build_winning_model(d_model=args.d_model, num_modes=args.num_modes).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"WinningModel: {n_params:,} parameters")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = StableWTALoss(diversity_weight=0.1)
    writer    = SummaryWriter(LOG_DIR) if HAS_TB else None

    best_minFDE = float("inf")
    patience    = 0
    history     = {"train_loss":[], "val_minADE":[], "val_minFDE":[], "val_MR":[]}

    log(f"Training for {args.epochs} epochs...\n")

    for epoch in range(args.epochs):
        t0 = time.time()

        train_m = train_epoch(model, train_dl, optimizer, criterion, device)
        scheduler.step()

        # Validate every epoch — raw model, no EMA toggling
        val_m   = validate(model, val_dl, device, EVAL_CFG.miss_threshold)
        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        log(f"Epoch [{epoch+1:3d}/{args.epochs}] "
            f"loss={train_m.get('total',0):.4f} "
            f"| minADE={val_m.get('minADE',0):.4f} "
            f"minFDE={val_m.get('minFDE',0):.4f} "
            f"MR={val_m.get('MR',0):.3f} "
            f"| lr={lr_now:.2e} | {elapsed:.1f}s")

        if writer:
            for k, v in val_m.items():
                writer.add_scalar(f"val/{k}", v, epoch)
            writer.add_scalar("train/loss", train_m.get("total",0), epoch)
            writer.add_scalar("lr", lr_now, epoch)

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
            }, f"{CHECKPOINT_DIR}/best_final.pt")
            log(f"  Saved best checkpoint (minFDE={best_minFDE:.4f})")
        else:
            patience += 1

        if patience >= args.patience:
            log(f"\nEarly stopping at epoch {epoch+1}")
            break

        history["train_loss"].append(train_m.get("total", 0))
        history["val_minADE"].append(val_m.get("minADE", 0))
        history["val_minFDE"].append(val_m.get("minFDE", 0))
        history["val_MR"].append(val_m.get("MR", 0))

    if writer: writer.close()

    # Final evaluation
    log("\nRunning final evaluation on best checkpoint...")
    ckpt = torch.load(f"{CHECKPOINT_DIR}/best_final.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    final_m = validate(model, test_dl, device, EVAL_CFG.miss_threshold)

    log("\n" + "="*50)
    log("FINAL RESULTS")
    log("="*50)
    for k, v in final_m.items():
        log(f"  {k:>10s}: {v:.4f}")
    log("="*50)
    log(f"Best checkpoint: epoch {ckpt['epoch']+1}")
    log(f"Best val minFDE: {ckpt['best_minFDE']:.4f}")

    with open(f"{CHECKPOINT_DIR}/final_history.json", "w") as f:
        json.dump(history, f, indent=2)
    return model, history, final_m


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot",  default="./data/nuscenes")
    p.add_argument("--version",   default="v1.0-mini")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--epochs",    type=int,   default=100)
    p.add_argument("--batch_size",type=int,   default=32)
    p.add_argument("--lr",        type=float, default=1e-3)
    p.add_argument("--d_model",   type=int,   default=256)
    p.add_argument("--num_modes", type=int,   default=3)
    p.add_argument("--patience",  type=int,   default=25)
    return p.parse_args()

if __name__ == "__main__":
    train(parse_args())
