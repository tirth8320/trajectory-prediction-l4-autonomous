"""
evaluate_winning.py — Evaluation script for WinningModel checkpoint
Usage:
    py evaluate_winning.py --checkpoint checkpoints/best_winning.pt --dataroot "D:\PDEU\hekathon\database" --version v1.0-mini
    py evaluate_winning.py --checkpoint checkpoints/best_winning.pt --synthetic
"""
import argparse
from pathlib import Path
import torch
import sys
sys.path.append(str(Path(__file__).parent))

from config import EVAL_CFG, RESULTS_DIR
from data.enhanced_dataset import build_enhanced_dataloaders
from models.winning_model import build_winning_model
from utils.gmm_loss import GMMNLLLoss
from utils.metrics import compute_all_metrics, MetricTracker

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device, miss_threshold=2.0):
    model.eval()
    tracker   = MetricTracker()
    all_trajs = []
    all_gt    = []
    all_obs   = []

    for batch in tqdm(loader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}
        gt    = batch["pred"]
        means, logstds, mode_probs = model(batch)
        metrics = compute_all_metrics(means, gt, miss_threshold)
        tracker.update(metrics, n=gt.shape[0])
        all_trajs.append(means.cpu())
        all_gt.append(gt.cpu())
        all_obs.append(batch["obs"].cpu())

    all_trajs = torch.cat(all_trajs, dim=0)
    all_gt    = torch.cat(all_gt,    dim=0)
    all_obs   = torch.cat(all_obs,   dim=0)
    return tracker.averages(), all_trajs, all_gt, all_obs


def plot_predictions(obs_batch, trajs_batch, gt_batch, title, save_path, n=16):
    """Plot grid of trajectory predictions."""
    MODE_COLORS = ["#EF4444", "#3B82F6", "#22C55E"]
    n = min(n, len(obs_batch))
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.5, rows*3.5), facecolor="#0F172A")
    axes = axes.flatten() if n > 1 else [axes]

    for i in range(len(axes)):
        ax = axes[i]
        ax.set_facecolor("#1E293B")
        ax.grid(True, alpha=0.1, color="white")
        for sp in ax.spines.values(): sp.set_edgecolor("#334155")
        ax.tick_params(colors="#64748B")

        if i >= n:
            ax.set_visible(False)
            continue

        obs   = obs_batch[i, :, :2].numpy()   # only x,y from 6D
        trajs = trajs_batch[i].numpy()         # (K, T, 2)
        gt    = gt_batch[i].numpy()            # (T, 2)
        K     = trajs.shape[0]

        # Observation
        ax.plot(obs[:, 0], obs[:, 1], "o-", color="#94A3B8", lw=1.5, ms=3)
        ax.plot(obs[-1, 0], obs[-1, 1], "o", color="#F8FAFC", ms=6, zorder=5)

        # Ground truth
        gt_pts = np.vstack([obs[-1:], gt])
        ax.plot(gt_pts[:, 0], gt_pts[:, 1], "--", color="#22C55E", lw=2, label="GT")
        ax.plot(gt[-1, 0], gt[-1, 1], "*", color="#22C55E", ms=10, zorder=6)

        # Predicted modes
        ade_k = np.linalg.norm(trajs - gt[None], axis=-1).mean(-1)
        best  = ade_k.argmin()
        for k in range(K):
            pts = np.vstack([obs[-1:], trajs[k]])
            lw  = 3.0 if k == best else 1.5
            ax.plot(pts[:, 0], pts[:, 1], "-",
                    color=MODE_COLORS[k % len(MODE_COLORS)], lw=lw, alpha=0.9)
            ax.plot(trajs[k, -1, 0], trajs[k, -1, 1], "^",
                    color=MODE_COLORS[k % len(MODE_COLORS)], ms=7, zorder=6)

        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(title, color="white", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0F172A")
    plt.close()
    print(f"  Saved: {save_path}")


def main(args):
    device = get_device()
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    print(f"\nLoading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Build WinningModel and load weights
    model = build_winning_model().to(device)
    # Try model weights first, then ema_shadow
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        print("Loaded raw model weights")
    elif "ema_shadow" in ckpt:
        model.load_state_dict(ckpt["ema_shadow"])
        print("Loaded EMA weights")

    print(f"Checkpoint was saved at epoch {ckpt.get('epoch', '?') + 1}")
    print(f"Best val minFDE during training: {ckpt.get('best_minFDE', '?'):.4f}")

    # Data
    print("\nLoading data...")
    _, val_dl, test_dl = build_enhanced_dataloaders(
        dataroot=args.dataroot,
        version=args.version,
        batch_size=32,
        num_workers=0,
        use_synthetic=args.synthetic,
    )
    loader = val_dl if args.val else test_dl
    if len(loader.dataset) == 0:
        print("Test split empty — using val split")
        loader = val_dl

    print(f"Evaluating on {len(loader.dataset)} samples...")

    # Evaluate
    metrics, all_trajs, all_gt, all_obs = evaluate(
        model, loader, device, EVAL_CFG.miss_threshold
    )

    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS — WinningModel")
    print("="*50)
    for k, v in metrics.items():
        print(f"  {k:>12s}: {v:.4f}")
    print("="*50)

    # Save results to file
    results_txt = f"{RESULTS_DIR}/winning_results.txt"
    with open(results_txt, "w") as f:
        f.write("WinningModel Evaluation Results\n")
        f.write("="*40 + "\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Best val minFDE: {ckpt.get('best_minFDE', '?'):.4f}\n\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")
    print(f"\nResults saved to {results_txt}")

    # Visualisations
    if args.visualise:
        print("\nGenerating visualisations...")
        n_plot = min(16, len(all_obs))

        # Sample predictions grid
        plot_predictions(
            all_obs[:n_plot], all_trajs[:n_plot], all_gt[:n_plot],
            title="WinningModel — Sample Predictions",
            save_path=f"{RESULTS_DIR}/winning_predictions.png",
        )

        # Worst cases (highest minFDE)
        from utils.metrics import min_fde
        m_fde, _ = min_fde(all_trajs[:200], all_gt[:200])
        worst_idx = m_fde.topk(min(16, len(m_fde))).indices
        plot_predictions(
            all_obs[worst_idx], all_trajs[worst_idx], all_gt[worst_idx],
            title="WinningModel — Hardest Cases",
            save_path=f"{RESULTS_DIR}/winning_worst.png",
        )

        # Mode diversity scatter
        fig, ax = plt.subplots(figsize=(7, 7), facecolor="#0F172A")
        ax.set_facecolor("#1E293B")
        ax.grid(True, alpha=0.1, color="white")
        for sp in ax.spines.values(): sp.set_edgecolor("#334155")
        ax.tick_params(colors="#94A3B8")
        MODE_COLORS = ["#EF4444", "#3B82F6", "#22C55E"]
        n_scatter = min(200, len(all_trajs))
        K = all_trajs.shape[1]
        for k in range(K):
            finals = all_trajs[:n_scatter, k, -1].numpy()
            ax.scatter(finals[:, 0], finals[:, 1],
                       color=MODE_COLORS[k % len(MODE_COLORS)],
                       alpha=0.3, s=15, label=f"Mode {k+1}")
        ax.scatter([0], [0], color="white", s=150, marker="*", zorder=10, label="Origin")
        ax.legend(facecolor="#0F172A", labelcolor="white", framealpha=0.8)
        ax.set_title("Mode Final-Position Diversity", color="white", fontweight="bold")
        ax.set_xlabel("x (m)", color="#94A3B8")
        ax.set_ylabel("y (m)", color="#94A3B8")
        ax.set_aspect("equal")
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/winning_diversity.png", dpi=150,
                    bbox_inches="tight", facecolor="#0F172A")
        plt.close()
        print(f"  Saved: {RESULTS_DIR}/winning_diversity.png")

        print(f"\nAll plots saved to ./{RESULTS_DIR}/")
        print("Open these files for your presentation!")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best_winning.pt")
    p.add_argument("--dataroot",   default="./data/nuscenes")
    p.add_argument("--version",    default="v1.0-mini")
    p.add_argument("--synthetic",  action="store_true")
    p.add_argument("--visualise",  action="store_true")
    p.add_argument("--val",        action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())