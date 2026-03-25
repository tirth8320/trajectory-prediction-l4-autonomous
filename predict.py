"""
predict.py
─────────────────────────────────────────────────────────────────────────────
Inference helper — given a 2-second observation sequence, predict the
next 3 seconds and visualise the multi-modal output.

Usage:
    # Run on synthetic demo sequence
    python predict.py --demo

    # Run on a custom CSV file (x,y per row, 4 rows for 2s @ 2Hz)
    python predict.py --input my_trajectory.csv --checkpoint checkpoints/best.pt
"""

import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import sys
sys.path.append(str(Path(__file__).parent))

from config import MODEL_CFG, TRAIN_CFG, OBS_LEN, PRED_LEN, MAX_AGENTS
from models.social_transformer import SocialTransformer
from models.social_lstm import SocialLSTM
from train import get_device, build_model


MODE_COLORS = ["#EF4444", "#3B82F6", "#22C55E", "#F59E0B", "#A855F7"]


def load_model(checkpoint: str, model_type: str = "social_transformer", device=None):
    if device is None:
        device = get_device()
    ckpt  = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg   = ckpt.get("config", MODEL_CFG)
    mtype = getattr(cfg, "model_type", model_type)
    model = build_model(mtype).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, device


def predict(model, obs_xy: np.ndarray, device,
            n_neighbours: int = 0) -> tuple:
    """
    obs_xy: (obs_len, 2) numpy array in world coordinates.
    Returns:
        trajs      (K, pred_len, 2) — predicted future coordinates
        mode_probs (K,)
    """
    obs = torch.from_numpy(obs_xy.astype(np.float32)).unsqueeze(0).to(device)
    social_obs  = torch.zeros(1, OBS_LEN, MAX_AGENTS, 2, device=device)
    social_mask = torch.zeros(1, OBS_LEN, MAX_AGENTS, dtype=torch.bool, device=device)

    batch = {"obs": obs, "social_obs": social_obs, "social_mask": social_mask}
    with torch.no_grad():
        trajs, probs = model(batch)

    return trajs[0].cpu().numpy(), probs[0].cpu().numpy()


def make_demo_obs(seed: int = 0) -> np.ndarray:
    """Generate a plausible 2-second pedestrian observation."""
    rng = np.random.default_rng(seed)
    speed = rng.uniform(0.8, 2.0)
    angle = rng.uniform(0, 2 * np.pi)
    obs   = np.zeros((OBS_LEN, 2), dtype=np.float32)
    for t in range(1, OBS_LEN):
        dx = speed * np.cos(angle) + rng.normal(0, 0.05)
        dy = speed * np.sin(angle) + rng.normal(0, 0.05)
        obs[t] = obs[t - 1] + [dx, dy]
    return obs


def visualise_prediction(obs: np.ndarray, trajs: np.ndarray, probs: np.ndarray,
                         gt: np.ndarray = None, save_path: str = "prediction.png"):
    """
    Single-sample visualisation with probability-sized markers.
    obs:   (obs_len, 2)
    trajs: (K, pred_len, 2)
    probs: (K,)
    gt:    (pred_len, 2) optional
    """
    fig, ax = plt.subplots(figsize=(8, 7), facecolor="#0F172A")
    ax.set_facecolor("#1E293B")
    ax.grid(True, alpha=0.12, color="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#334155")
    ax.tick_params(colors="#94A3B8")

    K = trajs.shape[0]

    # ── Observation ────────────────────────────────────────────────────────
    ax.plot(obs[:, 0], obs[:, 1], "o-",
            color="#94A3B8", lw=2, ms=5, label="Observation (2 s)")
    ax.plot(obs[-1, 0], obs[-1, 1], "o",
            color="white", ms=10, zorder=8, label="Now")

    # ── Predicted modes ────────────────────────────────────────────────────
    for k in range(K):
        c = MODE_COLORS[k % len(MODE_COLORS)]
        pts = np.concatenate([obs[-1:], trajs[k]], axis=0)
        lw  = 1.5 + probs[k] * 3          # thicker = more probable
        ax.plot(pts[:, 0], pts[:, 1], "-", color=c, lw=lw, alpha=0.9)
        ax.plot(trajs[k, -1, 0], trajs[k, -1, 1], "^",
                color=c, ms=10 + probs[k] * 12, zorder=7,
                label=f"Mode {k+1}  ({probs[k]*100:.1f}%)")

    # ── Ground truth ───────────────────────────────────────────────────────
    if gt is not None:
        pts_gt = np.concatenate([obs[-1:], gt], axis=0)
        ax.plot(pts_gt[:, 0], pts_gt[:, 1], "--",
                color="#22C55E", lw=2.5, label="Ground truth")
        ax.plot(gt[-1, 0], gt[-1, 1], "*",
                color="#22C55E", ms=16, zorder=9)

    ax.set_aspect("equal")
    ax.legend(facecolor="#0F172A", labelcolor="white", framealpha=0.9,
              fontsize=9, loc="best")
    ax.set_title("Multi-Modal Trajectory Prediction (3 s horizon)",
                 color="white", fontsize=13, fontweight="bold")
    ax.set_xlabel("x (m)", color="#94A3B8")
    ax.set_ylabel("y (m)", color="#94A3B8")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0F172A")
    print(f"✅ Saved to {save_path}")
    plt.close()


def main(args):
    # ── Demo mode (no checkpoint needed) ──────────────────────────────────
    if args.demo:
        print("🎬 Running demo with random model weights …")
        device = get_device()
        model  = build_model("social_transformer").to(device)
        model.eval()
    else:
        model, device = load_model(args.checkpoint, device=None)

    # ── Load observation ───────────────────────────────────────────────────
    if args.input:
        obs = np.loadtxt(args.input, delimiter=",")[:OBS_LEN]
    else:
        obs = make_demo_obs(seed=args.seed)
        print(f"📍 Demo observation ({OBS_LEN} frames = {OBS_LEN/2:.0f} s):")
        for t, (x, y) in enumerate(obs):
            print(f"   t={t}: x={x:6.3f}  y={y:6.3f}")

    trajs, probs = predict(model, obs, device)

    print(f"\n🔮 Predictions ({trajs.shape[0]} modes × {trajs.shape[1]} steps = {trajs.shape[1]/2:.0f} s):")
    for k, (traj, p) in enumerate(zip(trajs, probs)):
        print(f"   Mode {k+1} (p={p:.3f}): final=({traj[-1,0]:.2f}, {traj[-1,1]:.2f}) m")

    visualise_prediction(obs, trajs, probs, save_path=args.output)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--demo",       action="store_true")
    p.add_argument("--input",      default=None)
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--output",     default="results/prediction.png")
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.demo and not args.input:
        args.demo = True
    main(args)
