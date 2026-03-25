"""
utils/metrics.py
─────────────────────────────────────────────────────────────────────────────
Evaluation metrics and loss functions for trajectory prediction.

Metrics:
  minADE  — min Average Displacement Error across K modes
  minFDE  — min Final Displacement Error across K modes
  MR      — Miss Rate (FDE > threshold for all K modes)

Loss:
  WTA loss (Winner-Takes-All) — only backprop through the best mode
  + NLL over mode probabilities
  + Diversity regularization (encourage spread between modes)
"""

from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Displacement metrics ─────────────────────────────────────────────────────

def ade(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    Average Displacement Error.
    pred: (B, pred_len, 2)
    gt:   (B, pred_len, 2)
    → (B,)
    """
    return torch.norm(pred - gt, dim=-1).mean(dim=-1)


def fde(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    Final Displacement Error.
    pred: (B, pred_len, 2)
    gt:   (B, pred_len, 2)
    → (B,)
    """
    return torch.norm(pred[:, -1] - gt[:, -1], dim=-1)


def min_ade(trajs: torch.Tensor, gt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    minADE over K modes.
    trajs: (B, K, pred_len, 2)
    gt:    (B, pred_len, 2)
    → (B,), best_k (B,)
    """
    B, K, T, _ = trajs.shape
    gt_exp = gt.unsqueeze(1).expand_as(trajs)             # (B, K, T, 2)
    ade_k  = torch.norm(trajs - gt_exp, dim=-1).mean(-1)  # (B, K)
    best_ade, best_k = ade_k.min(dim=1)
    return best_ade, best_k


def min_fde(trajs: torch.Tensor, gt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    minFDE over K modes.
    trajs: (B, K, pred_len, 2)
    gt:    (B, pred_len, 2)
    → (B,), best_k (B,)
    """
    gt_final = gt[:, -1].unsqueeze(1).expand(trajs.shape[0], trajs.shape[1], 2)
    fde_k  = torch.norm(trajs[:, :, -1] - gt_final, dim=-1)  # (B, K)
    best_fde, best_k = fde_k.min(dim=1)
    return best_fde, best_k


def miss_rate(trajs: torch.Tensor, gt: torch.Tensor,
              threshold: float = 2.0) -> torch.Tensor:
    """
    Miss Rate: fraction of samples where ALL K modes have FDE > threshold.
    trajs: (B, K, pred_len, 2)
    gt:    (B, pred_len, 2)
    → scalar
    """
    best_fde, _ = min_fde(trajs, gt)
    return (best_fde > threshold).float().mean()


def compute_all_metrics(trajs: torch.Tensor, gt: torch.Tensor,
                        miss_threshold: float = 2.0) -> Dict[str, float]:
    """Convenience: compute all metrics in one call."""
    m_ade, _ = min_ade(trajs, gt)
    m_fde, _ = min_fde(trajs, gt)
    mr       = miss_rate(trajs, gt, miss_threshold)
    return {
        "minADE": m_ade.mean().item(),
        "minFDE": m_fde.mean().item(),
        "MR":     mr.item(),
    }


# ─── Loss functions ───────────────────────────────────────────────────────────

class WinnerTakesAllLoss(nn.Module):
    """
    WTA regression loss:
      1. Identify the mode (k*) with lowest ADE to ground-truth.
      2. Compute L2 regression loss only for k*.
      3. Supervise mode probability toward k* using cross-entropy.
      4. Add diversity regulariser to push modes apart.

    Args:
        ade_weight:       weight of regression loss
        fde_weight:       extra weight on the final-step error
        nll_weight:       weight of mode classification loss
        diversity_weight: weight of diversity regulariser
    """
    def __init__(self,
                 ade_weight:       float = 1.0,
                 fde_weight:       float = 1.0,
                 nll_weight:       float = 0.5,
                 diversity_weight: float = 0.1):
        super().__init__()
        self.ade_w = ade_weight
        self.fde_w = fde_weight
        self.nll_w = nll_weight
        self.div_w = diversity_weight

    def forward(self,
                trajs:      torch.Tensor,   # (B, K, pred_len, 2)
                gt:         torch.Tensor,   # (B, pred_len, 2)
                mode_probs: torch.Tensor,   # (B, K)
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, K, T, _ = trajs.shape
        gt_exp = gt.unsqueeze(1).expand_as(trajs)       # (B, K, T, 2)

        # ── Find best mode per sample ──────────────────────────────────────
        ade_k  = torch.norm(trajs - gt_exp, dim=-1).mean(-1)   # (B, K)
        _, best_k = ade_k.min(dim=1)                            # (B,)

        # ── Regression loss (WTA) ──────────────────────────────────────────
        # Gather best mode predictions
        idx = best_k[:, None, None, None].expand(B, 1, T, 2)
        best_traj = trajs.gather(1, idx).squeeze(1)    # (B, T, 2)

        # Per-step L2
        step_loss = torch.norm(best_traj - gt, dim=-1)   # (B, T)
        reg_loss = step_loss.mean()

        # Extra weight on last step (FDE)
        fde_loss = torch.norm(best_traj[:, -1] - gt[:, -1], dim=-1).mean()

        # ── NLL over mode probabilities ────────────────────────────────────
        nll_loss = F.cross_entropy(mode_probs, best_k)

        # ── Diversity regulariser ──────────────────────────────────────────
        # Encourage spread: penalise L2 between different modes' final points
        finals = trajs[:, :, -1, :]                             # (B, K, 2)
        div_loss = torch.tensor(0.0, device=trajs.device)
        if K > 1:
            pairwise = 0.0
            count = 0
            for i in range(K):
                for j in range(i + 1, K):
                    d = torch.norm(finals[:, i] - finals[:, j], dim=-1).mean()
                    pairwise += d
                    count += 1
            # We want diversity → penalise SMALL distance (negate)
            div_loss = -pairwise / max(count, 1)

        # ── Total ──────────────────────────────────────────────────────────
        total = (self.ade_w * reg_loss
                 + self.fde_w * fde_loss
                 + self.nll_w * nll_loss
                 + self.div_w * div_loss)

        breakdown = {
            "reg":   reg_loss.detach(),
            "fde":   fde_loss.detach(),
            "nll":   nll_loss.detach(),
            "div":   div_loss.detach(),
            "total": total.detach(),
        }
        return total, breakdown


class BestOfNLoss(nn.Module):
    """
    Simpler variant: always supervise the best mode with MSE.
    Faster convergence than WTA; slightly lower diversity.
    """
    def forward(self,
                trajs:      torch.Tensor,
                gt:         torch.Tensor,
                mode_probs: torch.Tensor,
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, K, T, _ = trajs.shape
        gt_exp = gt.unsqueeze(1).expand_as(trajs)
        mse_k  = F.mse_loss(trajs, gt_exp, reduction="none").mean(dim=[-2, -1])  # (B, K)
        best_mse, best_k = mse_k.min(dim=1)
        nll = F.cross_entropy(mode_probs, best_k)
        total = best_mse.mean() + 0.5 * nll
        return total, {"reg": best_mse.mean().detach(),
                       "nll": nll.detach(), "total": total.detach()}


# ─── Metric tracker ───────────────────────────────────────────────────────────
class MetricTracker:
    """Running average of metrics across an epoch."""
    def __init__(self):
        self._sums:  Dict[str, float] = {}
        self._counts: Dict[str, int]  = {}

    def update(self, metrics: Dict[str, float], n: int = 1):
        for k, v in metrics.items():
            self._sums[k]   = self._sums.get(k, 0.0) + v * n
            self._counts[k] = self._counts.get(k, 0)  + n

    def averages(self) -> Dict[str, float]:
        return {k: self._sums[k] / max(self._counts[k], 1)
                for k in self._sums}

    def reset(self):
        self._sums.clear()
        self._counts.clear()
