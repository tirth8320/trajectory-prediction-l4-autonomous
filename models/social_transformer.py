"""
models/social_transformer.py
─────────────────────────────────────────────────────────────────────────────
Social Transformer for multi-modal pedestrian trajectory prediction.

Architecture (inspired by AgentFormer / Trajectron++):

  Past trajectory (obs_len, 2)
       │
       ▼
  Temporal Encoder  ─ Transformer with causal mask
       │  (obs_len, D)
       │◄── Social Cross-Attention ──── neighbour tokens (n_agents, D)
       │
  [CLS] token (scene context)
       │
       ▼
  Goal Module  →  K goal anchors (if goal_conditioned)
       │
       ▼
  K × Trajectory Decoders  ─ each decodes pred_len steps autoregressively
       │
  Mode probability branch
       │
  Output: (B, K, pred_len, 2) + (B, K)
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config import MODEL_CFG, OBS_LEN, PRED_LEN, MAX_AGENTS, NUM_MODES


# ─── Positional encoding ─────────────────────────────────────────────────────
class SinusoidalPE(nn.Module):
    """Standard sinusoidal positional encoding."""
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ─── Social Cross-Attention ───────────────────────────────────────────────────
class SocialCrossAttention(nn.Module):
    """
    Agents attend to each other's temporal features.
    Implements a simplified version of the 'Social Attention' mechanism.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.ff   = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self,
                query: torch.Tensor,         # (B, obs_len, D) — focal agent
                context: torch.Tensor,       # (B, max_agents * obs_len, D) — neighbours
                key_padding_mask: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
        # Cross-attention: focal agent queries neighbour context
        attn_out, _ = self.attn(query, context, context,
                                key_padding_mask=key_padding_mask)
        x = self.norm(query + attn_out)
        x = self.norm2(x + self.ff(x))
        return x


# ─── Temporal Self-Attention Encoder ─────────────────────────────────────────
class TemporalEncoder(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_layers: int,
                 dropout: float = 0.1):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,  # pre-LN
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)


# ─── Goal Module ─────────────────────────────────────────────────────────────
class GoalModule(nn.Module):
    """
    Generates K goal anchors from scene context.
    Each anchor biases one decoder toward a distinct future direction.
    """
    def __init__(self, d_model: int, num_modes: int):
        super().__init__()
        self.goal_queries = nn.Embedding(num_modes, d_model)  # learnable queries
        self.goal_decoder = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=8,
            dim_feedforward=d_model * 2, batch_first=True,
            norm_first=True, activation="gelu",
        )
        self.goal_proj = nn.Linear(d_model, 2)   # project to (dx, dy) goal offset

    def forward(self, scene_ctx: torch.Tensor,   # (B, T, D) — encoded obs
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = scene_ctx.shape[0]
        K = self.goal_queries.weight.shape[0]
        queries = self.goal_queries.weight.unsqueeze(0).expand(B, K, -1)  # (B, K, D)
        goal_feats = self.goal_decoder(queries, scene_ctx)                 # (B, K, D)
        goal_offsets = self.goal_proj(goal_feats)                          # (B, K, 2)
        return goal_feats, goal_offsets


# ─── Trajectory Decoder ───────────────────────────────────────────────────────
class TrajectoryDecoder(nn.Module):
    """
    Autoregressive Transformer decoder producing pred_len future steps.
    Conditioned on scene context + goal feature.
    """
    def __init__(self, d_model: int, num_heads: int, num_layers: int,
                 pred_len: int, dropout: float = 0.1):
        super().__init__()
        self.pred_len = pred_len
        self.step_embed = nn.Linear(2, d_model)
        self.pe = SinusoidalPE(d_model, max_len=pred_len + 1, dropout=dropout)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=num_heads,
            dim_feedforward=d_model * 4, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, 2)

    def forward(self,
                scene_ctx: torch.Tensor,     # (B, obs_len, D)
                goal_feat: torch.Tensor,     # (B, D)
                last_obs:  torch.Tensor,     # (B, 2)
                ) -> torch.Tensor:           # (B, pred_len, 2)
        B = scene_ctx.shape[0]
        # Build causal mask for autoregressive decoding
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            self.pred_len, device=scene_ctx.device
        )

        # Seed token = goal_feat projected to coord space (conceptual start)
        # Initialize decoder input as repeated last_obs
        inp_seq = self.step_embed(last_obs).unsqueeze(1)  # (B, 1, D)
        # Append goal token
        goal_token = goal_feat.unsqueeze(1)               # (B, 1, D)
        memory = torch.cat([scene_ctx, goal_token], dim=1)  # (B, T+1, D)

        preds = []
        cur = inp_seq
        for t in range(self.pred_len):
            tgt = self.pe(cur)
            out = self.decoder(tgt, memory)               # (B, t+1, D)
            delta = self.out_proj(out[:, -1])             # (B, 2)
            preds.append(delta)
            new_tok = self.step_embed(delta).unsqueeze(1) # (B, 1, D)
            cur = torch.cat([cur, new_tok], dim=1)

        return torch.stack(preds, dim=1)  # (B, pred_len, 2)


# ─── Social Transformer — Main Model ─────────────────────────────────────────
class SocialTransformer(nn.Module):
    """
    Full Social Transformer model.

    Inputs (via batch dict):
        obs        (B, obs_len, 2)                — past coordinates
        social_obs (B, obs_len, max_agents, 2)    — neighbour positions
        social_mask(B, obs_len, max_agents)        — neighbour validity

    Outputs:
        trajs      (B, K, pred_len, 2)            — K future trajectory modes
        mode_probs (B, K)                          — mode probabilities
    """

    def __init__(self, cfg=MODEL_CFG):
        super().__init__()
        self.cfg = cfg
        D  = cfg.hidden_dim
        Nh = cfg.num_heads
        Nl = cfg.num_layers

        # ── Input projections ──────────────────────────────────────────────
        self.obs_embed = nn.Sequential(
            nn.Linear(cfg.input_dim, D), nn.GELU(),
            nn.Linear(D, D),
        )
        self.nb_embed = nn.Sequential(
            nn.Linear(2, D // 2), nn.GELU(),
            nn.Linear(D // 2, D),
        )

        # ── Positional encoding ────────────────────────────────────────────
        self.obs_pe = SinusoidalPE(D, max_len=cfg.obs_len + 1, dropout=cfg.dropout)
        self.nb_pe  = SinusoidalPE(D, max_len=cfg.obs_len * cfg.max_agents + 1,
                                   dropout=cfg.dropout)

        # ── Temporal self-attention on focal agent ─────────────────────────
        self.temporal_enc = TemporalEncoder(D, Nh, Nl, cfg.dropout)

        # ── Social cross-attention ─────────────────────────────────────────
        self.social_attn = SocialCrossAttention(D, Nh, cfg.dropout)

        # ── Scene-level [CLS] token ────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # ── Goal-conditioned module ────────────────────────────────────────
        self.goal_module: Optional[GoalModule] = None
        if cfg.goal_conditioned:
            self.goal_module = GoalModule(D, cfg.num_modes)

        # ── K trajectory decoders ──────────────────────────────────────────
        self.traj_decoders = nn.ModuleList([
            TrajectoryDecoder(D, Nh, max(1, Nl // 2), cfg.pred_len, cfg.dropout)
            for _ in range(cfg.num_modes)
        ])

        # ── Mode probability head ──────────────────────────────────────────
        self.mode_head = nn.Sequential(
            nn.Linear(D, D // 2), nn.GELU(),
            nn.Linear(D // 2, cfg.num_modes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _encode_neighbours(self,
                           social_obs:  torch.Tensor,   # (B, T, N, 2)
                           social_mask: torch.Tensor,   # (B, T, N)
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Flatten neighbour observations into a single context sequence."""
        B, T, N, _ = social_obs.shape
        # Embed: (B, T, N, D)
        nb_feats = self.nb_embed(social_obs)
        nb_feats = nb_feats.view(B, T * N, -1)           # (B, T*N, D)
        nb_feats = self.nb_pe(nb_feats)

        # Key-padding mask: True = ignore
        nb_pad_mask = (~social_mask).view(B, T * N)       # (B, T*N)
        return nb_feats, nb_pad_mask

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        obs         = batch["obs"]           # (B, T, 2)
        social_obs  = batch["social_obs"]    # (B, T, N, 2)
        social_mask = batch["social_mask"]   # (B, T, N)
        B, T, _ = obs.shape

        # ── Embed & encode focal agent ──────────────────────────────────────
        x = self.obs_embed(obs)              # (B, T, D)
        # Prepend [CLS] token
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        x = torch.cat([cls, x], dim=1)          # (B, T+1, D)
        x = self.obs_pe(x)
        x = self.temporal_enc(x)                # (B, T+1, D)
        obs_feats = x[:, 1:]                    # strip CLS: (B, T, D)
        scene_tok = x[:, 0]                     # (B, D)

        # ── Social cross-attention ──────────────────────────────────────────
        nb_feats, nb_pad_mask = self._encode_neighbours(social_obs, social_mask)
        # Only attend when there's at least one valid neighbour
        has_nb = social_mask.any(dim=-1).any(dim=-1)  # (B,)
        if has_nb.any():
            obs_feats_social = self.social_attn(
                obs_feats, nb_feats,
                key_padding_mask=nb_pad_mask if nb_pad_mask.any() else None,
            )
            # Only update agents that have neighbours
            obs_feats = torch.where(
                has_nb[:, None, None], obs_feats_social, obs_feats
            )

        # ── Goal module ─────────────────────────────────────────────────────
        if self.goal_module is not None:
            goal_feats, goal_offsets = self.goal_module(obs_feats)  # (B, K, D), (B, K, 2)
        else:
            goal_feats   = scene_tok.unsqueeze(1).expand(B, self.cfg.num_modes, -1)
            goal_offsets = None

        # ── Decode K trajectories ───────────────────────────────────────────
        last_obs = obs[:, -1]   # (B, 2)
        all_trajs = []
        for k in range(self.cfg.num_modes):
            traj_k = self.traj_decoders[k](
                obs_feats, goal_feats[:, k], last_obs
            )  # (B, pred_len, 2) — deltas
            all_trajs.append(traj_k)

        trajs = torch.stack(all_trajs, dim=1)          # (B, K, pred_len, 2)

        # Convert deltas → cumulative coordinates
        last_obs_exp = last_obs[:, None, None, :].expand_as(trajs)
        trajs_cum = torch.cumsum(trajs, dim=2) + last_obs_exp

        # ── Mode probabilities ──────────────────────────────────────────────
        mode_probs = torch.softmax(self.mode_head(scene_tok), dim=-1)  # (B, K)

        return trajs_cum, mode_probs
