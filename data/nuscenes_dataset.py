"""
data/nuscenes_dataset.py
─────────────────────────────────────────────────────────────────────────────
nuScenes pedestrian & cyclist trajectory dataset.

Pipeline:
  1. Iterate every scene → every keyframe sample.
  2. For each sample, collect all pedestrian / cyclist annotations.
  3. Build (obs_len, 2) → (pred_len, 2) pairs in world coordinates.
  4. Normalize to agent-centric frame (last obs position = origin,
     heading aligned to last movement direction).
  5. Compute social context: relative positions of all neighbours
     within SOCIAL_RADIUS at each observed timestep.

Usage:
    from data.nuscenes_dataset import build_dataloaders
    train_dl, val_dl, test_dl = build_dataloaders()
"""

import os
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# nuScenes devkit
try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    HAS_NUSCENES = True
except ImportError:
    HAS_NUSCENES = False
    warnings.warn("nuscenes-devkit not installed. Using synthetic data mode.")

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    NUSCENES_DATAROOT, NUSCENES_VERSION,
    OBS_LEN, PRED_LEN, MAX_AGENTS, SOCIAL_RADIUS,
    TRAIN_CFG,
)


# ─── Category filter ────────────────────────────────────────────────────────
AGENT_CATEGORIES = {
    "human.pedestrian.adult",
    "human.pedestrian.child",
    "human.pedestrian.construction_worker",
    "human.pedestrian.police_officer",
    "vehicle.bicycle",
}


# ─── Data structures ─────────────────────────────────────────────────────────
class TrajectoryData:
    """Container for one training sample."""
    __slots__ = ["obs", "pred", "obs_mask", "pred_mask",
                 "social_obs", "social_mask", "scene_id", "agent_id"]

    def __init__(self, obs, pred, obs_mask, pred_mask,
                 social_obs, social_mask, scene_id="", agent_id=""):
        self.obs        = obs         # (obs_len, 2)  agent-centric (x, y)
        self.pred       = pred        # (pred_len, 2)
        self.obs_mask   = obs_mask    # (obs_len,)    bool — valid frames
        self.pred_mask  = pred_mask   # (pred_len,)
        self.social_obs = social_obs  # (obs_len, max_agents, 2) relative pos of neighbours
        self.social_mask= social_mask # (obs_len, max_agents) bool — valid neighbours
        self.scene_id   = scene_id
        self.agent_id   = agent_id


# ─── nuScenes extractor ──────────────────────────────────────────────────────
class NuScenesExtractor:
    """Extracts raw trajectories from nuScenes annotations."""

    def __init__(self, dataroot: str = NUSCENES_DATAROOT,
                 version: str = NUSCENES_VERSION):
        if not HAS_NUSCENES:
            raise RuntimeError("Install nuscenes-devkit: pip install nuscenes-devkit")
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)

    def get_split_scenes(self, split: str) -> List[str]:
        """Return scene tokens for train / val / test."""
        splits = create_splits_scenes()
        split_map = {"train": "train", "val": "val", "test": "test"}
        return splits[split_map[split]]

    def extract_scene_trajectories(self, scene_token: str) -> List[Dict]:
        """
        Extract all agent trajectories within a scene.
        Returns list of dicts: {agent_id, timestamps, positions (world), category}
        """
        scene = self.nusc.get("scene", scene_token)
        agent_tracks: Dict[str, Dict] = {}

        sample_token = scene["first_sample_token"]
        while sample_token:
            sample = self.nusc.get("sample", sample_token)
            timestamp = sample["timestamp"] / 1e6  # µs → s

            for ann_token in sample["anns"]:
                ann = self.nusc.get("sample_annotation", ann_token)
                category = ann["category_name"]

                # Filter to pedestrians & cyclists
                if not any(category.startswith(c) for c in AGENT_CATEGORIES):
                    continue

                iid = ann["instance_token"]
                pos = np.array(ann["translation"][:2], dtype=np.float32)  # x, y only

                if iid not in agent_tracks:
                    agent_tracks[iid] = {"positions": [], "timestamps": [],
                                         "category": category, "agent_id": iid}
                agent_tracks[iid]["positions"].append(pos)
                agent_tracks[iid]["timestamps"].append(timestamp)

            sample_token = sample["next"]

        return list(agent_tracks.values())

    def build_samples(self, scene_token: str, total_len: int) -> List[Dict]:
        """Slide a window of length total_len over each agent's track."""
        tracks = self.extract_scene_trajectories(scene_token)
        samples = []
        window = total_len  # obs_len + pred_len

        for track in tracks:
            positions  = np.stack(track["positions"])   # (T, 2)
            timestamps = np.array(track["timestamps"])  # (T,)
            T = len(positions)
            if T < window:
                continue
            for start in range(T - window + 1):
                samples.append({
                    "positions":  positions[start: start + window],
                    "timestamps": timestamps[start: start + window],
                    "category":   track["category"],
                    "agent_id":   track["agent_id"],
                    "scene_id":   scene_token,
                    "all_tracks": tracks,   # needed for social context
                    "start_idx":  start,
                })
        return samples


# ─── Coordinate utilities ────────────────────────────────────────────────────
def agent_centric(positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Shift & rotate trajectory so that:
      • last observed frame is at (0, 0)
      • agent's last movement direction aligns with the +x axis.

    Returns:
        normalized positions, reference translation, reference angle
    """
    ref_pos = positions[OBS_LEN - 1].copy()
    centered = positions - ref_pos

    # Compute heading from second-to-last → last observed frame
    if OBS_LEN >= 2:
        dxy = positions[OBS_LEN - 1] - positions[OBS_LEN - 2]
        angle = np.arctan2(dxy[1], dxy[0])
    else:
        angle = 0.0

    cos_a, sin_a = np.cos(-angle), np.sin(-angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    normalized = (rot @ centered.T).T
    return normalized.astype(np.float32), ref_pos, angle


def inverse_transform(positions: np.ndarray, ref_pos: np.ndarray,
                      angle: float) -> np.ndarray:
    """Undo agent_centric normalization (for visualisation / evaluation)."""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return (rot @ positions.T).T + ref_pos


def build_social_tensor(target_pos: np.ndarray,
                        all_tracks: List[Dict],
                        start_idx: int,
                        ref_pos: np.ndarray,
                        angle: float,
                        agent_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build neighbour tensors for the observation window.

    Returns:
        social_obs  (OBS_LEN, MAX_AGENTS, 2) — relative positions
        social_mask (OBS_LEN, MAX_AGENTS)    — 1 = valid neighbour
    """
    social_obs  = np.zeros((OBS_LEN, MAX_AGENTS, 2), dtype=np.float32)
    social_mask = np.zeros((OBS_LEN, MAX_AGENTS),    dtype=bool)

    cos_a, sin_a = np.cos(-angle), np.sin(-angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

    neighbour_slot = 0
    for track in all_tracks:
        if track["agent_id"] == agent_id:
            continue
        if neighbour_slot >= MAX_AGENTS:
            break

        n_pos = np.stack(track["positions"])  # (T_n, 2)
        for t in range(OBS_LEN):
            global_t = start_idx + t
            if global_t >= len(n_pos):
                continue
            nb_world = n_pos[global_t]
            dist = np.linalg.norm(nb_world - ref_pos)
            if dist > SOCIAL_RADIUS:
                continue
            # Transform to agent-centric frame
            rel = nb_world - ref_pos
            rel_rot = rot @ rel
            social_obs[t, neighbour_slot] = rel_rot
            social_mask[t, neighbour_slot] = True

        neighbour_slot += 1

    return social_obs, social_mask


# ─── PyTorch Dataset ─────────────────────────────────────────────────────────
class TrajectoryDataset(Dataset):
    """PyTorch dataset wrapping pre-processed trajectory samples."""

    def __init__(self, samples: List[TrajectoryData]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {
            "obs":          torch.from_numpy(s.obs),          # (obs_len, 2)
            "pred":         torch.from_numpy(s.pred),         # (pred_len, 2)
            "obs_mask":     torch.from_numpy(s.obs_mask),     # (obs_len,)
            "pred_mask":    torch.from_numpy(s.pred_mask),    # (pred_len,)
            "social_obs":   torch.from_numpy(s.social_obs),   # (obs_len, max_agents, 2)
            "social_mask":  torch.from_numpy(s.social_mask),  # (obs_len, max_agents)
        }


# ─── Synthetic data (fallback when nuScenes unavailable) ────────────────────
def generate_synthetic_samples(n_samples: int = 2000,
                                seed: int = 42) -> List[TrajectoryData]:
    """
    Generate synthetic pedestrian-like trajectories for offline testing.
    Straight-line walk with small random perturbations + optional turn.
    """
    rng = np.random.default_rng(seed)
    total_len = OBS_LEN + PRED_LEN
    samples = []

    for i in range(n_samples):
        speed  = rng.uniform(0.5, 2.5)          # m/s
        angle  = rng.uniform(0, 2 * np.pi)      # initial heading
        turn   = rng.uniform(-0.3, 0.3)         # heading change per step

        positions = np.zeros((total_len, 2), dtype=np.float32)
        for t in range(1, total_len):
            angle += turn * rng.normal(0, 0.1)
            dx = speed * np.cos(angle) + rng.normal(0, 0.05)
            dy = speed * np.sin(angle) + rng.normal(0, 0.05)
            positions[t] = positions[t - 1] + np.array([dx, dy])

        norm_pos, ref_pos, ref_angle = agent_centric(positions)
        obs  = norm_pos[:OBS_LEN]
        pred = norm_pos[OBS_LEN:]

        # Fake social context — 2 random neighbours
        social_obs  = np.zeros((OBS_LEN, MAX_AGENTS, 2), dtype=np.float32)
        social_mask = np.zeros((OBS_LEN, MAX_AGENTS),    dtype=bool)
        n_nb = rng.integers(0, 4)
        for nb in range(min(n_nb, MAX_AGENTS)):
            for t in range(OBS_LEN):
                social_obs[t, nb] = rng.uniform(-5, 5, size=2)
                social_mask[t, nb] = True

        samples.append(TrajectoryData(
            obs=obs, pred=pred,
            obs_mask=np.ones(OBS_LEN, dtype=bool),
            pred_mask=np.ones(PRED_LEN, dtype=bool),
            social_obs=social_obs, social_mask=social_mask,
            scene_id=f"synthetic_{i}", agent_id=f"agent_{i}",
        ))
    return samples


# ─── Build dataloaders ───────────────────────────────────────────────────────
def build_dataloaders(
    dataroot: str = NUSCENES_DATAROOT,
    version: str  = NUSCENES_VERSION,
    batch_size: int = TRAIN_CFG.batch_size,
    num_workers: int = TRAIN_CFG.num_workers,
    cache_path: Optional[str] = "./data/cache",
    use_synthetic: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).
    Falls back to synthetic data if nuScenes is unavailable.
    """
    if use_synthetic or not HAS_NUSCENES or not os.path.exists(dataroot):
        print("⚠  Using synthetic data (set NUSCENES_DATAROOT for real data).")
        all_samples = generate_synthetic_samples(3000)
        n = len(all_samples)
        train_s = all_samples[:int(0.7 * n)]
        val_s   = all_samples[int(0.7 * n): int(0.85 * n)]
        test_s  = all_samples[int(0.85 * n):]
    else:
        train_s, val_s, test_s = _load_nuscenes_splits(dataroot, version, cache_path)

    make_dl = lambda s, shuffle: DataLoader(
        TrajectoryDataset(s), batch_size=batch_size,
        shuffle=shuffle, num_workers=num_workers, pin_memory=True,
    )
    return make_dl(train_s, True), make_dl(val_s, False), make_dl(test_s, False)


def _load_nuscenes_splits(dataroot, version, cache_path):
    """Load / cache processed nuScenes samples for all three splits."""
    Path(cache_path).mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "val": [], "test": []}
    extractor = NuScenesExtractor(dataroot=dataroot, version=version)
    total_len = OBS_LEN + PRED_LEN

    for split in ["train", "val", "test"]:
        cache_file = Path(cache_path) / f"{split}_{version}.pkl"
        if cache_file.exists():
            print(f"Loading cached {split} split …")
            with open(cache_file, "rb") as f:
                splits[split] = pickle.load(f)
            continue

        print(f"Processing {split} split from nuScenes …")
        scenes = extractor.get_split_scenes(split)
        samples_raw = []
        for sc in scenes:
            # get scene token from scene name
            sc_records = [s for s in extractor.nusc.scene if s["name"] == sc]
            if not sc_records:
                continue
            samples_raw.extend(extractor.build_samples(sc_records[0]["token"], total_len))

        processed = []
        for raw in samples_raw:
            positions = raw["positions"]  # (total_len, 2)
            norm_pos, ref_pos, ref_angle = agent_centric(positions)
            obs  = norm_pos[:OBS_LEN]
            pred = norm_pos[OBS_LEN:]
            social_obs, social_mask = build_social_tensor(
                positions[:OBS_LEN], raw["all_tracks"],
                raw["start_idx"], ref_pos, ref_angle, raw["agent_id"],
            )
            processed.append(TrajectoryData(
                obs=obs, pred=pred,
                obs_mask=np.ones(OBS_LEN, dtype=bool),
                pred_mask=np.ones(PRED_LEN, dtype=bool),
                social_obs=social_obs, social_mask=social_mask,
                scene_id=raw["scene_id"], agent_id=raw["agent_id"],
            ))

        splits[split] = processed
        with open(cache_file, "wb") as f:
            pickle.dump(processed, f)
        print(f"  → {len(processed)} samples saved to {cache_file}")

    return splits["train"], splits["val"], splits["test"]
