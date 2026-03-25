"""
data/enhanced_dataset.py
─────────────────────────────────────────────────────────────────────────────
WINNING-LEVEL data pipeline with:
  1. 6D input features: (x, y, vx, vy, ax, ay) — velocity + acceleration
  2. Map-aware context: nearest lane/crosswalk distances from nuScenes HD maps
  3. Data augmentation: random rotation, flip, speed scaling, noise injection
  4. Proper train/val/test splits with no leakage
─────────────────────────────────────────────────────────────────────────────
"""

import os
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    from nuscenes.map_expansion.map_api import NuScenesMap
    HAS_NUSCENES = True
except ImportError:
    HAS_NUSCENES = False
    warnings.warn("nuscenes-devkit not installed. Using synthetic data.")

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    NUSCENES_DATAROOT, NUSCENES_VERSION,
    OBS_LEN, PRED_LEN, MAX_AGENTS, SOCIAL_RADIUS, TRAIN_CFG,
)

# nuScenes map names
MAP_NAMES = ['singapore-onenorth', 'singapore-hollandvillage',
             'singapore-queenstown', 'boston-seaport']

AGENT_CATEGORIES = {
    "human.pedestrian.adult",
    "human.pedestrian.child",
    "human.pedestrian.construction_worker",
    "human.pedestrian.police_officer",
    "vehicle.bicycle",
}


# ─── 6D feature extraction ───────────────────────────────────────────────────
def positions_to_features(positions: np.ndarray) -> np.ndarray:
    """
    Convert raw (x,y) positions → 6D feature vector per timestep.
    Features: (x, y, vx, vy, ax, ay)
    Uses finite differences for velocity and acceleration.
    """
    T = len(positions)
    features = np.zeros((T, 6), dtype=np.float32)
    features[:, :2] = positions

    # Velocity (central differences, forward/backward at edges)
    if T >= 2:
        features[0, 2:4]  = positions[1] - positions[0]
        features[-1, 2:4] = positions[-1] - positions[-2]
        for t in range(1, T - 1):
            features[t, 2:4] = (positions[t + 1] - positions[t - 1]) / 2.0

    # Acceleration (central differences of velocity)
    if T >= 3:
        features[0, 4:6]  = features[1, 2:4] - features[0, 2:4]
        features[-1, 4:6] = features[-1, 2:4] - features[-2, 2:4]
        for t in range(1, T - 1):
            features[t, 4:6] = (features[t + 1, 2:4] - features[t - 1, 2:4]) / 2.0

    return features


def agent_centric_6d(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Normalize 6D features to agent-centric frame.
    Translation: last obs position → origin
    Rotation: last obs heading → +x axis
    Returns: normalized features, ref_pos, ref_angle
    """
    ref_pos = features[OBS_LEN - 1, :2].copy()

    # Heading from velocity at last obs step
    vel = features[OBS_LEN - 1, 2:4]
    speed = np.linalg.norm(vel)
    if speed > 0.1:
        angle = np.arctan2(vel[1], vel[0])
    elif OBS_LEN >= 2:
        dxy = features[OBS_LEN - 1, :2] - features[OBS_LEN - 2, :2]
        angle = np.arctan2(dxy[1], dxy[0])
    else:
        angle = 0.0

    cos_a, sin_a = np.cos(-angle), np.sin(-angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

    norm = features.copy()
    # Rotate positions
    norm[:, :2] = (rot @ (features[:, :2] - ref_pos).T).T
    # Rotate velocities
    norm[:, 2:4] = (rot @ features[:, 2:4].T).T
    # Rotate accelerations
    norm[:, 4:6] = (rot @ features[:, 4:6].T).T

    return norm.astype(np.float32), ref_pos, angle


# ─── Map feature extraction ───────────────────────────────────────────────────
def get_map_features(pos_world: np.ndarray,        # (T, 2) world coords
                     nusc_map: Optional[object],
                     radius: float = 5.0) -> np.ndarray:
    """
    Extract 4 map features per timestep:
      [dist_to_nearest_lane, dist_to_nearest_crosswalk,
       on_walkway (0/1), on_road (0/1)]
    Falls back to zeros if map unavailable.
    """
    T = len(pos_world)
    map_feats = np.zeros((T, 4), dtype=np.float32)

    if nusc_map is None:
        return map_feats

    try:
        for t in range(T):
            x, y = float(pos_world[t, 0]), float(pos_world[t, 1])
            # Nearest lane
            lane = nusc_map.get_closest_lane(x, y, radius=radius)
            if lane:
                lp = nusc_map.get_arcline_path(lane)
                pts = np.array([[p[0], p[1]] for p in lp])
                d = np.min(np.linalg.norm(pts - [x, y], axis=1))
                map_feats[t, 0] = min(d, radius) / radius

            # Nearest ped crossing
            records = nusc_map.get_records_in_radius(x, y, radius, ['ped_crossing'])
            if records['ped_crossing']:
                map_feats[t, 1] = 0.5  # approximate — crossing nearby
                map_feats[t, 2] = 1.0  # on walkway

            map_feats[t, 3] = 1.0 if nusc_map.is_on_lane([x, y, 0]) else 0.0
    except Exception:
        pass  # map query failed — use zeros

    return map_feats


# ─── Data Augmentation ───────────────────────────────────────────────────────
class TrajectoryAugmenter:
    """
    Augmentation techniques that preserve trajectory semantics.
    Applied only during training.
    """
    def __init__(self, p_rotate=0.5, p_flip=0.3, p_speed=0.4, p_noise=0.5):
        self.p_rotate = p_rotate
        self.p_flip   = p_flip
        self.p_speed  = p_speed
        self.p_noise  = p_noise

    def __call__(self, obs: np.ndarray, pred: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """
        obs:  (obs_len, 6)
        pred: (pred_len, 2)
        Returns augmented (obs, pred).
        """
        # 1. Random rotation (any angle — model should be rotation invariant)
        if np.random.random() < self.p_rotate:
            angle = np.random.uniform(0, 2 * np.pi)
            obs, pred = self._rotate(obs, pred, angle)

        # 2. Random horizontal flip
        if np.random.random() < self.p_flip:
            obs[:, 1]  *= -1   # flip y position
            obs[:, 3]  *= -1   # flip vy
            obs[:, 5]  *= -1   # flip ay
            pred[:, 1] *= -1

        # 3. Speed scaling (stretch/compress time)
        if np.random.random() < self.p_speed:
            scale = np.random.uniform(0.7, 1.3)
            obs[:, :2]  *= scale
            obs[:, 2:4] *= scale
            obs[:, 4:6] *= scale
            pred         *= scale

        # 4. Small Gaussian noise on positions
        if np.random.random() < self.p_noise:
            noise_scale = np.random.uniform(0.01, 0.05)
            obs[:, :2]  += np.random.normal(0, noise_scale, (len(obs), 2))
            pred         += np.random.normal(0, noise_scale, (len(pred), 2))

        return obs.astype(np.float32), pred.astype(np.float32)

    def _rotate(self, obs, pred, angle):
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        obs_r = obs.copy()
        obs_r[:, :2] = (rot @ obs[:, :2].T).T
        obs_r[:, 2:4] = (rot @ obs[:, 2:4].T).T
        obs_r[:, 4:6] = (rot @ obs[:, 4:6].T).T
        pred_r = (rot @ pred.T).T
        return obs_r, pred_r


# ─── Enhanced TrajectoryData ─────────────────────────────────────────────────
class EnhancedTrajectoryData:
    __slots__ = ["obs", "pred", "obs_mask", "pred_mask",
                 "social_obs", "social_mask", "map_feats",
                 "scene_id", "agent_id"]

    def __init__(self, obs, pred, obs_mask, pred_mask,
                 social_obs, social_mask, map_feats,
                 scene_id="", agent_id=""):
        self.obs         = obs           # (obs_len, 6) — x,y,vx,vy,ax,ay
        self.pred        = pred          # (pred_len, 2) — x,y only
        self.obs_mask    = obs_mask      # (obs_len,)
        self.pred_mask   = pred_mask     # (pred_len,)
        self.social_obs  = social_obs    # (obs_len, max_agents, 6)
        self.social_mask = social_mask   # (obs_len, max_agents)
        self.map_feats   = map_feats     # (obs_len, 4)
        self.scene_id    = scene_id
        self.agent_id    = agent_id


# ─── PyTorch Dataset ─────────────────────────────────────────────────────────
class EnhancedDataset(Dataset):
    def __init__(self, samples: List[EnhancedTrajectoryData],
                 augment: bool = False):
        self.samples = samples
        self.augment = augment
        self.augmenter = TrajectoryAugmenter() if augment else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        obs  = s.obs.copy()
        pred = s.pred.copy()

        if self.augment and self.augmenter:
            obs, pred = self.augmenter(obs, pred)

        return {
            "obs":          torch.from_numpy(obs),
            "pred":         torch.from_numpy(pred),
            "obs_mask":     torch.from_numpy(s.obs_mask),
            "pred_mask":    torch.from_numpy(s.pred_mask),
            "social_obs":   torch.from_numpy(s.social_obs),
            "social_mask":  torch.from_numpy(s.social_mask),
            "map_feats":    torch.from_numpy(s.map_feats),
        }


# ─── Synthetic data generator (enhanced) ────────────────────────────────────
def generate_enhanced_synthetic(n_samples: int = 3000,
                                  seed: int = 42) -> List[EnhancedTrajectoryData]:
    """Generate synthetic samples with full 6D features."""
    rng = np.random.default_rng(seed)
    total_len = OBS_LEN + PRED_LEN
    samples = []

    for i in range(n_samples):
        speed  = rng.uniform(0.3, 2.5)
        angle  = rng.uniform(0, 2 * np.pi)
        turn   = rng.uniform(-0.25, 0.25)

        positions = np.zeros((total_len, 2), dtype=np.float32)
        for t in range(1, total_len):
            angle += turn + rng.normal(0, 0.05)
            speed_t = max(0.1, speed + rng.normal(0, 0.1))
            positions[t] = positions[t-1] + speed_t * np.array([np.cos(angle), np.sin(angle)])

        # Compute 6D features
        all_feats = positions_to_features(positions)
        norm_feats, ref_pos, ref_angle = agent_centric_6d(all_feats)

        obs  = norm_feats[:OBS_LEN]
        pred = norm_feats[OBS_LEN:, :2]

        # Social context (6D for neighbours)
        social_obs  = np.zeros((OBS_LEN, MAX_AGENTS, 6), dtype=np.float32)
        social_mask = np.zeros((OBS_LEN, MAX_AGENTS), dtype=bool)
        n_nb = rng.integers(0, 5)
        for nb in range(min(n_nb, MAX_AGENTS)):
            for t in range(OBS_LEN):
                social_obs[t, nb, :2] = rng.uniform(-SOCIAL_RADIUS, SOCIAL_RADIUS, 2)
                social_obs[t, nb, 2:4] = rng.uniform(-2, 2, 2)
                social_mask[t, nb] = True

        # Map features (zeros for synthetic)
        map_feats = np.zeros((OBS_LEN, 4), dtype=np.float32)

        samples.append(EnhancedTrajectoryData(
            obs=obs, pred=pred,
            obs_mask=np.ones(OBS_LEN, dtype=bool),
            pred_mask=np.ones(PRED_LEN, dtype=bool),
            social_obs=social_obs, social_mask=social_mask,
            map_feats=map_feats,
            scene_id=f"syn_{i}", agent_id=f"agent_{i}",
        ))
    return samples


# ─── nuScenes enhanced extractor ─────────────────────────────────────────────
class EnhancedNuScenesExtractor:
    def __init__(self, dataroot=NUSCENES_DATAROOT, version=NUSCENES_VERSION):
        if not HAS_NUSCENES:
            raise RuntimeError("Install nuscenes-devkit")
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        # Load maps
        self.maps = {}
        for map_name in MAP_NAMES:
            try:
                self.maps[map_name] = NuScenesMap(dataroot=dataroot, map_name=map_name)
            except Exception:
                pass

    def get_scene_map(self, scene_token: str):
        scene = self.nusc.get("scene", scene_token)
        log   = self.nusc.get("log", scene["log_token"])
        return self.maps.get(log["location"])

    def get_split_scenes(self, split):
        splits = create_splits_scenes()
        return splits[split]

    def extract_all_samples(self, scene_token: str,
                            nusc_map) -> List[EnhancedTrajectoryData]:
        scene = self.nusc.get("scene", scene_token)
        total_len = OBS_LEN + PRED_LEN

        # Collect all agent tracks
        agent_tracks: Dict[str, Dict] = {}
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample = self.nusc.get("sample", sample_token)
            for ann_token in sample["anns"]:
                ann = self.nusc.get("sample_annotation", ann_token)
                if not any(ann["category_name"].startswith(c) for c in AGENT_CATEGORIES):
                    continue
                iid = ann["instance_token"]
                pos = np.array(ann["translation"][:2], dtype=np.float32)
                if iid not in agent_tracks:
                    agent_tracks[iid] = {"positions": [], "agent_id": iid}
                agent_tracks[iid]["positions"].append(pos)
            sample_token = sample["next"]

        processed = []
        tracks = list(agent_tracks.values())

        for track in tracks:
            positions = np.stack(track["positions"])
            T = len(positions)
            if T < total_len:
                continue

            for start in range(T - total_len + 1):
                pos_window = positions[start: start + total_len]

                # 6D features
                all_feats = positions_to_features(pos_window)
                norm_feats, ref_pos, ref_angle = agent_centric_6d(all_feats)
                obs  = norm_feats[:OBS_LEN]
                pred = norm_feats[OBS_LEN:, :2]

                # Map features
                obs_world = pos_window[:OBS_LEN]
                map_feats = get_map_features(obs_world, nusc_map)

                # Social context
                cos_a, sin_a = np.cos(-ref_angle), np.sin(-ref_angle)
                rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
                social_obs  = np.zeros((OBS_LEN, MAX_AGENTS, 6), dtype=np.float32)
                social_mask = np.zeros((OBS_LEN, MAX_AGENTS), dtype=bool)
                nb_slot = 0

                for nb_track in tracks:
                    if nb_track["agent_id"] == track["agent_id"]:
                        continue
                    if nb_slot >= MAX_AGENTS:
                        break
                    nb_pos = np.stack(nb_track["positions"])
                    nb_feats_all = positions_to_features(nb_pos)

                    valid = False
                    for t in range(OBS_LEN):
                        gt = start + t
                        if gt >= len(nb_pos):
                            continue
                        dist = np.linalg.norm(nb_pos[gt] - ref_pos)
                        if dist > SOCIAL_RADIUS:
                            continue
                        rel_pos = rot @ (nb_pos[gt] - ref_pos)
                        rel_vel = rot @ nb_feats_all[gt, 2:4] if gt < len(nb_feats_all) else np.zeros(2)
                        rel_acc = rot @ nb_feats_all[gt, 4:6] if gt < len(nb_feats_all) else np.zeros(2)
                        social_obs[t, nb_slot, :2] = rel_pos
                        social_obs[t, nb_slot, 2:4] = rel_vel
                        social_obs[t, nb_slot, 4:6] = rel_acc
                        social_mask[t, nb_slot] = True
                        valid = True

                    if valid:
                        nb_slot += 1

                processed.append(EnhancedTrajectoryData(
                    obs=obs, pred=pred,
                    obs_mask=np.ones(OBS_LEN, dtype=bool),
                    pred_mask=np.ones(PRED_LEN, dtype=bool),
                    social_obs=social_obs, social_mask=social_mask,
                    map_feats=map_feats,
                    scene_id=scene_token, agent_id=track["agent_id"],
                ))
        return processed


# ─── Build DataLoaders ────────────────────────────────────────────────────────
def build_enhanced_dataloaders(
    dataroot=NUSCENES_DATAROOT, version=NUSCENES_VERSION,
    batch_size=TRAIN_CFG.batch_size, num_workers=TRAIN_CFG.num_workers,
    cache_path="./data/cache", use_synthetic=False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    if use_synthetic or not HAS_NUSCENES or not os.path.exists(dataroot):
        print("Using enhanced synthetic data...")
        all_s = generate_enhanced_synthetic(4000)
        n = len(all_s)
        tr, va, te = all_s[:int(.7*n)], all_s[int(.7*n):int(.85*n)], all_s[int(.85*n):]
    else:
        tr, va, te = _load_enhanced_nuscenes(dataroot, version, cache_path)

    make = lambda s, aug, sh: DataLoader(
        EnhancedDataset(s, augment=aug),
        batch_size=batch_size, shuffle=sh,
        num_workers=num_workers, pin_memory=True,
    )
    return make(tr, True, True), make(va, False, False), make(te, False, False)


def _load_enhanced_nuscenes(dataroot, version, cache_path):
    Path(cache_path).mkdir(parents=True, exist_ok=True)
    splits_out = {}
    extractor = EnhancedNuScenesExtractor(dataroot=dataroot, version=version)

    for split in ["train", "val", "test"]:
        cache_file = Path(cache_path) / f"enhanced_{split}_{version}.pkl"
        if cache_file.exists():
            print(f"Loading cached enhanced {split} split...")
            with open(cache_file, "rb") as f:
                splits_out[split] = pickle.load(f)
            continue

        print(f"Processing enhanced {split} split...")
        scenes = extractor.get_split_scenes(split)
        all_samples = []
        for sc_name in scenes:
            recs = [s for s in extractor.nusc.scene if s["name"] == sc_name]
            if not recs:
                continue
            sc_token = recs[0]["token"]
            nusc_map  = extractor.get_scene_map(sc_token)
            all_samples.extend(extractor.extract_all_samples(sc_token, nusc_map))

        splits_out[split] = all_samples
        with open(cache_file, "wb") as f:
            pickle.dump(all_samples, f)
        print(f"  → {len(all_samples)} enhanced samples saved.")

    return splits_out["train"], splits_out["val"], splits_out.get("test", splits_out["val"])
