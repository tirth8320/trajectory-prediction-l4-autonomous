"""
live_demo.py — Real-time trajectory prediction from mobile camera
================================================================
Setup:
  1. Install IP Webcam app on phone (Android) or DroidCam (iPhone)
  2. Connect phone and laptop to SAME WiFi network
  3. Open app and note the IP address shown (e.g. 192.168.1.5:8080)
  4. Run: py live_demo.py --ip 192.168.1.5 --port 8080

Controls:
  Q = quit
  R = reset tracked person
  S = screenshot
"""

import argparse
import time
import collections
import cv2
import numpy as np
import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from models.winning_model import build_winning_model
from config import OBS_LEN, PRED_LEN, MAX_AGENTS


# ── Colors ────────────────────────────────────────────────────────────────────
MODE_COLORS = [
    (239, 68,  68),   # red   — mode 1
    (59,  130, 246),  # blue  — mode 2
    (34,  197, 94),   # green — mode 3
]
WHITE  = (255, 255, 255)
YELLOW = (251, 191, 36)
GRAY   = (148, 163, 184)
BLACK  = (15,  23,  42)
DARK   = (30,  41,  59)


# ── Person detector ────────────────────────────────────────────────────────────
class PersonDetector:
    """
    Uses OpenCV HOG pedestrian detector.
    Detects people in each frame and returns their centre positions.
    No GPU needed — runs on CPU in real time.
    """
    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        """Returns list of (cx, cy) centre points of detected people."""
        # Resize for faster detection
        small = cv2.resize(frame, (640, 360))
        scale = frame.shape[1] / 640

        boxes, weights = self.hog.detectMultiScale(
            small, winStride=(8, 8), padding=(4, 4), scale=1.05
        )
        people = []
        if len(boxes) > 0:
            for (x, y, w, h) in boxes:
                cx = int((x + w / 2) * scale)
                cy = int((y + h / 2) * scale)
                people.append((cx, cy))
        return people


# ── Coordinate tracker ─────────────────────────────────────────────────────────
class PersonTracker:
    """
    Tracks the closest person across frames.
    Maintains a history of OBS_LEN positions.
    Converts pixel coords to world coords (metres) using a simple scale.
    """
    def __init__(self, pixels_per_metre=100):
        self.history    = collections.deque(maxlen=OBS_LEN)
        self.ppm        = pixels_per_metre   # tune this for your scene
        self.last_pos   = None
        self.frame_w    = 640
        self.frame_h    = 360

    def update(self, people, frame_shape):
        h, w = frame_shape[:2]
        self.frame_w = w
        self.frame_h = h

        if not people:
            return False

        # Track the largest / most central person
        cx_centre = w // 2
        cy_centre = h // 2
        people_sorted = sorted(people,
            key=lambda p: abs(p[0] - cx_centre) + abs(p[1] - cy_centre))
        px, py = people_sorted[0]

        # Convert to metres (origin = centre of frame)
        mx = (px - w / 2) / self.ppm
        my = (h / 2 - py) / self.ppm   # y flipped (up = positive)

        self.history.append([mx, my])
        self.last_pos = (px, py)
        return True

    def has_enough_history(self):
        return len(self.history) >= OBS_LEN

    def get_obs_tensor(self):
        """Returns (1, obs_len, 6) tensor with 6D features."""
        positions = np.array(list(self.history), dtype=np.float32)  # (T, 2)
        T = len(positions)

        # Build 6D features
        features = np.zeros((T, 6), dtype=np.float32)
        features[:, :2] = positions

        # Velocity
        if T >= 2:
            features[0, 2:4]  = positions[1] - positions[0]
            features[-1, 2:4] = positions[-1] - positions[-2]
            for t in range(1, T - 1):
                features[t, 2:4] = (positions[t+1] - positions[t-1]) / 2.0

        # Acceleration
        if T >= 3:
            features[0, 4:6]  = features[1, 2:4] - features[0, 2:4]
            features[-1, 4:6] = features[-1, 2:4] - features[-2, 2:4]
            for t in range(1, T - 1):
                features[t, 4:6] = (features[t+1, 2:4] - features[t-1, 2:4]) / 2.0

        obs = torch.from_numpy(features).unsqueeze(0)           # (1, T, 6)
        social_obs  = torch.zeros(1, T, MAX_AGENTS, 6)
        social_mask = torch.zeros(1, T, MAX_AGENTS, dtype=torch.bool)
        map_feats   = torch.zeros(1, T, 4)

        return {"obs": obs, "social_obs": social_obs,
                "social_mask": social_mask, "map_feats": map_feats}

    def world_to_pixel(self, mx, my):
        """Convert world coords back to pixel coords."""
        px = int(mx * self.ppm + self.frame_w / 2)
        py = int(self.frame_h / 2 - my * self.ppm)
        return px, py


# ── Drawing helpers ────────────────────────────────────────────────────────────
def draw_trajectory(frame, points_px, color, thickness=2, alpha=0.8):
    """Draw a trajectory line with dots at each point."""
    overlay = frame.copy()
    for i in range(1, len(points_px)):
        if points_px[i] and points_px[i-1]:
            cv2.line(overlay, points_px[i-1], points_px[i], color, thickness)
    for pt in points_px:
        if pt:
            cv2.circle(overlay, pt, 4, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_prediction(frame, traj_world, color, tracker, prob, mode_idx):
    """Draw one predicted trajectory mode."""
    px_points = []
    for (mx, my) in traj_world:
        px, py = tracker.world_to_pixel(mx, my)
        px_points.append((px, py))

    # Draw path line
    for i in range(1, len(px_points)):
        cv2.line(frame, px_points[i-1], px_points[i], color, 3)

    # Draw endpoint triangle
    if px_points:
        ex, ey = px_points[-1]
        pts = np.array([
            [ex,     ey - 12],
            [ex - 8, ey + 8],
            [ex + 8, ey + 8],
        ], np.int32)
        cv2.fillPoly(frame, [pts], color)

        # Probability label
        label = f"Mode {mode_idx+1}: {prob*100:.0f}%"
        cv2.putText(frame, label, (ex + 12, ey),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_observation(frame, history_world, tracker):
    """Draw the observed trajectory (past 2 seconds)."""
    px_points = []
    for (mx, my) in history_world:
        px_points.append(tracker.world_to_pixel(mx, my))

    for i in range(1, len(px_points)):
        cv2.line(frame, px_points[i-1], px_points[i], GRAY, 2)
    for pt in px_points:
        cv2.circle(frame, pt, 4, GRAY, -1)

    # Current position = white dot
    if px_points:
        cv2.circle(frame, px_points[-1], 8, WHITE, -1)
        cv2.circle(frame, px_points[-1], 10, GRAY, 2)


def draw_hud(frame, n_frames, fps, has_prediction, mode_probs=None):
    """Draw heads-up display overlay."""
    h, w = frame.shape[:2]

    # Dark panel at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 52), DARK, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Title
    cv2.putText(frame, "Trajectory Prediction — WinningModel",
                (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.0f}",
                (w - 100, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1, cv2.LINE_AA)

    # Status bar
    if n_frames < OBS_LEN:
        status = f"Collecting history... {n_frames}/{OBS_LEN} frames"
        color  = YELLOW
    elif has_prediction:
        status = "PREDICTING 3 future paths"
        color  = (34, 197, 94)
    else:
        status = "Waiting for person..."
        color  = GRAY

    cv2.putText(frame, status, (12, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # Mode probability bars (bottom right)
    if mode_probs is not None:
        bx, by = w - 160, h - 80
        for k, (prob, color) in enumerate(zip(mode_probs, MODE_COLORS)):
            bar_w = int(prob * 130)
            cv2.rectangle(frame, (bx, by + k*22), (bx + 130, by + k*22 + 16),
                          (50, 50, 70), -1)
            cv2.rectangle(frame, (bx, by + k*22), (bx + bar_w, by + k*22 + 16),
                          color, -1)
            cv2.putText(frame, f"M{k+1} {prob*100:.0f}%",
                        (bx + bar_w + 4, by + k*22 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)

    # Legend
    lx, ly = 12, h - 70
    items = [("Observation", GRAY), ("Mode 1", MODE_COLORS[0]),
             ("Mode 2", MODE_COLORS[1]), ("Mode 3", MODE_COLORS[2])]
    for i, (name, c) in enumerate(items):
        cv2.circle(frame, (lx + 6, ly + i*18), 5, c, -1)
        cv2.putText(frame, name, (lx + 16, ly + i*18 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1, cv2.LINE_AA)


# ── Main ───────────────────────────────────────────────────────────────────────
def main(args):
    # Load model
    print(f"\nLoading WinningModel from {args.checkpoint} ...")
    device = torch.device("cpu")
    model  = build_winning_model().to(device)
    ckpt   = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print("Model loaded.")

    # Connect to camera
    if args.ip:
        url = f"http://{args.ip}:{args.port}/video"
        print(f"\nConnecting to phone camera at {url}")
        print("Make sure your phone and laptop are on the SAME WiFi network!")
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        print("\nUsing laptop webcam (no --ip specified)")
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Cannot open camera. Check IP address and WiFi connection.")
        return

    print("Camera connected! Press Q to quit, R to reset, S to screenshot.\n")

    detector = PersonDetector()
    tracker  = PersonTracker(pixels_per_metre=args.ppm)

    fps_counter = collections.deque(maxlen=30)
    frame_count = 0
    last_pred   = None
    last_probs  = None
    screenshot_n = 0

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            print("Lost camera connection.")
            break

        frame_count += 1

        # Detect people every 2 frames for speed
        if frame_count % 2 == 0:
            people = detector.detect(frame)
            tracker.update(people, frame.shape)

        # Draw observation history
        if len(tracker.history) > 0:
            draw_observation(frame, list(tracker.history), tracker)

        # Run prediction when enough history collected
        has_pred = False
        if tracker.has_enough_history():
            with torch.no_grad():
                batch  = tracker.get_obs_tensor()
                means, _, mode_probs = model(batch)

            means_np = means[0].numpy()         # (K, T, 2)
            probs_np = mode_probs[0].numpy()    # (K,)
            last_pred  = means_np
            last_probs = probs_np
            has_pred   = True

        # Draw predictions
        if last_pred is not None:
            for k in range(last_pred.shape[0]):
                draw_prediction(
                    frame, last_pred[k], MODE_COLORS[k % len(MODE_COLORS)],
                    tracker, last_probs[k], k
                )

        # FPS
        fps_counter.append(time.time() - t0)
        fps = 1.0 / (sum(fps_counter) / len(fps_counter) + 1e-9)

        # HUD
        draw_hud(frame, len(tracker.history), fps, has_pred, last_probs)

        cv2.imshow("Trajectory Prediction — WinningModel", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            tracker.history.clear()
            last_pred  = None
            last_probs = None
            print("Reset tracker.")
        elif key == ord('s'):
            fname = f"screenshot_{screenshot_n:03d}.png"
            cv2.imwrite(fname, frame)
            screenshot_n += 1
            print(f"Saved {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("\nDemo ended.")


def parse_args():
    p = argparse.ArgumentParser(description="Live trajectory prediction from mobile camera")
    p.add_argument("--checkpoint", default="checkpoints/best_clean.pt")
    p.add_argument("--ip",   default=None, help="Phone IP address e.g. 192.168.1.5")
    p.add_argument("--port", default=8080,  type=int, help="Port from IP Webcam app")
    p.add_argument("--ppm",  default=80,    type=int, help="Pixels per metre scale (tune for your scene)")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())