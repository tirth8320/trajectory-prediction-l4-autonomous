# Pedestrian & Cyclist Trajectory Prediction
### L4 Urban Autonomy | nuScenes | Problem Statement 1

## Results
| Metric | Score | vs Baseline |
|--------|-------|-------------|
| minADE | 0.1549m | 82% better |
| minFDE | 0.3355m | 80% better |
| Miss Rate | 0.32% | 99% better |

## How to run
pip install -r requirements.txt
py train_clean.py --dataroot /path/to/nuscenes --version v1.0-mini
py evaluate_winning.py --checkpoint checkpoints/best_clean.pt --val --visualise

## Live demo with mobile camera
py live_demo.py --checkpoint checkpoints/best_clean.pt --ip YOUR_PHONE_IP

## Architecture
- 6D motion features (x, y, vx, vy, ax, ay)
- HD Map integration (lanes + crosswalks)
- GNN Social Module (10m radius)
- Goal-conditioned K=3 decoder
- Winner-Takes-All loss
```

---

## Final folder structure on GitHub
```
trajectory-prediction-l4-autonomous/
├── README.md              ← description + results
├── requirements.txt       ← dependencies
├── config.py
├── train_clean.py         ← main training script
├── evaluate_winning.py    ← evaluation
├── predict.py             ← single prediction
├── live_demo.py           ← mobile camera demo
├── models/
│   ├── winning_model.py
│   ├── social_transformer.py
│   └── social_lstm.py
├── data/
│   └── enhanced_dataset.py
├── utils/
│   ├── metrics.py
│   └── gmm_loss.py
└── results/
    ├── winning_predictions.png
    ├── winning_worst.png
    └── winning_diversity.png
