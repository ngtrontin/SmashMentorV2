# SmashMentor V2: AI Badminton Stroke Analysis

An end-to-end computer vision system that records a badminton session on a Raspberry Pi, detects each hit by a selected player, classifies the stroke, and compares the player's joint angles with reference distributions from match footage.

## Highlights

- **Full pipeline:** edge capture, upload, inference server and web dashboard.
- **Pose-based temporal models:** a BiLSTM hit detector (PyTorch) and a BiGRU stroke classifier (TensorFlow/Keras).
- **Player selection:** YOLOv8 pose + ByteTrack. The user clicks the player to analyze, and is asked again if the track is lost.
- **Explainable feedback:** per-joint, per-phase scores instead of a single opaque number.

## Architecture

```mermaid
flowchart LR
    A[Raspberry Pi camera<br/>FFmpeg 1080p30] -->|MP4 upload| B[FastAPI server]
    W[Web upload] --> B
    B --> C[YOLOv8n-pose<br/>+ ByteTrack]
    C --> D[Hit detector<br/>BiLSTM]
    D --> E[Stroke classifier<br/>BiGRU]
    E --> F[Joint-angle scoring]
    F --> G[Dashboard<br/>+ JSON / CSV results]
```

1. The Pi sends 2 FPS preview frames while idle, records locally on **Start**, and uploads the MP4 on **Stop**.
2. Each frame goes through pose estimation (17 keypoints) and tracking.
3. The hit detector scores a 30-frame pose window. A hit needs probability ≥ 0.60 on 3 consecutive frames, with at least 15 frames between hits.
4. A 21-frame window centered on the hit is classified as `smash`, `drive`, `net_shot`, `lift` or `block`.
5. Eight joint angles and trunk lean are measured *before*, *at* and *after* the hit, then scored against the reference median using a Gaussian of the robust z-score.

The score measures **similarity to the reference data**. It is not a validated measure of ideal technique or injury risk.

## Results

### Hit detector (5,405 test windows, threshold 0.60)

| Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|
| 0.925 | 0.972 | 0.948 | 0.989 |

These are window-level metrics. Event-level accuracy on full videos has not been measured.

### Stroke classifier: pose + shuttle trajectory, v2 (1,874 test samples)

Accuracy **78.2%**, macro-F1 **0.736**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| smash | 0.91 | 0.90 | 0.91 | 332 |
| lift | 0.95 | 0.83 | 0.89 | 450 |
| net_shot | 0.82 | 0.84 | 0.83 | 639 |
| block | 0.48 | 0.75 | 0.59 | 212 |
| drive | 0.56 | 0.40 | 0.47 | 241 |

![Confusion matrix](models/bfmd_pose_trajectory_21_5class_no_drop_dual_bigru_v2/confusion_matrix_no_drop_v2.png)

**Main error:** `drive` is often predicted as `block` (89 of 241 samples).

> **Note on model versions:** the live server uses a *pose-only v3* classifier, because it has no shuttle trajectory at inference time. The metrics above belong to the dual-input v2 model included in this repository, not to v3.

## Model details

| Component | Input | Architecture |
|---|---|---|
| Hit detector | 30 × 51 (box-normalized pose) | 2-layer BiLSTM (96), LayerNorm, sigmoid |
| Stroke classifier v2 | pose 21 × 51, shuttle 21 × 3 | Two BiGRU branches (96 / 48), fused into dense 160 → 80 → 5 |

The classifier training set is class-balanced (650 samples per class, 3,250 total), with 2,135 validation samples. The `drop` class was excluded.

Data source: [BFMD, a full-match badminton dataset](https://arxiv.org/abs/2603.25533).

## Getting started

### Server

```bash
git lfs install && git lfs pull        # dataset .npy files are stored in Git LFS
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-host.txt
python host_server.py                  # http://localhost:8000
```

The server expects the classifier in `models/bfmd_pose_21_5class_no_drop_bigru_v3/` (`best_model_pose_only_v3.keras` and `config_pose_only_v3.json`).

### Raspberry Pi client

```bash
sudo apt install ffmpeg python3-requests
python3 pi_setup/pi_camera.py --server <SERVER_IP> --camera /dev/video0
```

Open the dashboard, aim the camera using the preview, press **Start**, then **Stop & Upload**. You can also upload an existing video from the profile page.

## Project structure

```
host_server.py     FastAPI server and inference pipeline
pi_setup/          Raspberry Pi camera client
web/               Dashboard, profile and login pages
models/            Hit detector and stroke classifier, with evaluation reports
training/          Classifier training script and datasets
angles_output/     Joint-angle reference statistics
```

## Limitations and next steps

- Improve `drive` / `block` separation (more temporal context, shuttle features at inference).
- Add a shuttle detector so the dual-input model can run live.
- Joint angles are 2D and depend on camera viewpoint.
- The server handles one session at a time and has no authentication; run it on a trusted local network.
- Web login is a browser-only demo (`localStorage`), not real account security.
