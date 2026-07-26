# Team 36 — Gesture-Controlled Slideshow

Real-time gesture recognition with **MediaPipe Pose** + a NumPy MLP from our custom framework [`mlfw`](https://gitlab2.informatik.uni-wuerzburg.de/hci/teaching/courses/machine-learning/student-submissions/ws25/Team-36/final_submission_team_36_ml_framework), used to control a Reveal.js slideshow.

| Repo | Role |
|------|------|
| **This repo** (`final_submission_team_36`) | Camera, MediaPipe, features, training, live demo, M6 evaluation |
| **[`mlfw`](https://gitlab2.informatik.uni-wuerzburg.de/hci/teaching/courses/machine-learning/student-submissions/ws25/Team-36/final_submission_team_36_ml_framework)** | NumPy MLP, optimizers, PCA, metrics, training plots (O1–O3) |

---

## Exam quick start

### 1) Environment (M4)

From the **repository root**:

```bash
python -m venv .venv
```

Activate:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows CMD
.venv\Scripts\activate.bat

# Linux / macOS
source .venv/bin/activate
```

Install dependencies (pulls `mlfw` from GitLab):

```bash
pip install -r requirements.txt
```

### 2) Live slideshow control (M3)

**Terminal A** — web server:

```bash
python slideshow/slideshow_server.py
```

Open [http://127.0.0.1:8800](http://127.0.0.1:8800).

**Terminal B** — camera + gestures:

```bash
python slideshow/control_slideshow.py
```

Keep the browser and the camera window open during the demo.

#### Gestures

| Label | Meaning | Slideshow action |
|-------|---------|------------------|
| `Rt` | right arm, clockwise rotate | rotate image |
| `SLt` | swipe left | previous slide |
| `SRt` | swipe right | next slide |
| `idle` | no gesture | nothing |
| `pin` | thumb + index together | zoom out |

**M2 mandatory names:** `Rt`, `SLt`, `SRt`, `idle`  
**M6 events / scoring:** `Rt`, `SLt`, `SRt`, `pin`, `idle` (other optionals → idle).

### 3) Performance evaluation (M6 / M6.1)

Run from the **repository root**:

```bash
python performance_evaluation/log_emitted_events_to_csv.py \
  --import-csv-file="D:/A.csv" \
  --export-csv-file="D:/A_events.csv"
```

- Causal (past + current frames only)
- Loads `final_project/models/mlp_m6_*.npz`
- Writes an `events` column with `Rt`, `SLt`, `SRt`, `pin`, or `idle`
- Postprocess: conf ≥ 0.45, stable = 3, cooldown ≈ 1.23 s (`data/m6_eval/best_thresholds.txt`)

Score:

```bash
python performance_evaluation/calculator.py \
  --predicted_events_csv="D:/A_events.csv" \
  --ground_truth_csv="D:/A.csv"
```

---

## Project layout

```
final_submission_team_36/
├── requirements.txt
├── README.md
├── Teaser_video_Team36.mp4                # M5
├── Team36_Gesture_Project_Presentation.pptx  # M7
├── final_project/
│   ├── src/                               # train / live / preprocess / features
│   ├── process_videos/                    # MediaPipe helpers
│   └── models/
│       ├── mlp_m6_gesture.npz             # trained MLP (M3 + M6)
│       ├── mlp_m6_norm.npz                # mean/std + PCA
│       └── training_runs/                 # curves + confusion matrices (O1.1)
├── slideshow/                             # FastAPI server + Reveal.js UI
├── performance_evaluation/                # M6 scripts + calculator
├── scripts/                               # optional tuning helpers
└── data/
    ├── {person}_data/                     # videos + ELAN annotations
    ├── debug_frames/                      # cached feature CSVs
    └── m6_eval/best_thresholds.txt
```

---

## System pipeline

```
Webcam / CSV frames
        │
        ▼
MediaPipe Pose landmarks
        │
        ▼
Preprocess (resample, smooth, recenter, velocity)
        │
        ▼
Compact features
        │
        ▼
Sliding window → PCA + MLP (mlfw)
        │
        ▼
Postprocess (confidence + stable count + cooldown)
        │
        ▼
One event → slideshow  /  events CSV (M6)
```

---

## Training (optional — models are already saved)

One model for **M3 live** and **M6 scoring** (classes: `idle`, `Rt`, `SLt`, `SRt`, `pin`):

```bash
python -m final_project.src.train --reuse-debug-csv --model-prefix mlp_m6 \
  --optimizer adam --pca-components 128 --epochs 50 --balance downsample_only \
  --run-dir final_project/models/training_runs/m6_pin_v2
```

Useful flags:

| Flag | Purpose |
|------|---------|
| `--optimizer {gd,momentum,adam}` | Optimizers (O3) |
| `--pca-components N` | PCA (O2); `0` disables |
| `--reuse-debug-csv` | Skip MediaPipe re-extraction |
| `--hidden-dim`, `--lr`, `--l2` | Network / regularisation |

Outputs:

- `final_project/models/mlp_m6_gesture.npz` + `mlp_m6_norm.npz`
- Training curves / confusion matrices under `final_project/models/training_runs/`

Offline sanity check:

```bash
python -m final_project.src.infer
```

---

## ML framework (`mlfw`) — O1 / O1.1 / O2 / O3

There is **no copy** of the framework source in this repository. It is installed via `requirements.txt` from:

```
git+https://gitlab2.informatik.uni-wuerzburg.de/hci/teaching/courses/machine-learning/student-submissions/ws25/Team-36/final_submission_team_36_ml_framework.git
```

| Exam task | What we use | Where |
|-----------|-------------|--------|
| **M1** | NumPy MLP + preprocess + debounce | `mlfw.model.MLPAdapter`, `train.py`, `live_infer.py` |
| **O1** | Custom ML framework | `mlfw` package |
| **O1.1** | Metrics + plots | `mlfw.metrics`, `mlfw.visualization` |
| **O2** | PCA | `mlfw.pca.PCA` (128 components) |
| **O3** | Multiple optimizers | Adam / Momentum / GradientDescent |

| Import | Purpose |
|--------|---------|
| `mlfw.model.MLPAdapter` | 2-layer MLP classifier |
| `mlfw.pca.PCA` | Dimensionality reduction (e.g. 1632 → 128) |
| `mlfw.optimizers.*` | Weight updates |
| `mlfw.metrics` | Accuracy, F1, confusion matrix |
| `mlfw.visualization` | Loss / accuracy / F1 curves |

Both model files are required at inference:

| File | Contents |
|------|----------|
| `mlp_m6_gesture.npz` | MLP weights |
| `mlp_m6_norm.npz` | Feature columns, mean/std, PCA matrices |

See the [framework README](https://gitlab2.informatik.uni-wuerzburg.de/hci/teaching/courses/machine-learning/student-submissions/ws25/Team-36/final_submission_team_36_ml_framework) for API details and demos.

---

## Exam task map

| ID | Status | Implementation |
|----|--------|----------------|
| **M1** | Done | NumPy MLP (`mlfw`) + preprocess + postprocess (1 event / gesture) |
| **M2** | Done | `Rt` / `SLt` / `SRt` / `idle` with one network |
| **M3** | Done | `slideshow/control_slideshow.py` + live webcam |
| **M4** | Done | `requirements.txt` + this README |
| **M5** | Teaser video | `Teaser_video_Team36.mp4` (also in orga repo) |
| **M6** | Done | `performance_evaluation/log_emitted_events_to_csv.py` |
| **M7** | Presentation | `Team36_Gesture_Project_Presentation.pptx` |
| **O1–O3** | Done | Separate `mlfw` GitLab repository |

---

## Notes

- Run all commands from the **repository root**.
- Software whitelist: NumPy, pandas, matplotlib, MediaPipe, OpenCV (camera/image I/O only), Jupyter, PyYAML. All ML goes through **`mlfw`** (no sklearn / TensorFlow / PyTorch / scipy).
- Live tip for **Rt**: large right-arm clockwise circle.
