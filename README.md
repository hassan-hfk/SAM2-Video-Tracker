# SAM2 Universal Video Tracker

> Track any object in a video from a box or a few words of text, with pixel-accurate masks.

A desktop application for tracking any object in video using **SAM 2 (Segment Anything Model 2)**, with two input modes:

1. **Box prompt** — draw a bounding box on any frame; SAM2 propagates the mask through the entire video.
2. **Text prompt** — type free-form class names (`"helmet, vest, person"`); GroundingDINO detects boxes automatically, which are passed to SAM2 for pixel-accurate tracking.

<p align="center">
  <img src="docs/ui_screenshot.jpg" width="850" alt="SAM2 tracker desktop UI"/>
</p>

**Contents:** [At a glance](#at-a-glance) · [Technical overview](#technical-overview) · [In depth](#in-depth) · [Getting started](#getting-started)

---

## At a glance

**What it is.** A desktop application for segmenting and tracking objects through a whole video. Draw a box, or type what to find ("helmet, vest, person"), and the app follows every object frame by frame with a precise mask.

**Why it matters.** Labelling video by hand is slow. This produces masks, boxes and COCO-style annotations for a whole clip from a single prompt, which is useful for dataset creation and video analysis.

**Highlights**

- Box prompts go straight to SAM 2; text prompts go through GroundingDINO first (the Grounded-SAM 2 pattern)
- Multi-object tracking, with refinement on any frame using positive/negative points
- Exports annotated MP4, mask video, per-frame PNG masks, COCO JSON and CSV boxes
- All inference runs off the UI thread, so the app stays responsive

**Stack:** Python, PyTorch, SAM 2, GroundingDINO, PyQt6, decord, OpenCV

---

## Technical overview

![Pipeline: box or text prompt, GroundingDINO, SAM 2 segmentation, mask propagation, refinement and export](docs/images/sam2_tracker_pipeline.png)

*Prompt once (box or text), SAM 2 propagates the masks through the whole video.*


### How it works

```mermaid
flowchart LR
    V[Video] --> F[Any frame]
    U1[Draw a box] --> SAM
    U2["Type classes<br/>'helmet, vest, person'"] --> GD[GroundingDINO<br/>open-vocabulary boxes]
    GD --> SAM[SAM 2<br/>promptable segmentation]
    F --> SAM
    SAM --> P[Propagate masks<br/>through the whole video]
    P --> R[Refine on any frame<br/>+/- points]
    R --> P
    P --> E[Export: annotated MP4, mask video,<br/>PNG masks, COCO JSON, CSV boxes]
```

<p align="center">
  <img src="docs/ui_screenshot.jpg" width="850" alt="SAM2 tracker desktop UI"/>
  <br/><i>Desktop UI: video canvas with mask/box/label toggles and timeline (left), box and text prompt panel and tracked-object list (right)</i>
</p>

### Features

- Box-prompt and text-prompt tracking on video
- Multi-object tracking with distinct colors per object
- Add / remove / refine prompts on any frame — not just frame 0
- Live preview with play / pause / seek / frame-step
- Export options: annotated video (MP4), mask video, per-frame masks (PNG), COCO-style JSON, CSV of bounding boxes
- Thread-safe — all heavy inference runs off the UI thread
- Persistent settings (last-used paths, model checkpoints, device)

### Stack

- **UI**: PyQt6
- **Tracking**: SAM2 (Meta) + GroundingDINO
- **Video I/O**: `decord` (read), `imageio-ffmpeg` (write), `opencv-python` (draw)
- **Runtime**: PyTorch ≥ 2.3 — CUDA strongly recommended, CPU works

### Project Structure

```
sam2_tracker/
├── app/              ← Entry point + application shell
├── core/             ← Model wrappers, tracker orchestrator, export
├── ui/               ← PyQt6 widgets
├── utils/            ← Video I/O, drawing, config
└── assets/           ← Icons, QSS stylesheet
```

---

## In depth

### Why This Design

SAM 2 is promptable by **points, boxes, and masks** — it does **not** accept text natively. The open-vocabulary text entry point is added via GroundingDINO (the standard "Grounded SAM 2" pattern). This repo keeps the two models decoupled so either side can be swapped independently.

### Hardware Requirements

| Mode | Min GPU VRAM | Notes |
|------|-------------|-------|
| SAM2 Small (box prompt) | 4 GB | CPU also works, slower |
| SAM2 Large (box prompt) | 8 GB | Best mask quality |
| SAM2 + GroundingDINO (text prompt) | 8 GB | Both models loaded simultaneously |

CUDA 11.8+ recommended. CPU inference works but is significantly slower for long videos.

---

## Getting started

### Install

#### 1. Clone and create environment
```bash
git clone https://github.com/hassan-hfk/sam2-video-tracker.git
cd sam2-video-tracker
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

#### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** `ffmpeg` must be on your system PATH for video export.
> - Windows: https://ffmpeg.org/download.html
> - Linux: `sudo apt install ffmpeg`
> - Mac: `brew install ffmpeg`

#### 3. Download SAM2 checkpoint

Choose one and place it anywhere on your system — you'll set the path in Settings:

```bash
# Small — fast, 46M params (recommended for most use cases)
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt

# Base Plus — balanced
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt

# Large — best quality
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

Or download from the official repo: https://github.com/facebookresearch/sam2

#### 4. Download GroundingDINO checkpoint *(text-prompt mode only)*

```bash
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
```

### Run

```bash
python -m app.main
```

On first launch, go to **Settings** to set your SAM2 checkpoint path and (optionally) GroundingDINO checkpoint path.

---

## License

MIT — free to use, modify, and distribute.
