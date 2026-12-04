# YOLO Helmet Detection

Real-time safety helmet detection with a **danger zone alert**, built with a custom-trained YOLO11 model and OpenCV.

The app reads a webcam feed, detects people with and without helmets, and raises a blinking visual alarm when someone enters a configurable restricted area.

## Demo

<!-- Drag the recorded `_web.mp4` here when editing this file on GitHub -->

## Features

- **Helmet / no-helmet detection** with a YOLO11s model fine-tuned for 250 epochs on a construction-safety dataset.
- **Danger zone**: a configurable rectangle that turns into a blinking red alert when a person is inside it.
- **Fewer false positives**:
  - A confidence threshold for each class, with a stricter one for `helmet`.
  - Temporal smoothing: a helmet is confirmed only if it shows up in 7 of the last 10 frames.
- **Status overlay**: `CON CASCO` (helmet on) / `SIN CASCO` (no helmet) / `Sin persona` (nobody detected).
- **Built-in recording**: press `r` to record the annotated output. The video is converted to H.264 automatically so it plays in browsers.

## Model

| Item | Value |
|---|---|
| Base model | YOLO11s (Ultralytics) |
| Training | 250 epochs, 640 px input |
| Classes | `helmet`, `no-helmet`, `no-vest`, `person`, `vest` |
| Weights | `best_250.pt` (not included in this repository) |

> **Note:** The trained weights are not part of this repository because of their size.
> To run the app, train your own model with Ultralytics using the classes above, starting from `yolo11s.pt`.
> Then copy the resulting `best.pt` to the project root as `best_250.pt`, or point `MODEL_PATH` to it.

## Requirements

- Python 3.12
- A webcam
- Trained YOLO weights (see [Model](#model))
- *(Optional)* [FFmpeg](https://ffmpeg.org/) on your `PATH`, to convert recordings to web-friendly H.264

## Installation

```bash
git clone https://github.com/fernaca/yolo-helmet-detection.git
cd yolo-helmet-detection

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

| Key | Action |
|---|---|
| `r` | Start / stop recording (saved to `grabaciones/`) |
| `q` | Quit |

## Configuration

All settings are at the top of `main.py`:

| Setting | Default | Description |
|---|---|---|
| `MODEL_PATH` | `best_250.pt` | Model weights |
| `CAMERA_INDEX` | `0` | Webcam index |
| `CONF_GENERAL` | `0.50` | Minimum confidence for all classes |
| `CONF_HELMET` | `0.65` | Minimum confidence for `helmet` |
| `HELMET_WINDOW` / `HELMET_MIN_FRAMES` | `10` / `7` | Temporal smoothing for helmet confirmation |
| `danger_zone` | `x=0, y=0, 300×250` | Restricted area in pixels |

## How it works

1. Each frame is mirrored and passed to the YOLO model.
2. Detections are filtered by class-specific confidence thresholds.
3. A person is in the danger zone when the center of their bounding box falls inside the zone.
4. Helmet presence is smoothed over a sliding window of frames to avoid flickering.
5. The annotated frame (boxes, zone and status) is displayed and, optionally, recorded.

## Tech stack

Python · [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) · OpenCV · PyTorch · FFmpeg
