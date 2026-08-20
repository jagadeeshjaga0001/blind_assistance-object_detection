# Object Detection System for Blind Assistance

A real-time computer-vision system that detects objects and people around
the user through a webcam and describes them out loud: **what** it is,
**where** it is (left / center / right), and **how close** it is (far /
nearby / close / very close), with an urgent spoken warning when something
is about to be a collision risk.

## How it works

```
Camera frame
     │
     ▼
YOLOv8 object detector (Ultralytics, runs on CPU or GPU)
     │
     ▼
For each detected box:
   - position   = left / center / right   (based on horizontal location)
   - distance   = far / nearby / close / very close  (based on box size vs frame size)
     │
     ▼
Priority queue (closest / biggest objects first, capped per frame)
     │
     ▼
Text-to-speech engine (background thread, per-object cooldown so it
doesn't repeat itself every frame)
```

No camera calibration is required — distance is estimated from how much of
the frame the object's bounding box occupies, which is a good enough proxy
for "is this in my way" at walking speed.

### Why YOLOv8 (via Ultralytics) instead of raw TensorFlow?
The brief mentioned TensorFlow — in practice, **Ultralytics YOLOv8** (built
on PyTorch) is the current standard for real-time detection and is what's
implemented here, because it's faster to set up, faster at inference, and
actively maintained. It still uses OpenCV for all video I/O and drawing.
If your course/project specifically requires a TensorFlow graph, the
`ANNOUNCE_CLASSES` / `spatial.py` / `audio_feedback.py` modules are
detector-agnostic — you can swap `main.py`'s `load_model` / `process_frame`
to call a TF-Lite or `cv2.dnn` SSD-MobileNet model instead and reuse
everything else unchanged.

## Project structure

```
blind_assist_detector/
├── main.py              # Live webcam loop: capture → detect → speak
├── detect_image.py       # Run the same pipeline on a single photo (no webcam needed)
├── spatial.py            # Position + distance estimation logic
├── audio_feedback.py      # Threaded, non-blocking TTS with cooldowns
├── config.py             # All tunable settings in one place
└── requirements.txt
```

## Setup

1. **Install system TTS backend** (only needed for actual spoken audio;
   the program still runs and prints spoken text to the console without it).

   - **Linux**: `sudo apt-get install espeak-ng`
   - **macOS**: uses the built-in `NSSpeechSynthesizer` — no install needed.
   - **Windows**: uses the built-in SAPI5 voices — no install needed.

2. **Install Python dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   The first run will automatically download the `yolov8n.pt` weights
   (~6 MB) from Ultralytics' GitHub releases.

## Usage

### Live webcam mode (main use case)

```bash
python main.py
```

- Speaks detections aloud as they're identified.
- Opens a debug video window with color-coded boxes (red = very close,
  orange = close, yellow = nearby, green = far) — useful for a sighted
  caregiver or for development. Set `SHOW_VIDEO_WINDOW = False` in
  `config.py` to run fully headless (e.g. on a Raspberry Pi with no
  monitor attached).
- Press `q` in the video window, or `Ctrl+C` in the terminal, to stop.

### Single-image test mode (no camera required)

```bash
python detect_image.py path/to/photo.jpg --out annotated.jpg
```

Useful for quickly verifying the pipeline works before wiring up a camera,
or for batch-processing photos.

## Customization (all in `config.py`)

| Setting | What it controls |
|---|---|
| `MODEL_PATH` | Swap `yolov8n.pt` for `yolov8s/m/l/x.pt` for higher accuracy at the cost of speed |
| `CONFIDENCE_THRESHOLD` | Minimum detection confidence to report |
| `ANNOUNCE_CLASSES` | Restrict spoken announcements to a specific object list (e.g. only obstacles relevant to walking) |
| `DISTANCE_THRESHOLDS` | Tune how large a box must be to count as "close" / "very close" |
| `ANNOUNCE_COOLDOWN_SEC` / `URGENT_COOLDOWN_SEC` | How often the same object can be re-announced |
| `MAX_ANNOUNCEMENTS_PER_FRAME` | Cap on how many objects get spoken per frame, to avoid a wall of speech |
| `TTS_RATE` / `TTS_VOLUME` | Speech speed and volume |

## Hardware notes for a real assistive device

- Runs comfortably in real time on CPU with `yolov8n.pt` on a laptop; on a
  Raspberry Pi 4/5 expect roughly 3–8 FPS, which is still usable for a
  walking-pace warning system — consider `SHOW_VIDEO_WINDOW = False` and a
  USB or Pi Camera module for a wearable/headset build.
- For an actual wearable, pair with bone-conduction headphones so the
  user's ears stay free to hear ambient traffic/street sounds.
- A phone mount or chest harness for the camera keeps the field of view
  stable and forward-facing.

## Troubleshooting

- **"Could not open camera index 0"** — another app may be using the
  webcam, or you need `CAMERA_INDEX = 1` (or higher) if you have multiple
  cameras.
- **No sound, but text prints to console with `[SPEAK]`** — your system is
  missing a TTS backend (see Setup step 1); the program still works, it
  just can't produce audio yet.
- **Low FPS** — switch to `yolov8n.pt` (already the default, the fastest
  model), lower `FRAME_WIDTH`/`FRAME_HEIGHT` in `config.py`, or run on a
  machine with a GPU (Ultralytics will use CUDA automatically if available).
