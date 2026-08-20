
CAMERA_INDEX = 0         
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FLIP_FRAME = False      
MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.45
IOU_THRESHOLD = 0.45

ANNOUNCE_CLASSES = None

LEFT_ZONE_RATIO = 0.35    
RIGHT_ZONE_RATIO = 0.65   


DISTANCE_THRESHOLDS = {
    "very close": 0.35,   # bbox covers >= 35% of the frame
    "close": 0.15,        # bbox covers >= 15% of the frame
    "nearby": 0.05,       # bbox covers >= 5% of the frame
}

TTS_RATE = 175              # words per minute
TTS_VOLUME = 1.0            # 0.0 - 1.0
ANNOUNCE_COOLDOWN_SEC = 4.0  # min seconds before re-announcing the same object/zone
URGENT_DISTANCE = "very close"  # distance category that triggers an immediate warning
URGENT_COOLDOWN_SEC = 1.5   # shorter cooldown for urgent collision warnings
MAX_ANNOUNCEMENTS_PER_FRAME = 3  # avoid overwhelming the user with a wall of speech

# ---------------------------------------------------------------------------
# Display settings (for a sighted caregiver / debugging monitor)
# ---------------------------------------------------------------------------
SHOW_VIDEO_WINDOW = True
DRAW_ZONES = True
WINDOW_NAME = "Blind Assistance - Object Detection"
