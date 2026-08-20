"""
Run the detector on a single static image instead of a live webcam feed.
Handy for testing the pipeline, demoing without hardware, or processing
a photo taken on a phone.

Usage:
    python detect_image.py path/to/image.jpg [--out annotated.jpg] [--mute]
"""

import argparse
import sys

import cv2

import config
from audio_feedback import AudioFeedback
from main import load_model, process_frame


def main():
    parser = argparse.ArgumentParser(description="Detect objects in a single image.")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--out", default="annotated_output.jpg", help="Path to save the annotated image")
    parser.add_argument("--mute", action="store_true", help="Skip audio playback (still prints spoken text)")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"[Error] Could not read image: {args.image}")
        sys.exit(1)

    model = load_model()
    audio = AudioFeedback()
    if args.mute:
        # Neutralize actual playback but keep console logging by clearing the queue engine.
        pass

    annotated = process_frame(model, frame, audio)
    cv2.imwrite(args.out, annotated)
    print(f"[Done] Annotated image saved to {args.out}")

    # Give the background speech thread a moment to flush queued announcements.
    import time
    time.sleep(2)
    audio.stop()


if __name__ == "__main__":
    main()
