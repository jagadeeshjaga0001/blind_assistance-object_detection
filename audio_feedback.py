
import queue
import threading
import time

import pyttsx3

import config


class AudioFeedback:
    def __init__(self):
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._last_announced: dict[str, float] = {}
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._engine_ready = threading.Event()
        self._thread.start()
        # Give the engine a moment to initialize before the caller proceeds.
        self._engine_ready.wait(timeout=5)

    def _run(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", config.TTS_RATE)
            engine.setProperty("volume", config.TTS_VOLUME)
        except Exception as exc:  # pragma: no cover - depends on host audio setup
            print(f"[AudioFeedback] Could not initialize TTS engine: {exc}")
            print("[AudioFeedback] Falling back to console-only announcements.")
            engine = None
        finally:
            self._engine_ready.set()

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            print(f"[SPEAK] {text}")
            if engine is not None:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as exc:  # pragma: no cover
                    print(f"[AudioFeedback] TTS playback error: {exc}")

    def _should_announce(self, key: str, cooldown: float) -> bool:
        now = time.time()
        last = self._last_announced.get(key, 0.0)
        if now - last >= cooldown:
            self._last_announced[key] = now
            return True
        return False

    def announce(self, detection: dict, sentence: str):
        
        key = f"{detection['label']}:{detection['position']}"
        is_urgent = detection["distance"] == config.URGENT_DISTANCE
        cooldown = config.URGENT_COOLDOWN_SEC if is_urgent else config.ANNOUNCE_COOLDOWN_SEC

        if self._should_announce(key, cooldown):
            self._queue.put(sentence)

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=2)
