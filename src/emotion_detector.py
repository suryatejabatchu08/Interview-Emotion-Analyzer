"""
emotion_detector.py
====================
Core engine: detects face in each frame, runs DeepFace to get
7-class emotion probabilities, maps to interview signals.

No training required — DeepFace uses pretrained weights automatically.
"""

import cv2
import numpy as np
from deepface import DeepFace
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional


# ── Interview persona mapping ──────────────────────────────────────────────────
# Maps DeepFace's 7 emotions → interview-meaningful labels
EMOTION_TO_PERSONA = {
    "happy":     "Confident",
    "neutral":   "Composed",
    "sad":       "Disengaged",
    "angry":     "Stressed",
    "surprise":  "Engaged",
    "disgust":   "Negative",
    "fear":      "Anxious",
}

# Emotions that count as "positive/confident" for scoring
POSITIVE_EMOTIONS  = {"happy", "neutral", "surprise"}
# Emotions that count as stress spikes
STRESS_EMOTIONS    = {"fear", "angry", "disgust"}
# Emotions that count as disengagement
DISENGAGE_EMOTIONS = {"sad", "neutral"}


@dataclass
class FrameResult:
    """Result for a single video frame."""
    frame_idx:   int
    timestamp:   float             # seconds into video
    dominant:    str               # e.g. "happy"
    persona:     str               # e.g. "Confident"
    scores:      Dict[str, float]  # all 7 emotion probabilities
    face_found:  bool


@dataclass
class EmotionDetector:
    """
    Processes a video file frame by frame.

    Uses DeepFace (pretrained model, no training needed).
    Applies a rolling smoothing window to avoid single-frame noise.
    """

    smoothing_window: int = 5      # average over last N frames
    sample_every:     int = 15     # process 1 in every N frames (speed control)
    backend:          str = "opencv"
    model_name:       str = "Emotion"

    _history: deque = field(default_factory=lambda: deque(maxlen=5), init=False)

    def __post_init__(self):
        self._history = deque(maxlen=self.smoothing_window)

    def analyze_frame(self, frame: np.ndarray, frame_idx: int, fps: float) -> Optional[FrameResult]:
        """
        Run DeepFace on one BGR frame.
        Returns None if no face found.
        """
        try:
            result = DeepFace.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=True,
                detector_backend=self.backend,
                silent=True,
            )
            emotions = result[0]["emotion"]            # dict: emotion -> score 0-100
            dominant = result[0]["dominant_emotion"]

            # Normalise to 0-1
            total  = sum(emotions.values()) or 1.0
            scores = {k: v / total for k, v in emotions.items()}

            self._history.append(scores)

            # Smooth: average over window
            smoothed = {}
            for em in scores:
                smoothed[em] = float(np.mean([h[em] for h in self._history]))

            dominant_smoothed = max(smoothed, key=smoothed.get)

            return FrameResult(
                frame_idx  = frame_idx,
                timestamp  = frame_idx / fps,
                dominant   = dominant_smoothed,
                persona    = EMOTION_TO_PERSONA.get(dominant_smoothed, "Unknown"),
                scores     = smoothed,
                face_found = True,
            )

        except Exception:
            return FrameResult(
                frame_idx  = frame_idx,
                timestamp  = frame_idx / fps,
                dominant   = "neutral",
                persona    = "Composed",
                scores     = {e: 0.0 for e in EMOTION_TO_PERSONA},
                face_found = False,
            )

    def process_video(self, video_path: str, progress_cb=None) -> List[FrameResult]:
        """
        Process entire video. Returns list of FrameResult (one per sampled frame).

        Args:
            video_path:   path to .mp4 or webcam index (0)
            progress_cb:  optional callback(current, total) for progress bar
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        results = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % self.sample_every == 0:
                res = self.analyze_frame(frame, frame_idx, fps)
                if res:
                    results.append(res)
                if progress_cb:
                    progress_cb(frame_idx, total_frames)

            frame_idx += 1

        cap.release()
        return results
