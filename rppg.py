# This file is part of a modular SDK for webcam-based BP and HR prediction
# Follow clean architecture and reusable components
# You are an expert in computer vision and signal processing. Implement rPPG extraction from webcam video.
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
	import cv2
except ImportError:  # pragma: no cover
	cv2 = None

from utils import bandpass_filter, zscore_normalize

try:
	import mediapipe as mp
except ImportError:  # pragma: no cover
	mp = None


@dataclass
class FaceROI:
	x: int
	y: int
	w: int
	h: int


class FaceDetector:
	"""Face detector with MediaPipe primary and Haar cascade fallback."""

	def __init__(self, min_conf: float = 0.5) -> None:
		if cv2 is None:
			raise RuntimeError("OpenCV is required for webcam inference (missing cv2/libGL dependencies)")
		self._mp_detector = None
		if mp is not None and hasattr(mp, "solutions"):
			self._mp_detector = mp.solutions.face_detection.FaceDetection(
				model_selection=0,
				min_detection_confidence=min_conf,
			)
		self._haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
		self._last_face: Optional[FaceROI] = None
		self._misses = 0
		self._max_track_misses = 12

	def _remember(self, face: FaceROI) -> FaceROI:
		self._last_face = face
		self._misses = 0
		return face

	def detect(self, frame_bgr: np.ndarray) -> Optional[FaceROI]:
		h, w = frame_bgr.shape[:2]

		if self._mp_detector is not None:
			rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
			res = self._mp_detector.process(rgb)
			if res.detections:
				rel = res.detections[0].location_data.relative_bounding_box
				x = max(0, int(rel.xmin * w))
				y = max(0, int(rel.ymin * h))
				bw = max(1, int(rel.width * w))
				bh = max(1, int(rel.height * h))
				return self._remember(FaceROI(x=x, y=y, w=min(bw, w - x), h=min(bh, h - y)))

		gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
		faces = self._haar.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(60, 60))
		if len(faces) > 0:
			x, y, bw, bh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
			return self._remember(FaceROI(x=int(x), y=int(y), w=int(bw), h=int(bh)))

		if self._last_face is not None and self._misses < self._max_track_misses:
			self._misses += 1
			return self._last_face
		return None


def get_face_roi(frame_bgr: np.ndarray, detector: FaceDetector) -> tuple[Optional[np.ndarray], Optional[FaceROI]]:
	"""Extract upper-face ROI (forehead-biased) from detected face."""
	face = detector.detect(frame_bgr)
	if face is None:
		return None, None

	x, y, w, h = face.x, face.y, face.w, face.h
	# Forehead/upper-cheek region, avoiding chin and background.
	y1 = y + int(0.15 * h)
	y2 = y + int(0.50 * h)
	x1 = x + int(0.15 * w)
	x2 = x + int(0.85 * w)

	roi = frame_bgr[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
	return (roi if roi.size > 0 else None), face


def _pos_method(rgb_signal: np.ndarray, fs: float, win_sec: float = 1.6) -> np.ndarray:
	"""POS rPPG extraction from RGB temporal trace."""
	x = np.asarray(rgb_signal, dtype=np.float32)
	if x.ndim != 2 or x.shape[1] != 3:
		raise ValueError("Expected RGB signal shape (T, 3)")

	# Normalize each color channel over time (POS expects a T x 3 trace).
	mu = np.mean(x, axis=0, keepdims=True)
	std = np.std(x, axis=0, keepdims=True)
	x = (x - mu) / (std + 1e-8)

	n = x.shape[0]
	wlen = max(2, int(fs * win_sec))
	out = np.zeros(n, dtype=np.float32)

	proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]], dtype=np.float32)
	for t in range(0, n - wlen + 1):
		c = x[t : t + wlen].T
		c = c / (np.mean(c, axis=1, keepdims=True) + 1e-8)
		s = proj @ c
		alpha = (np.std(s[0]) + 1e-8) / (np.std(s[1]) + 1e-8)
		p = s[0] + alpha * s[1]
		p = p - np.mean(p)
		out[t : t + wlen] += p.astype(np.float32)

	out = zscore_normalize(out).reshape(-1)
	out = bandpass_filter(out, fs=fs, low_hz=0.7, high_hz=4.0, order=3).reshape(-1)
	return zscore_normalize(out).reshape(-1)


class RPPGExtractor:
	"""Real-time rPPG extractor from webcam frames."""

	def __init__(self, fps: float = 30.0, buffer_seconds: float = 8.0) -> None:
		if cv2 is None:
			raise RuntimeError("OpenCV is required for webcam inference (missing cv2/libGL dependencies)")
		self.fps = fps
		self.max_len = max(32, int(buffer_seconds * fps))
		self.detector = FaceDetector()
		self.rgb_buffer: deque[np.ndarray] = deque(maxlen=self.max_len)
		self.min_samples = max(32, self.max_len // 2)
		self.last_status = "No face detected"
		self.last_face: Optional[FaceROI] = None

	def _center_fallback_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
		h, w = frame_bgr.shape[:2]
		x1 = int(0.30 * w)
		x2 = int(0.70 * w)
		y1 = int(0.20 * h)
		y2 = int(0.65 * h)
		return frame_bgr[y1:y2, x1:x2]

	def update(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
		roi, face = get_face_roi(frame_bgr, self.detector)
		self.last_face = face
		if roi is None:
			# Best-effort fallback to keep the pipeline running when detector flickers.
			roi = self._center_fallback_roi(frame_bgr)
			if roi.size == 0:
				self.last_status = "No face detected"
				return None
			self.last_status = "Using center fallback ROI"
		else:
			self.last_status = "Face detected"

		rgb_mean = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32).mean(axis=(0, 1))
		self.rgb_buffer.append(rgb_mean)

		if len(self.rgb_buffer) < max(32, self.max_len // 2):
			self.last_status = f"Collecting signal {len(self.rgb_buffer)}/{self.min_samples}"
			return None

		rgb_signal = np.stack(self.rgb_buffer, axis=0)
		self.last_status = "Signal ready"
		try:
			return _pos_method(rgb_signal, fs=self.fps)
		except Exception as exc:
			# Keep app running instead of terminating the webcam loop on extractor failures.
			self.last_status = f"Signal error: {exc}"
			return None


def extract_rppg_signal(cap, max_frames: int = 0) -> np.ndarray:
	"""Extract one rPPG signal from a capture stream."""
	if cv2 is None:
		raise RuntimeError("OpenCV is required for webcam inference (missing cv2/libGL dependencies)")
	fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
	extractor = RPPGExtractor(fps=fps, buffer_seconds=8.0)
	frames = 0
	signal = None

	while True:
		ok, frame = cap.read()
		if not ok:
			break
		frames += 1
		signal = extractor.update(frame)
		if max_frames > 0 and frames >= max_frames:
			break

	if signal is None:
		return np.array([], dtype=np.float32)
	return signal.astype(np.float32)
