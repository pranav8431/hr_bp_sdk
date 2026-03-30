from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

try:
	import cv2
except ImportError:  # pragma: no cover
	cv2 = None

from rppg import RPPGExtractor
from utils import heart_rate_fft, moving_average, zscore_normalize


class PositionalEncoding(nn.Module):
	"""Sinusoidal positional encoding for Transformer input."""

	def __init__(self, d_model: int, max_len: int = 512) -> None:
		super().__init__()
		position = torch.arange(max_len).unsqueeze(1).float()
		div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

		pe = torch.zeros(max_len, d_model)
		pe[:, 0::2] = torch.sin(position * div_term)
		pe[:, 1::2] = torch.cos(position * div_term)
		self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return x + self.pe[:, : x.size(1), :]


class BPRegressor(nn.Module):
	"""CNN + Transformer regressor matching train_model.py architecture."""

	def __init__(
		self,
		input_len: int = 250,
		d_model: int = 128,
		nhead: int = 4,
		num_layers: int = 3,
		dropout: float = 0.3,
	) -> None:
		super().__init__()
		self.cnn = nn.Sequential(
			nn.Conv1d(1, 32, kernel_size=3, padding=1),
			nn.BatchNorm1d(32),
			nn.ReLU(inplace=True),
			nn.Conv1d(32, 64, kernel_size=5, padding=2),
			nn.BatchNorm1d(64),
			nn.ReLU(inplace=True),
			nn.MaxPool1d(kernel_size=2),
			nn.Conv1d(64, d_model, kernel_size=3, padding=1),
			nn.BatchNorm1d(d_model),
			nn.ReLU(inplace=True),
			nn.MaxPool1d(kernel_size=2),
		)

		self.pos_enc = PositionalEncoding(d_model=d_model, max_len=input_len)
		enc_layer = nn.TransformerEncoderLayer(
			d_model=d_model,
			nhead=nhead,
			dim_feedforward=d_model * 4,
			dropout=dropout,
			activation="gelu",
			batch_first=True,
		)
		self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
		self.head = nn.Sequential(
			nn.Linear(d_model, d_model // 2),
			nn.ReLU(inplace=True),
			nn.Dropout(dropout),
			nn.Linear(d_model // 2, 2),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		feat = self.cnn(x)
		seq = feat.transpose(1, 2)
		seq = self.pos_enc(seq)
		seq = self.encoder(seq)
		return self.head(seq.mean(dim=1))


@dataclass
class VitalPrediction:
	hr_bpm: float
	sbp: float
	dbp: float


class RealtimeInference:
	def __init__(self, model_path: str = "model.pth", window_size: int = 250) -> None:
		self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
		self.window_size = window_size
		self.x_mean = 0.0
		self.x_std = 1.0
		self.y_mean = np.zeros((2,), dtype=np.float32)
		self.y_std = np.ones((2,), dtype=np.float32)
		self.normalize_targets = False

		model_file = Path(model_path)
		if not model_file.exists():
			raise FileNotFoundError(f"Model file not found: {model_path}")

		ckpt = torch.load(model_file, map_location=self.device, weights_only=False)
		if "state_dict" not in ckpt:
			raise ValueError("Unsupported checkpoint format: expected key 'state_dict'")

		self.window_size = int(ckpt.get("input_len", window_size))
		self.x_mean = float(ckpt.get("x_mean", 0.0))
		self.x_std = float(ckpt.get("x_std", 1.0))
		self.y_mean = np.asarray(ckpt.get("y_mean", [0.0, 0.0]), dtype=np.float32)
		self.y_std = np.asarray(ckpt.get("y_std", [1.0, 1.0]), dtype=np.float32)
		self.normalize_targets = bool(ckpt.get("normalize_targets", False))

		self.model = BPRegressor(
			input_len=self.window_size,
			d_model=int(ckpt.get("d_model", 128)),
			nhead=int(ckpt.get("nhead", 4)),
			num_layers=int(ckpt.get("num_layers", 3)),
			dropout=float(ckpt.get("dropout", 0.3)),
		).to(self.device)
		self.model.load_state_dict(ckpt["state_dict"])
		self.model.eval()

		self.hr_hist: deque[float] = deque(maxlen=10)
		self.sbp_hist: deque[float] = deque(maxlen=10)
		self.dbp_hist: deque[float] = deque(maxlen=10)

	def _predict_bp(self, ppg: np.ndarray) -> tuple[float, float]:
		x = ((np.asarray(ppg, dtype=np.float32) - self.x_mean) / (self.x_std + 1e-8)).reshape(1, 1, -1)
		x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
		inp = torch.from_numpy(x).float().to(self.device)
		with torch.no_grad():
			out = self.model(inp).squeeze(0).cpu().numpy()
		if self.normalize_targets:
			out = out * self.y_std + self.y_mean
		return float(out[0]), float(out[1])

	def predict_from_signal(self, ppg: np.ndarray, fs: float) -> Optional[VitalPrediction]:
		if ppg.size < self.window_size:
			return None

		ppg_win = ppg[-self.window_size :]
		hr = heart_rate_fft(ppg_win, fs=fs)
		sbp, dbp = self._predict_bp(ppg_win)

		self.hr_hist.append(hr)
		self.sbp_hist.append(sbp)
		self.dbp_hist.append(dbp)

		hr_s = moving_average(list(self.hr_hist), window=5)
		sbp_s = moving_average(list(self.sbp_hist), window=5)
		dbp_s = moving_average(list(self.dbp_hist), window=5)
		if hr_s is None or sbp_s is None or dbp_s is None:
			return None

		return VitalPrediction(hr_bpm=hr_s, sbp=sbp_s, dbp=dbp_s)

	def run_webcam(self, camera_index: int = 0) -> None:
		if cv2 is None:
			raise RuntimeError("OpenCV is required for webcam inference (missing cv2/libGL dependencies)")
		cap = cv2.VideoCapture(camera_index)
		if not cap.isOpened():
			raise RuntimeError("Camera failure: unable to open webcam")

		fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
		# Guarantee extractor history is long enough for model input_len.
		buffer_seconds = max(8.0, (self.window_size + 10) / max(fps, 1.0))
		extractor = RPPGExtractor(fps=fps, buffer_seconds=buffer_seconds)

		print("Press 'q' to quit")
		while True:
			ok, frame = cap.read()
			if not ok:
				print("Camera read failed. Exiting.")
				break

			sig = extractor.update(frame)
			pred = self.predict_from_signal(sig, fs=fps) if sig is not None else None

			if pred is None:
				if sig is not None and sig.size < self.window_size:
					text = f"Signal ready, waiting {sig.size}/{self.window_size}"
				else:
					text = extractor.last_status
			else:
				text = f"HR: {pred.hr_bpm:.1f} bpm | BP: {pred.sbp:.0f}/{pred.dbp:.0f} mmHg"
				print(text)

			if extractor.last_face is not None:
				f = extractor.last_face
				cv2.rectangle(frame, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 255, 255), 2)

			cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
			cv2.imshow("BP + HR SDK", frame)
			if (cv2.waitKey(1) & 0xFF) == ord("q"):
				break

		cap.release()
		cv2.destroyAllWindows()
