from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from inference import RealtimeInference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use Camera BP + HR SDK for prediction")
    parser.add_argument("--model-path", type=str, default="model.pth", help="Path to model checkpoint")
    parser.add_argument("--window-size", type=int, default=250, help="Fallback window length")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index for live mode")
    parser.add_argument(
        "--ppg-npy",
        type=str,
        default=None,
        help="Optional .npy file containing 1D rPPG/PPG signal; if set, runs file mode",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=30.0,
        help="Sampling rate (Hz) for --ppg-npy mode",
    )
    return parser.parse_args()


def predict_from_file(predictor: RealtimeInference, ppg_path: str, fs: float) -> None:
    signal_file = Path(ppg_path)
    if not signal_file.exists():
        raise FileNotFoundError(f"Signal file not found: {signal_file}")

    signal = np.asarray(np.load(signal_file), dtype=np.float32).reshape(-1)
    pred = predictor.predict_from_signal(signal, fs=fs)
    if pred is None:
        needed = predictor.window_size
        raise ValueError(
            f"Not enough signal samples for prediction. Need at least {needed}, got {signal.size}."
        )

    print(f"HR: {pred.hr_bpm:.1f} bpm")
    print(f"BP: {pred.sbp:.0f}/{pred.dbp:.0f} mmHg")


def main() -> None:
    args = parse_args()
    predictor = RealtimeInference(model_path=args.model_path, window_size=args.window_size)

    if args.ppg_npy:
        predict_from_file(predictor, ppg_path=args.ppg_npy, fs=args.fs)
        return

    predictor.run_webcam(camera_index=args.camera_index)


if __name__ == "__main__":
    main()
