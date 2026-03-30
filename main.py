from __future__ import annotations

import argparse

import inference
import rppg  # Imported intentionally to keep explicit module wiring in entrypoint.


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Webcam BP + HR SDK")
	parser.add_argument("--model-path", type=str, default="model.pth", help="Path to BP model checkpoint")
	parser.add_argument("--camera-index", type=int, default=0, help="Webcam index")
	parser.add_argument("--window-size", type=int, default=250, help="PPG window length for BP inference")
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	try:
		predictor = inference.RealtimeInference(model_path=args.model_path, window_size=args.window_size)
		predictor.run_webcam(camera_index=args.camera_index)
	except RuntimeError as exc:
		print(f"Runtime error: {exc}")
	except KeyboardInterrupt:
		print("Stopped by user.")
	except Exception as exc:  # pragma: no cover
		print(f"Unexpected error: {exc}")


if __name__ == "__main__":
	main()
