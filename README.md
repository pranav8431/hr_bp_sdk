# Camera BP + HR SDK

This SDK predicts heart rate (HR) and blood pressure (SBP/DBP) from a webcam feed.

## Contents

- `predict_bp_hr.py` - recommended entrypoint (webcam + optional `.npy` signal mode)
- `main.py` - minimal webcam entrypoint
- `inference.py` - realtime BP/HR inference loop
- `rppg.py` - webcam ROI extraction + POS rPPG signal extraction
- `utils.py` - signal processing helpers
- `model.pth` - pretrained BP model checkpoint
- `requirements.txt` - Python dependencies

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python predict_bp_hr.py --model-path model.pth --camera-index 0
```

Press `q` to quit.

Alternative entrypoint:

```bash
python main.py --model-path model.pth --camera-index 0
```

Predict from a saved 1D signal (`.npy`):

```bash
python predict_bp_hr.py --model-path model.pth --ppg-npy path/to/signal.npy --fs 30
```

## On-Screen Status

Common status text in the webcam window:

- `No face detected`: detector did not find a face in current frame.
- `Using center fallback ROI`: temporary fallback ROI is being used.
- `Collecting signal X/Y`: enough face pixels found, collecting RGB history.
- `Signal ready, waiting X/Y`: rPPG available, waiting to reach model input length.
- `HR: ... | BP: ...`: active prediction output.

## Troubleshooting

- No predictions appear:
	- Keep face centered and steady for 10-20 seconds.
	- Ensure front lighting is stable (avoid strong side/back light).
	- Wait until `Signal ready, waiting ...` reaches the model input length.
- Window closes with file mode error:
	- `--ppg-npy` must point to a real `.npy` file path.
- Face detection is unstable:
	- Install/verify `mediapipe` in the active virtual environment.
	- Increase camera resolution/FPS if available.
- Qt font warnings in terminal:
	- These are typically non-fatal OpenCV/Qt warnings and do not prevent prediction.

## Notes

- Uses MediaPipe for face detection when installed.
- Falls back to OpenCV Haar face detector if MediaPipe is unavailable.
- For best results, use stable lighting and keep the face steady.
