import sys
from pathlib import Path
import cv2
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.face_tracker import FacialROITracker
from src.classical.rppg_pos import POSAlgorithm
from src.classical.harmonic_estimator import HarmonicCombEstimator

def main():
    video_path = Path('data/organizer_dataset/raw_test/S_N1_Resting.mov')
    if not video_path.exists():
        print("Video not found:", video_path)
        return

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = FacialROITracker(yunet_model_path='models/pretrained/face_detection_yunet_2023mar.onnx')

    signals = []
    # Read 450 frames (~15 seconds)
    for _ in range(450):
        ret, frame = cap.read()
        if not ret:
            break
        res = tracker.track_and_extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        signals.append(res['mean_rgb']['forehead'])
    cap.release()

    signals = np.array(signals)
    print(f"Extracted forehead signals shape: {signals.shape}, fps: {fps:.1f}")

    pos = POSAlgorithm(fps=fps)
    bvp = pos.extract_bvp(signals)

    comb = HarmonicCombEstimator(fps=fps)
    est = comb.estimate_hr(bvp)

    gt_pr = 104.0
    pred_hr = est['hr_bpm']
    error = abs(pred_hr - gt_pr)

    print("=== CLINICAL PATIENT EVALUATION (S_N1_Resting) ===")
    print(f"Ground Truth Pulse Rate (Hospital Monitor): {gt_pr:.1f} BPM")
    print(f"Estimated Heart Rate (POS + Harmonic Comb):  {pred_hr:.2f} BPM")
    print(f"Estimation Absolute Error:                   {error:.2f} BPM")
    print(f"In-Band Spectral SNR:                        {est['snr_db']:.2f} dB")
    print(f"Confidence Score:                            {est['confidence']:.2f}")

if __name__ == '__main__':
    main()
