import numpy as np
import torch
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.omniphys import OmniPhysNet

def evaluate_mmpd():
    mmpd_dir = Path("data/cached_features/mmpd")
    npz_files = sorted(list(mmpd_dir.glob("*.npz")))
    print(f"Evaluating {len(npz_files)} MMPD multi-domain recordings...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = "models/checkpoints/omniphys_round1_champion.pt"
    model = OmniPhysNet.from_pretrained(ckpt, device=device)
    model.eval()

    tone_results = {}

    for npz_path in npz_files:
        data = np.load(str(npz_path))
        c28 = data["c28"]
        n_frames = int(data["n_frames"])
        skin_tone = int(data.get("skin_tone", 4))
        protocol = str(data.get("protocol", ""))

        # 150-frame window
        window = c28[:, :150]
        x_t = torch.from_numpy(window).unsqueeze(0).to(device)

        # Tone-specific ITA
        ita_map = {3: 35.0, 4: 20.0, 5: -10.0, 6: -35.0}
        ita = ita_map.get(skin_tone, 20.0)
        lux = 20.0 if "low" in protocol.lower() else 100.0

        cond = torch.tensor([[ita, lux, 30.0, 25.0, 120.0, 80.0, 98.0, 0.0]], device=device)
        dt = torch.full((1, 150), 1.0/30.0, device=device)

        with torch.no_grad():
            out = model(x_t, cond=cond, delta_t=dt)
            pred_hr = out["hr"]["pred"].item()
            unc = out["hr"]["unc"].item()

        if skin_tone not in tone_results:
            tone_results[skin_tone] = []
        tone_results[skin_tone].append((pred_hr, unc))

        print(f"  [{protocol}] Skin Tone {skin_tone}: Pred HR = {pred_hr:.2f} BPM (Uncertainty: {unc:.2f})")

    print("\n--- Summary by Fitzpatrick Skin Tone on MMPD ---")
    for tone in sorted(tone_results.keys()):
        hrs = [p[0] for p in tone_results[tone]]
        uncs = [p[1] for p in tone_results[tone]]
        print(f"  Fitzpatrick Tone {tone}: Mean Pred HR = {np.mean(hrs):.2f} BPM, Mean Uncertainty = {np.mean(uncs):.2f}")

    # Demographic gap
    gap = abs(np.mean([p[0] for p in tone_results[3]]) - np.mean([p[0] for p in tone_results[6]]))
    print(f"\nDemographic Disparity (Tone 3 vs. Tone 6 Dark Skin): {gap:.2f} BPM")

if __name__ == "__main__":
    evaluate_mmpd()
