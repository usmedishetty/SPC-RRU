# Visual & Plot Guidelines (Design)
## FaceVitals — Pipeline Overlays & Publication Figures

---

## 1. OpenCV Pipeline Overlay Palette (`scripts/generate_showcase_visuals.py`)

| Region / Overlay | BGR / RGB Semantics | Purpose |
| :--- | :--- | :--- |
| Locked Face Box | Cyan | Primary tracked subject bounding box |
| Forehead Zones (Left / Center / Right) | Green | Supraorbital vascular ROI crops |
| Glabella | Gold / Amber | Central upper-face reference crop |
| Periocular (Left / Right) | Pink / Magenta | Upper-cheek / periorbital capillary beds |
| Lower Cheeks (Left / Right) | Blue (`0.00` weight when masked) | Lower-face vascular ROI crops |

---

## 2. Scientific Publication Figures (`docs/assets/`)

- All benchmark bar plots, Bland-Altman plots, and BVP waveform/PSD figures use a white (`#FFFFFF`) background canvas with tabular numerals and high-contrast legends suitable for IEEE two-column technical reports (`report/IEEE_SPC_2027_Technical_Report_Round1.pdf`).
- UBFC privacy-restricted subjects (`subject21` and `subject27`) are never rendered in documentation figures, videos, or exported artifacts.
