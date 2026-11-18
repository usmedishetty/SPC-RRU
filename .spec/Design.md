# OpenDesign Interface Contract (Design)
## FaceVitals-SPC v2.0 — Clinical Telemetry & Live Judge Console

**Project Slug:** `facevitals-spc-v2`  
**Memory URI:** `viking://projects/facevitals-spc-v2/spec/design`  
**Design System:** SYZYGY OpenDesign Dark Obsidian + Medical Telemetry Extension  

---

## 1. Color Token Specification

### 1.1 Base Obsidian Palette (SYZYGY Standard)
| Token Name | Hex / RGBA Value | Semantic Usage |
| :--- | :--- | :--- |
| `--bg-primary` | `#090D16` | Deep Space Obsidian application canvas |
| `--bg-surface` | `#0F172A` | Slate 900 telemetry cards, chart panels, video frame container |
| `--bg-surface-hover` | `#1E293B` | Slate 800 interactive row hover, active control state |
| `--accent-primary` | `#6366F1` | Indigo 500 primary actions, active round indicator, BVP curve |
| `--accent-glow` | `rgba(99, 102, 241, 0.25)` | Focus rings and locked target ROI highlight glow |
| `--text-primary` | `#F8FAFC` | Slate 50 primary numeric vital readouts and headings |
| `--text-muted` | `#94A3B8` | Slate 400 axis labels, units, metadata timestamps |
| `--border-subtle` | `rgba(255, 255, 255, 0.08)` | Hairline panel dividers (1px solid) |
| `--border-active` | `rgba(99, 102, 241, 0.35)` | Selected ROI zone or active constraint pill border |

### 1.2 Clinical Signal & Router Status Tokens
| Token Name | Hex Value | Semantic Mapping |
| :--- | :--- | :--- |
| `--status-deep` | `#10B981` | Emerald 500 — `DEEP` mode nominal, high SQI, locked target |
| `--status-blend` | `#F59E0B` | Amber 500 — `BLEND` mode inverse-variance deep+classical fusion |
| `--status-fallback` | `#F97316` | Orange 500 — `FALLBACK` mode deterministic classical harmonic estimator |
| `--status-abstain` | `#EF4444` | Red 500 — `ABSTAIN` / fault state (`NaN` vitals, bystander alert, occlusion) |
| `--vital-hr` | `#F43F5E` | Rose 500 — Heart Rate waveform and BPM trace |
| `--vital-spo2` | `#38BDF8` | Sky 400 — SpO₂ trace and Kubelka–Munk plausibility band |
| `--vital-bp` | `#A78BFA` | Violet 400 — SBP/DBP envelope and Windkessel compliance gauge |

---

## 2. Typography Hierarchy

| Role | Font Family | Weight | Size / Line-Height | Numeric Styling |
| :--- | :--- | :---: | :---: | :--- |
| **App Header / Section Title** | `Outfit`, sans-serif | 700 | `24px / 32px` | Standard |
| **Card Heading** | `Outfit`, sans-serif | 600 | `16px / 24px` | Standard |
| **Primary Vital Readout (HR/SpO₂/BP)** | `JetBrains Mono`, monospace | 500 | `40px / 48px` | `font-variant-numeric: tabular-nums` |
| **Uncertainty Band ($\pm 1.96\sigma_{\text{CRLB}}$)** | `JetBrains Mono`, monospace | 500 | `14px / 20px` | `tabular-nums` |
| **Body & Diagnostic Copy** | `Inter`, sans-serif | 400–500 | `14px / 20px` | Standard |
| **Telemetry / Latency / FPS Badges** | `JetBrains Mono`, monospace | 500 | `12px / 16px` | `tabular-nums` |

---

## 3. Spatial Layout Grid (8px Base Unit)

All paddings, margins, and gaps strictly obey multiples of `8px` (`8px`, `16px`, `24px`, `32px`, `48px`, `64px`):

* **Top Telemetry Header (`56px` height, `16px` horizontal padding):** Displays Active Round (`R1`/`R2`/`R3`), Router Mode Pill (`DEEP`/`BLEND`/`FALLBACK`/`ABSTAIN`), Measured RPi 5 Frame Latency (`ms`), Effective FPS, Scene Lux (`lux`), and Detected Fitzpatrick/ITA badge.
* **Primary Two-Column Workspace (`16px` gutter, `24px` outer padding):**
  - **Left Column (55% width):** Live / Playback Video Viewport with real-time vector overlays:
    1. Locked Target Bounding Box (`--status-deep`) + Bystander Rejection Boxes (`--status-abstain` dashed, labeled `REJECTED`).
    2. Six Anatomical ROI Polygons colored dynamically by attention weight $\tilde{\alpha}_m(t)$ (masked lower-face zones visibly hatched and zeroed when C7 triggers).
  - **Right Column (45% width):** Three stacked Vital Cards (`HR`, `SpO₂`, `BP`) showing large tabular numeric readouts, CRLB-floored $\pm 95\%$ confidence interval bars, and active constraint indicators (`C1`–`C7`).
* **Bottom Oscilloscope Strip (`200px` height):** Synchronized rolling 10-second vector plot of reconstructed BVP $\hat{p}(t)$, PSD frequency peak ($0.65\text{–}3.0\text{ Hz}$), and reference oximeter overlay (when ground truth is present).

---

## 4. Motion Physics & Real-Time Rendering Contract

* **Motion Division Spring Standard:** All state transitions (router badge shifts, ROI occlusion hatch toggles, card focus states) use spring physics with `stiffness: 350, damping: 28`.
* **Micro-Interactions:** `150ms` immediate visual confirmation for target re-lock, recording export, and constraint filter toggles.
* **Edge Rendering Constraint:** On Raspberry Pi 5 standalone demos, UI redraws are decoupled onto an asynchronous thread capped at $15\text{ Hz}$ so display rendering never interferes with the $\le 20.0\text{ ms}$ real-time physiological inference loop.

---

## 5. Publication & Report Figure Standard (Pure White Canvas)

For the IEEE SPC 2027 Technical Report and ICASSP 2027 Finalist Presentation Deck, all scientific figures (Bland–Altman plots, Fitzpatrick-stratified bar charts, C1–C7 degradation curves, ablation tables, and architecture diagrams) strictly switch to a **Pure White Canvas (`#FFFFFF`)** with high-contrast vector typography (SciencePlots / IEEE Transactions double-column styling) and zero rasterized text artifacts.

