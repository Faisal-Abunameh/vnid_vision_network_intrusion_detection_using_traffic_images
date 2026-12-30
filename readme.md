# Visual Network Intrusion Detection Using Traffic Images (VNID)

> **Department of Computer Engineering — German Jordanian University (GJU)**
> **Course:** Computer Vision (`CE7505`) — First Semester 2026/2027
> **Instructor:** Dr. Mahmoud Al-Sarayreh

| Student Name              |  University ID  | Email                      |
| :------------------------ | :-------------: | :------------------------- |
| **Osama Al-Rousan** | `20258518003` | `o.alrousan1@gju.edu.jo` |
| **Faisal Abunameh** | `20258518001` | `F.Abunameh1@gju.edu.jo` |
| **Zain Alzoubi**    | `20268518011` | `Z.Alzoubi@gju.edu.jo`   |

---

## 1. Project Summary — What It Is & Why

Modern malware increasingly conceals command-and-control (C2) beacons and payload transfers inside encrypted transport streams, degrading traditional signature-based Deep Packet Inspection (DPI). **VNID** reformulates network intrusion detection as a **2D computer vision** problem on raw network traffic (**USTC-TFC2016**, `20` classes: `10` Benign + `10` Malware, `40,000` deduplicated sessions):

1. Raw PCAP packets are grouped into **bidirectional 5-tuple sessions**, stripped of L2 headers (Ethernet/VLAN/SLL MACs) and zero-masked on L3 IPv4/IPv6 addresses and checksums.
2. Each sanitized session byte stream is truncated or zero-padded to **`4,096` bytes** and reshaped row-major into a **`64×64` 1-channel `uint8` grayscale image** (`row r` = bytes `[64r, 64r + 63]`).
3. Spatial texture descriptors (**GLCM**), local contrast enhancement (**CLAHE**), a custom lightweight 2D CNN (**`TrafficConvNet-3L`**), and a **1-channel stem-adapted `ResNet-18` with `layer4` Grad-CAM** capture protocol handshakes, entropy transitions, and payload textures directly from raw bytes — without relying on memorized IP/MAC shortcuts.

### Literature Gaps Directly Driving Our Engineering Decisions

From our systematic review of 60 HTTP-200 verified papers in [`CE7505_Project1_Visual_NID_Plan_and_60_Verified_Papers.pdf`](CE7505_Project1_Visual_NID_Plan_and_60_Verified_Papers.pdf), four recurring pitfalls shaped every component of this repository:

|      #      | Literature Gap                                                                                                                 | VNID Engineering Mitigation                                                                                                                                                           |
| :---------: | :----------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **1** | **IP/MAC Shortcut Learning** (>40% of reviewed papers leave L2/L3 headers intact, inflating accuracy via static lab IPs) | Full L2 stripping + L3 IPv4 (`bytes 10–19`) & IPv6 (`bytes 8–39`) zero-masking **before** image encoding, plus SHA-256 deduplication (`0` cross-split hash overlap).    |
| **2** | **Class Imbalance Masking Rare Attacks** (raw accuracy hides low recall on minority malware families)                    | Deterministic `2,000` unique sessions/class balancing (`40,000` total) + mandatory NIDS evaluation: Balanced Accuracy, Macro-F1, MCC, Overall FPR, PR-AUC, and TPR@0.1% FPR.      |
| **3** | **3-Channel `224×224` Upsampling Compute Bloat** (triplicating grayscale bytes to RGB wastes ~12× compute)           | Native **1-channel `64×64`** tensors across both `TrafficConvNet-3L` (`0.36M–0.62M` params) and stem-adapted `ResNet-18` (`3×3, s=1` conv1, `Identity` maxpool). |
| **4** | **Protocol-Corrupting Augmentations** (horizontal/vertical flips reverse big-endian fields and put FIN before SYN)       | Natural-image geometric flips and 90° rotations are **explicitly disabled** across all training pipelines to preserve chronological packet order and byte endianness.          |

---

## 2. End-to-End Architecture

```mermaid
flowchart LR
    PCAP["USTC-TFC2016 PCAPs<br/>20 Classes: 10 Benign + 10 Malware"] --> CV1["CV Technique 1<br/>L2/L3 Sanitization + 64x64 Encoding<br/>CLAHE (clip=2.0, 8x8) + GLCM"]
    CV1 --> SPLIT["SHA-256 Deduplicated Split<br/>40,000 Unique Sessions (0 Overlap)<br/>Train 28k / Val 6k / Test 6k (70/15/15)"]
    SPLIT --> CV2["CV Technique 2: TrafficConvNet-3L<br/>0.36M ReLU & 0.62M GELU (from scratch)<br/>3-Stage Feature Maps + 256-d Embeddings"]
    SPLIT --> CV3["CV Technique 3: 1-Ch ResNet-18<br/>3x3 s=1 Stem + Identity MaxPool<br/>layer4 (8x8) Grad-CAM Byte Localization"]
    CV2 --> EVAL["Unified NIDS Evaluation<br/>Acc, Macro-F1, FPR, TPR@0.1% FPR<br/>ECE, Latency, Throughput, Explainability"]
    CV3 --> EVAL
```

**Deep-Dive Technique Reports:**

- **CV Technique 1** — [Spatial Byte-to-Image Encoding, Header Sanitization, CLAHE &amp; GLCM](spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/readme.md)
- **CV Technique 2** — [Custom Lightweight 3-Layer 2D CNN (`TrafficConvNet-3L`) &amp; 3-Stage Feature Maps](custom_lightweight_3_layer_2D_trafficConvnet-3L/readme.md)
- **CV Technique 3** — [1-Channel Stem-Adapted `ResNet-18` &amp; Grad-CAM Byte-Offset Localization](structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/readme.md)

---

## 3. Course & Plan Alignment Matrix

Direct references: [`CE7505 Course Project.pdf`](<CE7505%20Course%20Project.pdf>) | [`CE7505_Project1_Visual_NID_Plan_and_60_Verified_Papers.pdf`](CE7505_Project1_Visual_NID_Plan_and_60_Verified_Papers.pdf)

| Requirement / Target                                                              | Source             | Implemented & Verified Status                                                                                                                                                                                                                                                                                                                                                                                                                     |
| :-------------------------------------------------------------------------------- | :----------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **≥ 3 substantial CV techniques** (no off-the-shelf pretrained model only) | Course Project PDF | **Met** — (1) Header sanitization + `64×64` encoding + CLAHE + GLCM; (2) Custom `TrafficConvNet-3L` from scratch + 3-stage feature-map diagnostics; (3) Structural 1-ch stem-adapted `ResNet-18` + `layer4` Grad-CAM byte-offset localization.                                                                                                                                                                                    |
| **Identical leakage-free 70/15/15 splits** across all models                | Course Project PDF | **Met** — `28,000 / 6,000 / 6,000` stratified splits (`seed=42`) with `0` SHA-256 overlap (`train∩val=0`, `train∩test=0`, `val∩test=0`), verified in [`split_summary.json`](custom_lightweight_3_layer_2D_trafficConvnet-3L/outputs/splits/split_summary.json).                                                                                                                                                            |
| **Controlled ablations & full NIDS evaluation**                             | Course Project PDF | **Met** — 9 runs across 3 architectures × (`Multiclass CLAHE`, `Multiclass Sanitized`, `Binary CLAHE`) with confusion matrices, ROC/PR curves, TPR@1%/0.1% FPR, ECE/Brier, and explainability artifacts.                                                                                                                                                                                                                            |
| **Accuracy ≥ 98.2% & Macro-F1 ≥ 0.96**                                    | Project Plan PDF   | **Substantially Met (Honest Audit)** — `ResNet-18` achieves **`0.9815` Macro-F1** (exceeding `0.96`) and **`98.15%`** 20-class accuracy (`0.05 pp` below `98.2%` under strict header sanitization), and **`100.00%`** (`1.0000` Macro-F1) on Binary CLAHE.                                                                                                                                               |
| **Inference Latency < 3.2 ms/img** (RTX 3050 Ti)                            | Project Plan PDF   | **Met on Lightweight CNN / Tradeoff on ResNet-18** — `TrafficConvNet-3L` achieves **`0.78–1.04 ms`** (`0.62M GELU`) and **`1.06–2.47 ms`** (`0.36M ReLU`) batch-1 latency. `ResNet-18` batch-1 is **`10.66–13.30 ms`** because early `4×` downsampling is intentionally removed to preserve `8×8` byte-offset Grad-CAM resolution (`~0.95 ms/flow` amortized at batch-64: `1,047.5 flows/s`). |
| **60-Paper Systematic Literature Review**                                   | Project Plan PDF   | **Verified** — 60 / 60 papers live-verified (`HTTP 200 OK`) across **5 methodological families**: (1) Raw Session-Byte Grayscale Imaging, (2) Tabular Flow-to-Image / RGB / Bijective Encoding, (3) Time-Frequency Spectrograms & Recurrence Plots, (4) ResNet & Transfer Learning IDS, and (5) Vision Transformers (ViT) & Hybrid CNN-Attention.                                                                                  |
| **Remaining Course Deliverables & Optional Extensions**                     | Course Project PDF | **Pending Submission** — Final IEEE Project Report PDF (Deliverable 1, Weeks 12–13) and Live Prototype Demo & Oral Presentation (Deliverables 2 & 3, Weeks 13–15). Optional future extensions: CIC-IDS2017 cross-dataset transfer and multi-seed (`≥3` seeds) variance runs.                                                                                                                                                          |

---

## 4. Headline Results & Cross-Architecture Benchmark (9 Runs)

All 9 runs were evaluated on the identical held-out **`6,000`-session test set** (`seed=42`, NVIDIA RTX 3050 Ti 4 GB VRAM). Ground-truth source: [`comparison_summary.csv`](structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/outputs/comparison_summary.csv).

| Architecture                       |   Task   |  Variant  |         Params |         FLOPs |              Accuracy |             Macro-F1 |            Overall FPR |         TPR@0.1% FPR |                  ECE |       Batch-1 Latency |   Throughput (flows/s) |
| :--------------------------------- | :------: | :-------: | -------------: | ------------: | --------------------: | -------------------: | ---------------------: | -------------------: | -------------------: | --------------------: | ---------------------: |
| `TrafficConvNet-3L` (0.36M ReLU) | 20-Class |   CLAHE   |    `357,972` |    `78.84M` |            `97.23%` |           `0.9724` |           `0.001456` |           `0.9508` |           `0.0091` |           `2.47 ms` |           `16,448.8` |
| `TrafficConvNet-3L` (0.36M ReLU) | 20-Class | Sanitized |    `357,972` |    `78.84M` |            `97.45%` |           `0.9746` |           `0.001342` |           `0.9540` |           `0.0068` |           `1.06 ms` |           `16,309.7` |
| `TrafficConvNet-3L` (0.36M ReLU) |  Binary  |   CLAHE   |    `355,650` |    `78.84M` |            `99.97%` |           `0.9997` |           `0.000333` |           `0.9997` |           `0.0004` |           `1.20 ms` | **`16,549.8`** |
| `TrafficConvNet-3L-GELU-0.62M`   | 20-Class |   CLAHE   |    `619,476` |   `269.10M` |            `97.20%` |           `0.9719` |           `0.001474` |           `0.9493` |           `0.0103` |           `1.04 ms` |            `8,879.9` |
| `TrafficConvNet-3L-GELU-0.62M`   | 20-Class | Sanitized |    `619,476` |   `269.10M` |            `96.97%` |           `0.9696` |           `0.001596` |           `0.9472` |           `0.0116` |           `0.98 ms` |            `8,995.4` |
| `TrafficConvNet-3L-GELU-0.62M`   |  Binary  |   CLAHE   |    `614,850` |   `269.09M` |            `99.98%` |           `0.9998` |           `0.000333` | **`1.0000`** |           `0.0002` | **`0.78 ms`** |            `8,996.4` |
| **`ResNet18-Traffic-1Ch`** | 20-Class |   CLAHE   | `11,177,940` | `4,438.84M` |  **`98.15%`** | **`0.9815`** | **`0.000974`** | **`0.9682`** |           `0.0087` |          `13.30 ms` |            `1,047.5` |
| **`ResNet18-Traffic-1Ch`** | 20-Class | Sanitized | `11,177,940` | `4,438.84M` |            `98.10%` |           `0.9808` |           `0.001000` |           `0.9665` |           `0.0082` |          `10.90 ms` |            `1,045.5` |
| **`ResNet18-Traffic-1Ch`** |  Binary  |   CLAHE   | `11,168,706` | `4,438.82M` | **`100.00%`** | **`1.0000`** | **`0.000000`** | **`1.0000`** | **`0.0001`** |          `10.66 ms` |            `1,052.4` |

### Key Analytical Takeaways

- **Accuracy vs. Efficiency Pareto Frontier:** `ResNet18-Traffic-1Ch` dominates detection precision — achieving **`98.15%`** 20-class accuracy (`-33.1%` overall FPR and `+1.73 pp` TPR@0.1% FPR over `TrafficConvNet-3L` CLAHE) and **`100.00%`** binary accuracy (`0` FP, `0` FN out of `6,000` sessions). Conversely, `TrafficConvNet-3L` uses **`18×–31×` fewer parameters**, runs **`8.5×–15.7×` faster** in batched throughput (`8.9k–16.5k` vs. `1.05k flows/s`), and keeps single-flow latency strictly under `3.2 ms` (`0.78–2.47 ms`).
- **CLAHE vs. Sanitized Ablation:** CLAHE consistently improves higher-capacity architectures on 20-class classification (`ResNet-18`: `+0.07 pp` Macro-F1, `+0.17 pp` TPR@0.1% FPR; `0.62M GELU`: `+0.23 pp` Macro-F1, `+0.50 pp` TPR@1% FPR), while the compact `0.36M ReLU` CNN slightly favors raw sanitized byte intensities (`0.9746` vs. `0.9724` Macro-F1).
- **GLCM Haralick Texture Separation ([`glcm_summary.json`](spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/outputs/glcm_summary.json)):** Across `10,000` stratified sessions (`5,000` Benign vs. `5,000` Malware, post-CLAHE), all 6 Haralick features yield statistically overwhelming separation (**`|Cohen's d| = 0.43–0.60`**, all Mann-Whitney **`p < 1e-169`**; pre-CLAHE `|d| = 0.45–0.76`, all `p < 1e-189`). Malware exhibits lower spatial contrast (`119.3` vs. `235.4`, `d = -0.60`) and higher homogeneity/energy/ASM (`0.813` vs. `0.680` homogeneity, `d = +0.44`), reflecting compact, repetitive C2 handshakes and zero-padded tails.
- **3-Stage Feature-Map Divergence ([`feature_map_stats.json`](custom_lightweight_3_layer_2D_trafficConvnet-3L/outputs/runs/trafficconvnet3l_gelu_multiclass_clahe/feature_maps/feature_map_stats.json)):** In `TrafficConvNet-3L-GELU-0.62M` (Multiclass CLAHE), normalized channel entropy stays `> 0.993` across all stages (`0.9956 → 0.9937 → 0.9984`, zero dead filters), while Stage 3 becomes highly selective (`28.2%` positive activations) and Benign-vs-Malware tensor cosine similarity drops from **`0.8861`** (Stage 1) to **`0.6930`** (Stage 3), forming separable `256-d` embeddings (`0.5793` cosine multiclass silhouette).
- **Grad-CAM Malicious Byte-Offset Localization ([`byte_offset_localization.json`](structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/outputs/runs/resnet18_1ch_multiclass_clahe/gradcam_localization/byte_offset_localization.json)):** Across `400` stratified test sessions (`200` Benign + `200` Malware), `ResNet-18` `layer4[-1]` (`8×8` grid) localizes **Malware** peaks sharply in the mid-header / early-payload transition at **`768–831 B`** (row 12, mean CAM `0.7494`), confirming the model is **not** exploiting sanitized L3/L4 headers (`0–63 B`, mean CAM `0.5772`). **Benign** attribution peaks deeper into application payload at **`1216–1279 B`** (row 19, mean CAM `0.6568`; payload-to-header ratio `0.5846` vs. Malware `0.2565`).

---

## 5. Flagship Visual Highlights

### 5.1 Sanitized & CLAHE-Enhanced Traffic Textures (Benign vs. Malware)

![Benign vs Malware 64x64 Traffic Image Grid](spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/outputs/figures/benign_vs_malware_grid.png)

### 5.2 GLCM Haralick Texture Distributions (Post-CLAHE, n = 10,000)

![GLCM Benign vs Malware Texture Distributions](spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/outputs/figures/glcm_benign_vs_malware_distributions.png)

### 5.3 TrafficConvNet-3L (`0.62M GELU`) 3-Stage Spatial Activation Divergence

![TrafficConvNet-3L 3-Stage Benign vs Malware Activations](custom_lightweight_3_layer_2D_trafficConvnet-3L/outputs/runs/trafficconvnet3l_gelu_multiclass_clahe/feature_maps/benign_vs_malware_stage_activations.png)

### 5.4 ResNet-18 `layer4` Grad-CAM Malicious Byte-Offset Profile (`0..4095 B`)

![ResNet-18 Grad-CAM Malicious Byte-Offset Profile](structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/outputs/runs/resnet18_1ch_multiclass_clahe/gradcam_localization/malicious_byte_offset_profile.png)

---

## 6. Repository File Map

```text
vnid_vision_network_intrusion_detection_using_traffic_images/
├── readme.md                                             # This landing page & executive summary
├── config.py                                             # Central paths, CLAHE, sampling & split defaults
├── requirements.txt                                      # Pinned Python, OpenCV, scikit-image & PyTorch deps
├── sample_run.py                                         # Quick environment/pipeline smoke utility
├── things_that_needs_to_be_done_in_each_model.txt        # Standardized NIDS evaluation & artifact checklist
├── CE7505 Course Project.pdf                             # Official GJU CE7505 project specification & rubric
├── CE7505_Project1_Visual_NID_Plan_and_60_Verified_Papers.pdf  # Master plan, blueprint & 60 verified IEEE papers
├── .gitignore                                            # Excludes .env, caches, extracted PCAPs & 80k raw PNGs
│
├── spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/   # CV Technique 1
│   ├── readme.md                                         # Full Technique 1 report (sanitization, CLAHE, GLCM)
│   ├── extract_archives.py                               # Non-destructive .7z PCAP extraction
│   ├── sanitize_and_encode.py                            # 5-tuple grouping, L2/L3 sanitization, 64x64 + CLAHE
│   ├── run_pipeline.py                                   # End-to-end preprocessing, SHA-256 dedup & manifest
│   ├── glcm_analysis.py                                  # 6-feature Haralick GLCM & Mann-Whitney/Cohen's d
│   ├── visualize_comparison.py                           # Generates 4 publication-ready texture/GLCM figures
│   ├── tests/test_pipeline.py                            # 14 passing pytest unit & integrity tests
│   ├── data/extracted_pcaps/                             # [gitignored] Extracted raw USTC-TFC2016 PCAPs
│   └── outputs/                                          # manifest.csv, glcm_features.csv, glcm_summary.json,
│                                                         # figures/ (4 PNGs), images/ [gitignored: 80k PNGs]
│
├── custom_lightweight_3_layer_2D_trafficConvnet-3L/      # CV Technique 2
│   ├── readme.md                                         # Full Technique 2 report (0.36M ReLU vs 0.62M GELU)
│   ├── dataset.py                                        # Leakage-free 70/15/15 split export & PyTorch Dataset
│   ├── model.py                                          # TrafficConvNet-3L (0.62M GELU) + extract_feature_maps()
│   ├── train.py                                          # Deterministic training & comparison_summary.csv export
│   ├── evaluate.py                                       # Full NIDS metrics, calibration, latency & throughput
│   ├── extract_feature_maps.py                           # 3-stage activation stats, 256-d embeddings & plots
│   ├── tests/test_cnn.py                                 # 49 passing pytest tests (model, splits, feature maps)
│   └── outputs/                                          # splits/ (train/val/test CSV + split_summary.json),
│                                                         # comparison_summary.csv, runs/ (6 trained runs)
│
└── structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/    # CV Technique 3
    ├── readme.md                                         # Full Technique 3 report (1-ch ResNet-18 + Grad-CAM)
    ├── dataset.py                                        # Shared split verifier (0 SHA-256 overlap enforcement)
    ├── model.py                                          # ResNet18Traffic1Ch (3x3 s=1 conv1, Identity maxpool)
    ├── train.py                                          # Fine-tuning & unified 9-run comparison_summary.csv
    ├── evaluate.py                                       # NIDS metrics, calibration, VRAM & latency profiler
    ├── gradcam_localization.py                           # layer4 (8x8) Grad-CAM byte-offset localization & plots
    ├── tests/test_resnet18.py                            # 17 passing pytest tests (stem, Grad-CAM, splits)
    └── outputs/                                          # Unified 9-run comparison_summary.csv,
                                                          # runs/ (3 ResNet-18 runs + gradcam_localization/)
```

---

## 7. Quick-Start & Reproduction Commands

Run all commands from the repository root (`vnid_vision_network_intrusion_detection_using_traffic_images/`) in PowerShell:

### 1. Environment Setup

```powershell
pip install -r requirements.txt
# Optional CUDA 12.8 PyTorch wheel (used on NVIDIA RTX 3050 Ti):
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

### 2. CV Technique 1 — Sanitization, `64×64` Encoding, CLAHE & GLCM

```powershell
python spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/run_pipeline.py
python spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/glcm_analysis.py
python spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/visualize_comparison.py
```

### 3. CV Technique 2 — `TrafficConvNet-3L` Training & 3-Stage Feature Maps

```powershell
python custom_lightweight_3_layer_2D_trafficConvnet-3L/train.py
python custom_lightweight_3_layer_2D_trafficConvnet-3L/extract_feature_maps.py --all-gelu-runs
```

### 4. CV Technique 3 — 1-Ch Stem-Adapted `ResNet-18` & Grad-CAM Byte Localization

```powershell
python structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/train.py
python structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/gradcam_localization.py --all-runs
```

### 5. Run All 80 Automated Verification Tests (`14 + 49 + 17`)

```powershell
pytest spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/tests/test_pipeline.py `
       custom_lightweight_3_layer_2D_trafficConvnet-3L/tests/test_cnn.py `
       structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/tests/test_resnet18.py -v
```
