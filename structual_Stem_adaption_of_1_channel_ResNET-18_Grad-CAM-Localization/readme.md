# 1-Channel Stem-Adapted ResNet-18 & Grad-CAM Malicious Byte-Offset Localization (CV Technique 3)

Technical documentation and full experimental report for **CV Technique 3**: **Structural Stem Adaptation of 1-Channel ResNet-18 (`ResNet18Traffic1Ch`)** combined with **Grad-CAM Malicious Byte-Offset Localization** for Vision-based Network Intrusion Detection (VNID) on header-sanitized **USTC-TFC2016** `64×64` traffic session images, including a direct 9-run cross-architecture comparison against **TrafficConvNet-3L** (`0.36M ReLU` and `0.62M GELU`).

---

## 1. Executive Summary

- **Structural Stem Adaptation (`ResNet18Traffic1Ch`)**: Adapts ImageNet-pretrained `resnet18` (`ResNet18_Weights.DEFAULT`, `pretrained_loaded=true`) to 1-channel `64×64` grayscale traffic images by replacing `conv1` (`7×7, stride=2, 3-ch`) with a std-preserving center-cropped `Conv2d(1, 64, kernel_size=3, stride=1, padding=1)` and replacing `maxpool` with `nn.Identity()`. Eliminating early `4×` downsampling preserves byte-level spatial alignment and upgrades the `backbone.layer4[-1]` Grad-CAM spatial grid from `2×2` (`4` cells) to **`8×8` (`64` cells — `16×` higher spatial granularity)**.
- **Model Scale & Speed (RTX 3050 Ti, 4 GB VRAM)**: `11,177,940` parameters (`20-class`) / `11,168,706` (`binary`); `2,219.42 MMACs` / `4,438.84 MFLOPs`; `42.72 MB` (`42.68 MB` binary) checkpoint; `493.6–494.2 MB` peak CUDA VRAM; `10.66–13.30 ms` mean batch-1 latency; `1,045.5–1,052.4 flows/sec` at batch size 64.
- **20-Class Detection (`seed=42`, 6,000-flow test set, 0 SHA-256 leakage)**:
  - **CLAHE-enhanced (`resnet18_1ch_multiclass_clahe`)**: **`98.15%` Accuracy / Balanced Accuracy**, **`0.981513` Macro-F1** (`+0.91 pp` over TrafficConvNet-3L `0.36M ReLU`, `+0.96 pp` over `0.62M GELU`), `0.980528` MCC, `0.000974` overall FPR (`-33.1%` reduction vs. TrafficConvNet-3L CLAHE), `0.999718` Macro ROC-AUC, `0.995148` Macro PR-AUC, `0.988333` TPR@1% FPR, **`0.968167` TPR@0.1% FPR** (`+1.73 pp` over `0.36M ReLU`), `0.008692` ECE.
  - **Sanitized pre-CLAHE (`resnet18_1ch_multiclass_sanitized`)**: `98.10%` Accuracy / Balanced Accuracy, `0.980817` Macro-F1, `0.980105` MCC, `0.001000` overall FPR, `0.999704` Macro ROC-AUC, `0.995136` Macro PR-AUC, **`0.990167` TPR@1% FPR**, `0.966500` TPR@0.1% FPR, `0.008207` ECE.
- **Binary Detection (`resnet18_1ch_binary_clahe`, Benign vs. Malware)**: **`100.00%` Accuracy, Balanced Accuracy, Macro-F1, MCC, Cohen's Kappa, ROC-AUC, PR-AUC, TPR@1% FPR, and TPR@0.1% FPR** (`3,000 / 3,000` Benign and `3,000 / 3,000` Malware; **`0` FP and `0` FN**; `0.000079` ECE; `0.000004` Brier score).
- **Grad-CAM Malicious Byte-Offset Localization**: Mapping `layer4[-1]` (`8×8 → 64×64`) Grad-CAM peaks back to exact session byte offsets (`byte_offset = row * 64 + col`, `0..4095`) reveals that Malware attribution peaks consistently in the **mid-header / early-payload transition (`768–831 B` for both 20-class runs, `704–767 B` for binary)** rather than the sanitized L3/L4 header (`0–63 B`), whereas Benign multiclass attribution extends deeper into payload windows (`1216–1279 B`, Benign payload-to-header ratio `0.5846–0.6103` vs. Malware `0.2545–0.2565`).

---

## 2. Dataset, Input Encoding & Leakage-Free Splits

To guarantee an exact apples-to-apples benchmark against **TrafficConvNet-3L**, all ResNet-18 runs reuse the identical deduplicated, leakage-free `70 / 15 / 15` splits exported in `custom_lightweight_3_layer_2D_trafficConvnet-3L/outputs/splits/{train,val,test}.csv` (verified by `dataset.verify_splits()`):

- **Source Dataset**: **USTC-TFC2016** (`20` classes: `10` Benign + `10` Malware; `2,000` unique sessions/class = `40,000` total sessions).
- **Header Sanitization (CV Technique 1)**:
  - **L2 stripped**: Ethernet (14 B), 802.1Q VLAN, or Linux SLL link-layer headers removed (no MAC addresses or EtherTypes).
  - **L3 anonymized**: IPv4 src/dst IP (`bytes 12..19`) and checksum (`bytes 10..11`) zero-masked; IPv6 src/dst IP (`bytes 8..39`) zero-masked.
  - **L4 & Payload retained**: Transport flags, ports, handshake bytes, and payload distributions preserved.
- **Spatial Encoding**: First `4,096` bytes of each bidirectional 5-tuple session truncated or zero-padded and reshaped row-major into a `64×64` 1-channel `uint8` image (`row r` = bytes `[64r, 64r + 63]`), scaled to `float32` in `[0.0, 1.0]` via `x / 255.0`.
- **Preprocessing Variants**:
  - `clahe`: OpenCV CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`) applied to the sanitized `64×64` image.
  - `sanitized`: Pre-CLAHE sanitized `64×64` grayscale image (ablation control).
- **Verified Split Counts & Zero Leakage**:
  - **Train**: `28,000` sessions (`1,400`/class; `14,000` Benign / `14,000` Malware) — `70%`
  - **Validation**: `6,000` sessions (`300`/class; `3,000` Benign / `3,000` Malware) — `15%`
  - **Test**: `6,000` sessions (`300`/class; `3,000` Benign / `3,000` Malware) — `15%`
  - **SHA-256 Cross-Split Overlap**: `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.

---

## 3. Structural Stem Adaptation (`ResNet18Traffic1Ch`)

Defined in [model.py](model.py).

### 3.1 Why Structural Stem Adaptation Is Required for `64×64` Traffic Images

Standard ImageNet ResNet-18 is designed for `224×224×3` natural photographs and begins with an aggressive `4×` spatial reduction (`7×7, stride=2` convolution followed by `3×3, stride=2` max-pooling). Applying that unmodified stem to `64×64×1` byte-stream images causes two severe failure modes:

1. **Destructive Early Byte Mixing**: A `7×7, stride=2` kernel followed by `stride=2` pooling immediately collapses `4` consecutive 64-byte rows (`256` bytes) into a single `16×16` activation cell before any residual block processes fine-grained protocol headers or magic-byte offsets.
2. **Coarse `2×2` Grad-CAM Localization**: After three additional stride-2 stages (`layer2`, `layer3`, `layer4`), standard ResNet-18 produces a `2×2` feature map at `layer4[-1]` — only `4` spatial cells covering `1,024` bytes each, making byte-offset localization virtually useless.

By replacing the stem with `Conv2d(1, 64, k=3, s=1, p=1, bias=False)` and `maxpool = nn.Identity()`:

| Stage | Standard ResNet-18 (`64×64` input) | Stem-Adapted `ResNet18Traffic1Ch` (`64×64` input) | Byte Granularity per Cell |
| --- | :---: | :---: | :---: |
| Stem (`conv1` + `maxpool`) | `16×16` (4× downsampled) | **`64×64`** (1×, lossless) | 1 byte/px |
| `layer1` (64 ch) | `16×16` | **`64×64`** | 1 byte/px |
| `layer2` (128 ch) | `8×8` | **`32×32`** | 4 bytes/cell |
| `layer3` (256 ch) | `4×4` | **`16×16`** | 16 bytes/cell |
| `layer4` (512 ch, **Grad-CAM**) | `2×2` (4 cells) | **`8×8`** (**64 cells, 16× finer**) | **64 bytes/cell** |

### 3.2 Pretrained RGB → 1-Channel Center-Crop Weight Initialization

When `pretrained=True`, `ResNet18Traffic1Ch` loads `ResNet18_Weights.DEFAULT` (`pretrained_loaded=true` in all 3 runs) and initializes the adapted `conv1` weight `W_new ∈ R^(64×1×3×3)` from the pretrained RGB `7×7` kernel `W_old ∈ R^(64×3×7×7)` via:

1. **Channel averaging**: `W_gray = mean(W_old, dim=1, keepdim=True)` → `(64, 1, 7, 7)`.
2. **Center crop**: `W_crop = W_gray[:, :, 2:5, 2:5]` → `(64, 1, 3, 3)` (extracts the high-energy central receptive field of each learned edge/Gabor filter).
3. **Variance preservation**: `W_new = W_crop * (std(W_old) / std(W_crop))`, preserving activation scale into the pretrained `bn1` layer.

All downstream residual blocks (`layer1` through `layer4`, `11.17M` parameters) retain their exact ImageNet-pretrained weights as the fine-tuning initialization.

### 3.3 Architecture Diagram & Layer-by-Layer Specification

```mermaid
flowchart LR
    IN["Input<br/>(B, 1, 64, 64)"] --> STEM["Adapted Stem<br/>Conv2d 1→64 (3×3, s=1, p=1)<br/>BN(64) + ReLU + Identity<br/>(B, 64, 64, 64)"]
    STEM --> L1["layer1 (2× BasicBlock)<br/>64 ch, s=1<br/>(B, 64, 64, 64)"]
    L1 --> L2["layer2 (2× BasicBlock)<br/>128 ch, s=2<br/>(B, 128, 32, 32)"]
    L2 --> L3["layer3 (2× BasicBlock)<br/>256 ch, s=2<br/>(B, 256, 16, 16)"]
    L3 --> L4["layer4 (2× BasicBlock)<br/>512 ch, s=2<br/>Grad-CAM: layer4[-1]<br/>(B, 512, 8, 8)"]
    L4 --> POOL["AdaptiveAvgPool(1×1)<br/>Flatten<br/>embedding: (B, 512)"]
    POOL --> FC["Head<br/>Dropout(0.3) → Linear(512→C)<br/>logits: (B, C)"]
```

| Stage | Layer / Block | Configuration | Output Shape | Parameters |
| --- | --- | --- | --- | ---: |
| Input | Grayscale session tensor | `float32`, `[0, 1]` | `(B, 1, 64, 64)` | 0 |
| Stem | `conv1` + `bn1` + `relu` | `Conv2d(1, 64, k=3, s=1, p=1, bias=False)` + `BN(64)` | `(B, 64, 64, 64)` | 704 |
| Stem | `maxpool` | `nn.Identity()` | `(B, 64, 64, 64)` | 0 |
| Stage 1 | `layer1` | 2 × BasicBlock (`64 → 64`, stride 1) | `(B, 64, 64, 64)` | 147,968 |
| Stage 2 | `layer2` | 2 × BasicBlock (`64 → 128`, stride 2 + `1×1` downsample) | `(B, 128, 32, 32)` | 525,568 |
| Stage 3 | `layer3` | 2 × BasicBlock (`128 → 256`, stride 2 + `1×1` downsample) | `(B, 256, 16, 16)` | 2,099,712 |
| Stage 4 | `layer4` *(Grad-CAM: `layer4[-1]`)* | 2 × BasicBlock (`256 → 512`, stride 2 + `1×1` downsample) | `(B, 512, 8, 8)` | 8,393,728 |
| Pool | `avgpool` + `flatten` | `AdaptiveAvgPool2d((1, 1))` → `embedding` | `(B, 512)` | 0 |
| Head | `fc` | `Dropout(0.3)` + `Linear(512, 20)` / `Linear(512, 2)` | `(B, 20)` / `(B, 2)` | 10,260 / 1,026 |
| **Total** | | **100% Trainable** | | **11,177,940 / 11,168,706** |

---

## 4. Training Protocol & Hardware Environment

Identical fine-tuning hyperparameters and deterministic seeding (`seed=42`) were used across all 3 ResNet-18 runs (`config_snapshot.json`):

| Setting | Value |
| --- | --- |
| Initialization | ImageNet-pretrained `ResNet18_Weights.DEFAULT` (`pretrained_loaded=true`) |
| Optimizer | `AdamW` (`lr=3e-4`, `weight_decay=1e-4`) |
| LR Scheduler | `CosineAnnealingLR` (`T_max=15`, `eta_min=1e-6`) |
| Loss Function | `CrossEntropyLoss` |
| Mixed Precision | `torch.amp.autocast('cuda')` + `GradScaler` (FP16/FP32 AMP) |
| Batch Size | `64` |
| Max Epochs | `15` |
| Early Stopping | Monitored `val_macro_f1`, `patience=5` (best checkpoint saved to `best_model.pt`) |
| Dropout | `0.3` (classifier head) |
| Random Seed | `42` (Python, NumPy, PyTorch CPU & CUDA, deterministic cuDNN) |
| Hardware | NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4.0 GB` VRAM), 16 CPU cores |
| Software | Windows 11, Python `3.14.3`, PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, CUDA `12.8` |

---

## 5. Experimental Results — 1-Channel ResNet-18

### 5.1 Complete Cross-Run Metrics (`outputs/comparison_summary.csv` & `metrics_summary.json`)

| Metric | 20-Class CLAHE (`resnet18_1ch_multiclass_clahe`) | 20-Class Sanitized (`resnet18_1ch_multiclass_sanitized`) | Binary CLAHE (`resnet18_1ch_binary_clahe`) |
| --- | ---: | ---: | ---: |
| **Accuracy** | **0.981500** | 0.981000 | **1.000000** |
| **Balanced Accuracy** | **0.981500** | 0.981000 | **1.000000** |
| **Macro Precision** | 0.981558 | **0.982452** | **1.000000** |
| **Macro Recall (Detection Rate)** | **0.981500** | 0.981000 | **1.000000** |
| **Macro F1** | **0.981513** | 0.980817 | **1.000000** |
| **Weighted F1** | **0.981513** | 0.980817 | **1.000000** |
| **Matthews Corr. Coef. (MCC)** | **0.980528** | 0.980105 | **1.000000** |
| **Cohen's Kappa** | **0.980526** | 0.980000 | **1.000000** |
| **Overall FPR / FAR** | **0.000974** | 0.001000 | **0.000000** |
| **Overall FNR / Miss Rate** | **0.018500** | 0.019000 | **0.000000** |
| **Macro ROC-AUC (OvR)** | **0.999718** | 0.999704 | **1.000000** |
| **Macro PR-AUC (Avg. Prec.)** | **0.995148** | 0.995136 | **1.000000** |
| **TPR @ 1% FPR** | 0.988333 | **0.990167** | **1.000000** |
| **TPR @ 0.1% FPR** | **0.968167** | 0.966500 | **1.000000** |
| **ECE (15 bins)** | 0.008692 | **0.008207** | **0.000079** |
| **Brier Score** | **0.026394** | 0.026510 | **0.000004** |
| **Total / Trainable Params** | 11,177,940 | 11,177,940 | 11,168,706 |
| **MACs / FLOPs (per flow)** | 2,219.42M / 4,438.84M | 2,219.42M / 4,438.84M | 2,219.41M / 4,438.82M |
| **Serialized Checkpoint Size** | 42.7203 MB | 42.7203 MB | 42.6848 MB |
| **Peak CUDA VRAM (bs=64)** | 494.2231 MB | 493.5981 MB | 493.6724 MB |
| **Batch-1 Latency (mean / p50)** | 13.2986 / 12.7218 ms | 10.9011 / 10.1595 ms | 10.6632 / 9.3631 ms |
| **Batch-1 Latency (p95 / p99)** | 23.2590 / 31.9773 ms | 16.8596 / 21.0958 ms | 16.7489 / 31.5846 ms |
| **Throughput (bs=64)** | 1,047.49 flows/s | 1,045.54 flows/s | 1,052.35 flows/s |
| **Training Time (total / epoch)** | 879.04 s / 58.55 s | 894.94 s / 59.62 s | 589.67 s / 58.94 s |
| **Best Epoch / Epochs Trained** | 15 / 15 | 12 / 15 | 5 / 10 (early stopped) |

### 5.2 CLAHE vs. Sanitized Ablation (20-Class)

Comparing `resnet18_1ch_multiclass_clahe` against `resnet18_1ch_multiclass_sanitized` on the exact same `6,000`-flow test split:

- **Aggregate Gains**: CLAHE improves Accuracy (`+0.05 pp`, `98.15%` vs. `98.10%`), Macro-F1 (`+0.07 pp`, `0.981513` vs. `0.980817`), MCC (`+0.000423`), TPR@0.1% FPR (`+0.17 pp`, `0.968167` vs. `0.966500`), and Brier score (`0.026394` vs. `0.026510`), while Sanitized edges out CLAHE on TPR@1% FPR (`0.990167` vs. `0.988333`) and ECE (`0.008207` vs. `0.008692`).
- **Critical Class-Balance Effect on Neris vs. Virut**: Without CLAHE (`sanitized`), the classifier exhibits strong asymmetric bias between the two closely related IRC/HTTP botnet families — `Neris` achieves `95.67%` recall (`FNR=0.0433`, `FPR=0.0128`) while `Virut` drops to `75.00%` recall (`FNR=0.2500`, `73` Virut flows misclassified as Neris). Applying CLAHE equalizes local byte-intensity contrast and balances both families cleanly (`Neris` recall `84.33%`, `Virut` recall `86.33%`, F1 `0.8533` / `0.8520`), cutting Virut's miss rate by `11.33 pp`!

### 5.3 Full 20-Class Per-Class Classification Report (`resnet18_1ch_multiclass_clahe`)

From `outputs/runs/resnet18_1ch_multiclass_clahe/per_class_report.csv` (`300` test sessions per class, `6,000` total):

| Class | Category | Support | Precision | Recall | F1-Score | FPR | FNR | ROC-AUC | PR-AUC | TPR@1%FPR | TPR@0.1%FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BitTorrent` | Benign | 300 | 0.993311 | 0.990000 | 0.991653 | 0.000351 | 0.010000 | 0.999953 | 0.999215 | 1.000000 | 0.990000 |
| `Cridex` | Malware | 300 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `FTP` | Benign | 300 | 0.993377 | 1.000000 | 0.996678 | 0.000351 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `Facetime` | Benign | 300 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `Geodo` | Malware | 300 | 0.993377 | 1.000000 | 0.996678 | 0.000351 | 0.000000 | 0.999996 | 0.999922 | 1.000000 | 1.000000 |
| `Gmail` | Benign | 300 | 0.993311 | 0.990000 | 0.991653 | 0.000351 | 0.010000 | 0.999974 | 0.999538 | 1.000000 | 0.996667 |
| `Htbot` | Malware | 300 | 0.986711 | 0.990000 | 0.988353 | 0.000702 | 0.010000 | 0.999957 | 0.999244 | 1.000000 | 0.993333 |
| `Miuref` | Malware | 300 | 0.990066 | 0.996667 | 0.993355 | 0.000526 | 0.003333 | 0.999971 | 0.999532 | 1.000000 | 0.996667 |
| `MySQL` | Benign | 300 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `Neris` | Malware | 300 | 0.863481 | 0.843333 | 0.853288 | 0.007018 | 0.156667 | 0.997252 | 0.953574 | 0.883333 | 0.726667 |
| `Nsis-ay` | Malware | 300 | 0.993289 | 0.986667 | 0.989967 | 0.000351 | 0.013333 | 0.999988 | 0.999770 | 1.000000 | 0.996667 |
| `Outlook` | Benign | 300 | 0.986667 | 0.986667 | 0.986667 | 0.000702 | 0.013333 | 0.999976 | 0.999552 | 1.000000 | 0.986667 |
| `SMB` | Benign | 300 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `Shifu` | Malware | 300 | 1.000000 | 0.996667 | 0.998331 | 0.000000 | 0.003333 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `Skype` | Benign | 300 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `Tinba` | Malware | 300 | 1.000000 | 0.996667 | 0.998331 | 0.000000 | 0.003333 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `Virut` | Malware | 300 | 0.840909 | 0.863333 | 0.851974 | 0.008596 | 0.136667 | 0.997305 | 0.952674 | 0.883333 | 0.676667 |
| `Weibo` | Benign | 300 | 0.996667 | 0.996667 | 0.996667 | 0.000175 | 0.003333 | 0.999998 | 0.999956 | 1.000000 | 1.000000 |
| `WorldOfWarcraft` | Benign | 300 | 1.000000 | 0.996667 | 0.998331 | 0.000000 | 0.003333 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `Zeus` | Malware | 300 | 1.000000 | 0.996667 | 0.998331 | 0.000000 | 0.003333 | 0.999999 | 0.999978 | 1.000000 | 1.000000 |

- **18 of 20 classes** achieve `≥98.67%` recall and **`1.0000` TPR@1% FPR**, with **5 classes (`Cridex`, `Facetime`, `MySQL`, `SMB`, `Skype`) achieving `1.0000` F1**.

### 5.4 Top Confused Class Pairs (`resnet18_1ch_multiclass_clahe`)

Out of `6,000` test sessions, only `111` errors occur (`1.85%` error rate), and **`84` (`75.7%` of all errors)** are strictly intra-malware `Neris ↔ Virut` confusions:

| Rank | True Class | Predicted Class | Error Count | Rate of True Class | Notes |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `Neris` | `Virut` | 45 | 15.00% | Both are CTU-13 IRC/HTTP/SMTP spam botnets |
| 2 | `Virut` | `Neris` | 39 | 13.00% | Symmetric botnet protocol overlap |
| 3 | `Nsis-ay` | `Virut` | 3 | 1.00% | Intra-malware |
| 4 | `BitTorrent` | `Outlook` | 2 | 0.67% | Intra-benign |
| 5 | `Htbot` | `Geodo` | 2 | 0.67% | Intra-malware |
| 6 | `Outlook` | `BitTorrent` | 2 | 0.67% | Intra-benign |
| 7 | `Outlook` | `Gmail` | 2 | 0.67% | Intra-benign (email protocols) |
| 8 | `Virut` | `Nsis-ay` | 2 | 0.67% | Intra-malware |
| 9 | `BitTorrent` | `FTP` | 1 | 0.33% | Intra-benign |
| 10 | `Gmail` | `Miuref` | 1 | 0.33% | Single benign→malware cross-boundary error |

Crucially, in the 20-class CLAHE confusion matrix, only **1** Benign flow (`Gmail → Miuref`) out of `3,000` Benign flows is misclassified as a Malware family (`0.033%` cross-boundary false-alarm rate), and **0** Malware flows out of `3,000` are misclassified as Benign!

---

## 6. Cross-Architecture Comparison: ResNet-18 (1-Ch) vs. TrafficConvNet-3L

Complete 9-run comparison directly from [outputs/comparison_summary.csv](outputs/comparison_summary.csv):

| Task & Variant | Model | Params | FLOPs (M) | Size (MB) | Acc | Macro F1 | Overall FPR | TPR@1%FPR | TPR@0.1%FPR | ECE | VRAM (MB) | Lat. bs=1 (ms) | Throughput (flows/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **20-Class CLAHE** | TrafficConvNet-3L (`0.36M ReLU`) | 357,972 | 78.84 | 1.38 | 0.9723 | 0.9724 | 0.001456 | 0.9802 | 0.9508 | 0.0091 | 89.1 | 2.47 | **16,448.8** |
| **20-Class CLAHE** | TrafficConvNet-3L (`0.62M GELU`) | 619,476 | 269.10 | 2.38 | 0.9720 | 0.9719 | 0.001474 | 0.9832 | 0.9493 | 0.0103 | 126.1 | **1.04** | 8,879.9 |
| **20-Class CLAHE** | **ResNet18-Traffic-1Ch** | 11,177,940 | 4,438.84 | 42.72 | **0.9815** | **0.9815** | **0.000974** | **0.9883** | **0.9682** | **0.0087** | 494.2 | 13.30 | 1,047.5 |
| **20-Class Sanitized** | TrafficConvNet-3L (`0.36M ReLU`) | 357,972 | 78.84 | 1.38 | 0.9745 | 0.9746 | 0.001342 | 0.9817 | 0.9540 | **0.0068** | 89.1 | 1.06 | **16,309.7** |
| **20-Class Sanitized** | TrafficConvNet-3L (`0.62M GELU`) | 619,476 | 269.10 | 2.38 | 0.9697 | 0.9696 | 0.001596 | 0.9782 | 0.9472 | 0.0116 | 127.6 | **0.98** | 8,995.4 |
| **20-Class Sanitized** | **ResNet18-Traffic-1Ch** | 11,177,940 | 4,438.84 | 42.72 | **0.9810** | **0.9808** | **0.001000** | **0.9902** | **0.9665** | 0.0082 | 493.6 | 10.90 | 1,045.5 |
| **Binary CLAHE** | TrafficConvNet-3L (`0.36M ReLU`) | 355,650 | 78.84 | 1.37 | 0.9997 | 0.9997 | 0.000333 | 1.0000 | 0.9997 | 0.0004 | 89.1 | 1.20 | **16,549.8** |
| **Binary CLAHE** | TrafficConvNet-3L (`0.62M GELU`) | 614,850 | 269.10 | 2.36 | 0.9998 | 0.9998 | 0.000333 | 1.0000 | 1.0000 | 0.0002 | 127.5 | **0.78** | 8,996.4 |
| **Binary CLAHE** | **ResNet18-Traffic-1Ch** | 11,168,706 | 4,438.82 | 42.68 | **1.0000** | **1.0000** | **0.000000** | **1.0000** | **1.0000** | **0.0001** | 493.7 | 10.66 | 1,052.4 |

### Accuracy vs. Deployment Efficiency Trade-Off

- **Where `ResNet18-Traffic-1Ch` wins**: Highest accuracy and lowest false-alarm rate across **all 3 tasks** — `+0.91 pp` Macro-F1 and `+1.73 pp` TPR@0.1% FPR on 20-class CLAHE (`-33.1%` overall FPR), `+0.62 pp` Macro-F1 on 20-class Sanitized, and **zero-error (`1.0000`) Binary CLAHE** with best-in-class calibration (`ECE=0.000079`). Ideal for **Tier-2 SOC triage, offline forensic attribution, and byte-offset localization**.
- **Where `TrafficConvNet-3L` wins**: `0.36M ReLU` is **`31.2×` fewer parameters**, **`56.3×` fewer FLOPs**, **`31.0×` smaller on disk** (`1.38 MB` vs. `42.72 MB`), **`5.5×` lower CUDA VRAM** (`89.1 MB` vs. `494.2 MB`), and **`15.7×` higher throughput** (`16,449` vs. `1,047 flows/s`). Ideal for **Tier-1 inline edge filtering** where sub-millisecond/high-throughput screening is required before escalating suspicious flows to ResNet-18 + Grad-CAM.

---

## 7. Grad-CAM Malicious Byte-Offset Localization

Implemented in [gradcam_localization.py](gradcam_localization.py). For each trained run, Grad-CAM is computed on `model.get_gradcam_target_layer()` (`backbone.layer4[-1]`, `8×8` spatial grid bilinearly upsampled to `64×64` and normalized to `[0, 1]`) across a deterministic stratified sample of `400` test sessions (`20` per family across all `20` families = `200` Benign + `200` Malware, `seed=42`). Every pixel `(row, col)` maps back to its exact session byte offset:

$$\text{byte\_offset} = \text{row} \times 64 + \text{col} \in [0, 4095]$$

### 7.1 Protocol Region Attribution Summary (`byte_offset_localization.json`)

| Run | Traffic Group | L3/L4 Header (`0–63 B`, r0) | Early Handshake (`64–511 B`, r1–7) | Mid-Header / Early Payload (`512–1023 B`, r8–15) | Deeper Payload (`1024–4095 B`, r16–63) | Payload / Header Ratio (`r16–63 / r0–15`) | Top-1 64-Byte Window (Mean CAM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Multiclass CLAHE** | **Malware** (`n=200`) | 0.5772 | 0.6029 | **0.7189** | 0.1691 | **0.2565** | **`768–831 B`** (`0.7494`) |
| **Multiclass CLAHE** | **Benign** (`n=200`) | 0.4048 | 0.4372 | 0.6068 | **0.3040** | **0.5846** | **`1216–1279 B`** (`0.6568`) |
| **Multiclass Sanitized** | **Malware** (`n=200`) | 0.5558 | 0.5798 | **0.6871** | 0.1608 | **0.2545** | **`768–831 B`** (`0.7158`) |
| **Multiclass Sanitized** | **Benign** (`n=200`) | 0.3813 | 0.4139 | 0.5860 | **0.3039** | **0.6103** | **`1216–1279 B`** (`0.6451`) |
| **Binary CLAHE** | **Malware** (`n=200`) | 0.4422 | 0.4465 | **0.4590** | 0.0761 | **0.1682** | **`704–767 B`** (`0.4701`) |
| **Binary CLAHE** | **Benign** (`n=200`) | 0.6818 | 0.6869 | 0.6771 | 0.1008 | **0.1479** | **`704–767 B`** (`0.7150`) |

### 7.2 Key Localization Insights

1. **No Header-Leakage Shortcut**: Across all 3 runs, Malware Grad-CAM does **not** peak in the sanitized L3/L4 header (`bytes 0–63`). Instead, all Top-5 Malware attribution windows sit squarely inside the **mid-header / early-payload transition (`512–1023 B`)**: `768–831 B`, `704–767 B`, `832–895 B`, `640–703 B`, and `896–959 B` for both 20-class models (`mean CAM = 0.7175–0.7494` on CLAHE; `0.6848–0.7158` on Sanitized).
2. **Malware vs. Benign Structural Divergence**: In 20-class classification, Malware sessions concentrate discriminative mass tightly in the early C2 handshake / initial payload bytes (`512–1023 B`, `P/H ratio = 0.2545–0.2565`), whereas Benign application sessions (e.g., BitTorrent, FTP, Facetime, Gmail, Outlook, SMB) carry rich multi-packet application data deeper into the flow (`1024–2560 B`, peaking at `1216–1279 B`, `P/H ratio = 0.5846–0.6103` — `2.3×` deeper than Malware).
3. **CLAHE Consistency**: Both CLAHE and Sanitized 20-class models localize to the exact same peak window (`768–831 B`) and nearly identical `payload_to_header_ratio` (`0.2565` vs. `0.2545`), proving CLAHE enhances contrast without shifting semantic byte-offset focus.

### 7.3 Per-Malware-Family Byte-Offset Localization (`resnet18_1ch_multiclass_clahe`)

| Malware Family | Samples | Peak 64-Byte Window | Peak Row CAM | Mean Peak Byte Offset | Median Peak Byte Offset | Payload / Header Ratio |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `Cridex` | 20 | `768–831 B` | 0.8157 | 803.65 | 815.0 | 0.3972 |
| `Geodo` | 20 | `704–767 B` | 0.7980 | 765.05 | 787.0 | 0.2113 |
| `Htbot` | 20 | `704–767 B` | 0.7626 | 758.80 | 747.0 | 0.1907 |
| `Miuref` | 20 | `768–831 B` | 0.7638 | 800.85 | 788.0 | 0.2465 |
| `Neris` | 20 | `704–767 B` | 0.7637 | 766.05 | 739.5 | 0.1999 |
| `Nsis-ay` | 20 | `768–831 B` | 0.6911 | 816.50 | 804.0 | 0.2984 |
| `Shifu` | 20 | `768–831 B` | 0.6697 | 808.85 | 811.0 | 0.2802 |
| `Tinba` | 20 | `768–831 B` | 0.7201 | 781.40 | 780.0 | 0.2579 |
| `Virut` | 20 | `768–831 B` | 0.7042 | 760.70 | 780.0 | 0.2426 |
| `Zeus` | 20 | `768–831 B` | 0.8133 | 792.45 | 787.0 | 0.2517 |

### 7.4 Generated Figures (220 DPI, Visually Inspected)

- **20-Class CLAHE**:
  - [gradcam_grid.png](outputs/runs/resnet18_1ch_multiclass_clahe/gradcam_grid.png) — Representative TP / FP / FN Grad-CAM overlays with peak byte offsets.
  - [malicious_byte_offset_profile.png](outputs/runs/resnet18_1ch_multiclass_clahe/gradcam_localization/malicious_byte_offset_profile.png) — 1D Benign vs. Malware byte-offset curve + 10-family heatmap.
  - Evaluation plots: [confusion_matrix.png](outputs/runs/resnet18_1ch_multiclass_clahe/confusion_matrix.png), [roc_pr_curves.png](outputs/runs/resnet18_1ch_multiclass_clahe/roc_pr_curves.png), [learning_curves.png](outputs/runs/resnet18_1ch_multiclass_clahe/learning_curves.png).
- **20-Class Sanitized**:
  - [gradcam_grid.png](outputs/runs/resnet18_1ch_multiclass_sanitized/gradcam_grid.png) | [malicious_byte_offset_profile.png](outputs/runs/resnet18_1ch_multiclass_sanitized/gradcam_localization/malicious_byte_offset_profile.png)
- **Binary CLAHE**:
  - [gradcam_grid.png](outputs/runs/resnet18_1ch_binary_clahe/gradcam_grid.png) | [malicious_byte_offset_profile.png](outputs/runs/resnet18_1ch_binary_clahe/gradcam_localization/malicious_byte_offset_profile.png)

---

## 8. Honest Limitations & Future Work

1. **Single Random Seed (`seed=42`)**: All 3 ResNet-18 runs were trained with a single deterministic seed (`seed=42`) to stay within laptop GPU training time (~40 min total for 3 runs). Multi-seed evaluation (`≥3` seeds) is recommended before claiming statistical significance on the small `+0.07 pp` CLAHE vs. Sanitized delta.
2. **Residual `Neris ↔ Virut` Overlap**: `75.7%` of 20-class errors occur between `Neris` and `Virut` (`84 / 111` errors), reflecting shared CTU-13 botnet transport/handshake patterns within the first `4,096` bytes; longer session windows (`128×128` = `16,384` bytes) or flow-level temporal features may further separate these two families.
3. **Dataset Scope & Zero-Error Binary Caveat**: `100.00%` binary accuracy on USTC-TFC2016 reflects clean in-distribution separation on this benchmark; cross-dataset generalization (e.g., CIC-IDS2017, UNSW-NB15, or modern TLS 1.3 encrypted malware) must be evaluated before production deployment.
4. **Compute & Throughput Overhead**: Removing stem downsampling increases `ResNet18Traffic1Ch` compute to `4.44 GFLOPs` (`1,047 flows/s` on RTX 3050 Ti vs. `16,449 flows/s` for `TrafficConvNet-3L 0.36M`). In production, ResNet-18 is best deployed as a **Tier-2 deep inspection / Grad-CAM attribution stage** behind a lightweight Tier-1 TrafficConvNet-3L filter.
5. **Grad-CAM Upsampling Smoothness**: Although `layer4[-1]` provides `16×` finer spatial resolution (`8×8`) than standard ResNet-18 (`2×2`), bilinear upsampling from `8×8` to `64×64` still produces smooth ~8-row (`512`-byte) spatial lobes rather than single-byte precision; fusing `layer3` (`16×16`) or LayerCAM/Score-CAM is a natural next step for finer byte-level attribution.

---

## 9. Reproducibility Commands & Artifact Inventory

Run from `structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/`:

```bash
# 1. Train & evaluate all 3 ResNet-18 runs + generate unified 9-run comparison_summary.csv
python train.py --all-runs

# 2. Run Grad-CAM malicious byte-offset localization across all 3 runs
python gradcam_localization.py --all-runs

# 3. Run single-run localization (example)
python gradcam_localization.py --run-dir outputs/runs/resnet18_1ch_multiclass_clahe

# 4. Run full verification test suite
pytest tests/test_resnet18.py -v
```

### Saved Artifacts per Run (`outputs/runs/resnet18_1ch_{multiclass_clahe,multiclass_sanitized,binary_clahe}/`)

| Artifact | Purpose |
| --- | --- |
| `best_model.pt` | Best validation `macro_f1` checkpoint weights + metadata |
| `config_snapshot.json` | Exact architecture, dataset, hyperparameter, seed, and hardware snapshot |
| `history.csv` | Per-epoch train/val loss, accuracy, macro-F1, learning rate, and epoch time |
| `metrics_summary.json` | All core, NIDS, calibration, efficiency, confusion matrix, and top-confused-pair metrics |
| `per_class_report.csv` | Full per-class precision, recall, F1, FPR, FNR, ROC-AUC, PR-AUC, TPR@1%/0.1% FPR |
| `confusion_matrix.png` | Side-by-side raw counts and row-normalized (%) confusion matrices |
| `roc_pr_curves.png` | Per-class OvR ROC and Precision-Recall curves |
| `learning_curves.png` | Train vs. validation loss, Macro-F1, and accuracy diagnostics |
| `gradcam_grid.png` | 220-DPI TP / FP / FN Grad-CAM overlays with peak byte-offset crosshairs |
| `gradcam_localization/byte_offset_localization.json` | Complete 64-row Benign/Malware profiles, region summaries, Top-10 windows, per-family stats |
| `gradcam_localization/malicious_byte_offset_profile.png` | 220-DPI 1D byte-offset attribution curve + per-malware-family 64-row heatmap |
| `outputs/comparison_summary.csv` | Unified 9-run cross-architecture table (3 ResNet-18 + 6 TrafficConvNet-3L) |
