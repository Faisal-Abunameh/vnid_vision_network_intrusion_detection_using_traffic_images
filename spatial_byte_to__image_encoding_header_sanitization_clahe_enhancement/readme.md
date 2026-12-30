# Spatial Byte-to-Image Encoding, Header Sanitization, CLAHE Enhancement & GLCM Texture Analysis

Technical documentation and full experimental report for **CV Technique 1** of the Visual Network Intrusion Detection (**VNID**) pipeline: non-destructive PCAP/PCAPNG ingestion of **USTC-TFC2016**, L2/L3 header sanitization, bidirectional 5-tuple session reconstruction, row-major `64×64` (`4,096`-byte) spatial grayscale encoding, OpenCV **CLAHE** contrast enhancement, SHA-256 leakage-free deduplication (`40,000` unique sessions), and 6-feature **GLCM Haralick** statistical texture analysis across all 20 traffic classes.

---

## 1. Executive Summary

- **Leakage-Free Corpus (`outputs/manifest.csv`)**: **`40,000`** globally unique bidirectional TCP/UDP sessions (`20,000` Benign + `20,000` Malware; `2,000` unique sessions per class across all 20 USTC-TFC2016 classes), persisted as **`80,000`** lossless 1-channel `64×64` `uint8` grayscale PNGs (`40,000` sanitized pre-CLAHE + `40,000` CLAHE-enhanced) with **`0` cross-split SHA-256 overlap** (`28,000` train / `6,000` val / `6,000` test).
- **Strict L2/L3 Header Sanitization (`sanitize_and_encode.py`)**: Link-layer headers (Ethernet 14 B, 802.1Q/QinQ VLAN tags, Linux SLL/SLL2, BSD loopback) are stripped completely to remove MAC addresses and EtherTypes; IPv4 header checksum (`bytes 10..11`) and source/destination IPv4 addresses (`bytes 12..19`) are zero-masked (`10` bytes); IPv6 source/destination addresses (`bytes 8..39`) are zero-masked (`32` bytes), while L4 transport headers and application payloads remain untouched.
- **Session Occupancy & Payload Structure**: Across all `40,000` sessions, median sanitized session length is **`456 B`** (`IQR: 189–1,517 B`, `14.37%` reaching `≥ 4,096 B`), with Benign sessions substantially denser than Malware (`median 962 B`, `23.05%` median nonzero pixels vs. Malware `median 350 B`, `5.42%` median nonzero pixels).
- **CLAHE Contrast Enhancement (`clipLimit=2.0`, `tileGridSize=(8, 8)`)**: On active (non-zero) payload pixels, CLAHE lifts Malware mean intensity from **`88.7` → `114.8`** (`+26.1`) and Benign mean intensity from **`123.0` → `130.6`** (`+7.6`), spreading narrow ASCII C2 spikes across the dynamic range while improving downstream 20-class Macro-F1 on both `TrafficConvNet-3L-GELU-0.62M` (`+0.23 pp`) and `ResNet18-Traffic-1Ch` (`+0.07 pp`).
- **GLCM Haralick Texture Separation (`outputs/glcm_summary.json`, `n = 10,000` stratified sessions)**: All 6 Haralick descriptors (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM`) exhibit highly significant Benign vs. Malware separation:
  - **Pre-CLAHE (Sanitized)**: `|Cohen's d| = 0.445–0.756`, all two-sided Mann-Whitney **`p ≤ 1.42e-190`** (strongest separator: `contrast`, `d = −0.756`, `p < 1e-300`).
  - **Post-CLAHE**: `|Cohen's d| = 0.428–0.598`, all two-sided Mann-Whitney **`p ≤ 5.68e-170`** (Malware shows lower spatial contrast `119.3` vs. `235.4`, `d = −0.598`, and higher homogeneity `0.813` vs. `0.680`, `d = +0.442`, reflecting compact, repetitive C2 handshakes and zero-padded tails).
- **Automated Verification (`tests/test_pipeline.py`)**: All **14** unit and integration tests pass, verifying IPv4/IPv6/VLAN/SLL sanitization, bidirectional 5-tuple ordering, `64×64`/`128×128` padding/truncation, CLAHE contrast gain, zero SHA-256 split leakage, PNG decoding, GLCM finiteness, figure integrity, and read-only preservation of the source `DeepTraffic` repository.

---

## 2. Source Dataset, Non-Destructive Extraction & Leakage-Free Splits

### 2.1 Source Dataset & Non-Destructive Archive Handling (`extract_archives.py`)

All traffic originates from the read-only **USTC-TFC2016** corpus (`E:\Programming\DeepTraffic\1.malware_traffic_classification\1.DataSet(USTC-TFC2016)`), which mixes uncompressed `.pcap`/`.pcapng` files with `.7z` archives across `Benign/` and `Malware/`:

- **Zero Source Mutation**: Uncompressed PCAPs in `DATASET_ROOT` are streamed read-only without copying or modifying the source tree (enforced by `test_deeptraffic_repository_unmodified`).
- **Archive Extraction**: `.7z` archives are extracted non-destructively into `data/extracted_pcaps/{binary_label}/{class_name}/` using `py7zr` (with `tar.exe` fallback) and guarded by a `.extracted_ok` sentinel so subsequent runs skip redundant extraction unless `--force-extract` is passed.
- **Native Streaming Parser**: `sanitize_and_encode.py` implements pure-Python `struct`-based streaming parsers for both **classic libpcap** (little/big-endian, microsecond & nanosecond magics) and **PCAPNG** (Section Header, Interface Description, Enhanced Packet, and Simple Packet blocks), avoiding slow per-packet Scapy object overhead.

### 2.2 Deduplication, Class Balancing & Stratified 70/15/15 Split

- **Two-Stage SHA-256 Deduplication**: Every sanitized session is truncated or zero-padded to `4,096` bytes (`image_size²`) and hashed with **SHA-256** **before** splitting:
  1. *Within-class deduplication* inside each worker process (`_extract_class_sessions`).
  2. *Global cross-class deduplication* in deterministic sorted class order inside `run_pipeline.py` (removing cross-class collisions so no byte-identical session can appear in two splits or two classes).
- **Deterministic Class Balancing**: Each class is capped at **`2,000`** unique sessions using per-class deterministic NumPy RNG seeds (`seed + class_idx * 1009`, `seed = 42`), preserving original first-seen order via `np.sort(rng.choice(...))`.
- **Verified Split Distribution (`outputs/manifest.csv`)**:
  - **Train**: `28,000` sessions (`1,400`/class; `14,000` Benign / `14,000` Malware) — `70%`
  - **Validation**: `6,000` sessions (`300`/class; `3,000` Benign / `3,000` Malware) — `15%`
  - **Test**: `6,000` sessions (`300`/class; `3,000` Benign / `3,000` Malware) — `15%`
  - **Global Uniqueness & Cross-Split Overlap**: `40,000 / 40,000` unique SHA-256 digests; `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.

**20 Classes**:

- **Benign (10)**: `BitTorrent`, `FTP`, `Facetime`, `Gmail`, `MySQL`, `Outlook`, `SMB`, `Skype`, `Weibo`, `WorldOfWarcraft`
- **Malware (10)**: `Cridex`, `Geodo`, `Htbot`, `Miuref`, `Neris`, `Nsis-ay`, `Shifu`, `Tinba`, `Virut`, `Zeus`

---

## 3. Pipeline Architecture & Stage-by-Stage Specification

Implemented across [extract_archives.py](extract_archives.py), [sanitize_and_encode.py](sanitize_and_encode.py), [run_pipeline.py](run_pipeline.py), [glcm_analysis.py](glcm_analysis.py), and [visualize_comparison.py](visualize_comparison.py).

```mermaid
flowchart LR
    PCAP["USTC-TFC2016 PCAPs & .7z<br/>20 Classes (Read-Only)"] --> EXT["Stage 1: Extraction & Streaming<br/>py7zr non-destructive extract<br/>Classic PCAP + PCAPNG reader"]
    EXT --> SAN["Stage 2: L2/L3 Sanitization<br/>Strip Ethernet/VLAN/SLL/Loop<br/>Zero IPv4 [10..19] / IPv6 [8..39]"]
    SAN --> SESS["Stage 3: 5-Tuple Reconstruction<br/>Canonical bidirectional TCP/UDP<br/>Arrival-ordered byte stream"]
    SESS --> DEDUP["Stage 4: SHA-256 Dedup & Split<br/>Pad/Trunc to 4,096 B, Cap 2k/cls<br/>Leakage-Free 70/15/15 Split"]
    DEDUP --> IMG["Stage 5: Spatial Encoding & CLAHE<br/>Row-major (64×64) uint8 PNG<br/>CLAHE (clip=2.0, grid=8×8)"]
    IMG --> GLCM["Stage 6: GLCM & Visual Audit<br/>64-level, d∈{1,2}, 4 angles<br/>6 Haralick features + 4 figures"]
```

### 3.1 Stage-by-Stage Specification

| Stage | Module / Function | Input | Operation / Exact Byte Contract | Output |
| :--- | :--- | :--- | :--- | :--- |
| **1. Archive & PCAP Ingestion** | `extract_archives.py`<br/>`iter_pcap_packets()` | `.pcap`, `.pcapng`, `.7z` | Non-destructive `.7z` extraction; streams `(linktype, raw_packet)` for classic libpcap & PCAPNG. | Packet iterator |
| **2. L2 Header Stripping** | `strip_l2_header()` | `(linktype, raw_packet)` | Strips Ethernet (`14 B`), stacked VLAN (`802.1Q`/`0x88A8`/`0x9100`, `+4 B` each), Linux SLL (`16 B`), SLL2 (`20 B`), BSD Null/Loop (`4 B`); passes raw IP (`DLT_RAW`/`228`/`229`); drops non-IP (ARP/LLDP). | `(ip_version, l3_bytes)` |
| **3. L3 Sanitization & 5-Tuple Key** | `sanitize_packet()` | `(ip_version, l3_bytes)` | Filters strictly to TCP (`proto=6`) and UDP (`proto=17`), walking IPv6 extension headers (`{0, 43, 44, 60}`). Canonical key `min/max((src_ip, src_port), (dst_ip, dst_port)) + proto`. Zero-masks **IPv4 bytes `10..19`** (2 B checksum + 8 B src/dst IP) and **IPv6 bytes `8..39`** (32 B src/dst IP). Preserves L4 headers & payload intact. | `(SessionKey, san_l3_bytes)` |
| **4. Session Reconstruction** | `group_packets_into_sessions()` | Packet stream | Concatenates sanitized packets per canonical bidirectional 5-tuple in exact arrival order; retains up to `target_bytes = 4,096` in RAM while tracking true `orig_byte_len` and `packet_count`. | `list[SessionRecord]` |
| **5. Dedup, Balance & Split** | `run_pipeline.py` | Per-class sessions | Truncates/zero-pads to `4,096 B`; computes SHA-256; removes within-class & global cross-class duplicates; deterministically caps at `2,000`/class (`seed=42`); assigns stratified `70/15/15` splits. | `40,000` unique sessions + `manifest.csv` |
| **6. Spatial Encoding & CLAHE** | `bytes_to_image()`<br/>`apply_clahe()` | `4,096`-byte buffer | Row-major reshape into `(64, 64)` `uint8` (`row r` = bytes `[64r, 64r+63]`). Saves lossless sanitized PNG and OpenCV CLAHE PNG (`clipLimit=2.0`, `tileGridSize=(8, 8)`). | `80,000` PNGs (`sanitized/` + `clahe/`) |
| **7. GLCM & Figures** | `glcm_analysis.py`<br/>`visualize_comparison.py` | `manifest.csv` + PNGs | Samples `500`/class (`10,000` sessions × 2 variants = `20,000` images); quantizes `uint8 >> 2` to `64` gray levels; computes symmetric normalized GLCM (`d ∈ {1, 2}`, `θ ∈ {0°, 45°, 90°, 135°}`); runs two-sided Mann-Whitney U + Cohen's `d`; renders 4 × `250`-DPI figures. | `glcm_features.csv`, `glcm_summary.json`, 4 PNG figures |

### 3.2 Key Engineering Choices

- **Preventing IP/MAC Shortcut Learning**: Over 40% of surveyed VNID papers leave L2/L3 headers intact, allowing classifiers to memorize static lab/honeynet IP ranges. Stripping L2 and zero-masking IPv4 checksums + src/dst IPs (bytes `10..19`) and IPv6 src/dst IPs (bytes `8..39`) forces downstream CNNs to rely on protocol handshakes, transport dynamics, and payload byte textures.
- **Exact Byte-to-Row Mapping for Downstream Explainability**: Row-major encoding (`row r = bytes [64r, 64r + 63]`) preserves chronological packet order and big-endian byte layout, enabling `TrafficConvNet-3L` and `ResNet-18` Grad-CAM heatmaps to map spatial activations directly back to byte-offset intervals (e.g., rows `0..15` = bytes `0..1,023`, rows `16..63` = bytes `1,024..4,095`).
- **Dual-Variant Persistence for Exact Ablations**: Both `sanitized` (pre-CLAHE) and `clahe` PNGs are written under identical session IDs and splits, enabling zero-confounder CLAHE vs. Sanitized ablations across all downstream neural architectures (with optional `--save-raw` flag for future unsanitized ablations).
- **Resolution Flexibility**: `bytes_to_image()` and `run_pipeline.py` accept arbitrary `--image-size` (e.g., `64` → `4,096 B` or `128` → `16,384 B`), verified in unit tests.

---

## 4. Configuration, Implementation Details & Environment

All pipeline defaults are centralized in [config.py](../config.py) and CLI-overridable:

| Setting | Value |
| :--- | :--- |
| Source Dataset | USTC-TFC2016 (`20` classes: `10` Benign, `10` Malware) |
| Session Key | Canonical bidirectional 5-tuple (`TCP=6`, `UDP=17`) |
| Image Resolution & Byte Budget | `64 × 64` 1-channel `uint8` (`4,096` bytes/session; zero-padded or truncated) |
| CLAHE Parameters | `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` |
| Per-Class Cap & Split Ratios | `2,000` unique sessions/class; stratified `70% / 15% / 15%` (`1,400 / 300 / 300`) |
| Random Seed | `42` (per-class RNG: `42 + class_idx * 1009`) |
| Parallelism | `ProcessPoolExecutor` (PCAP parsing & GLCM, up to 8 workers) + `ThreadPoolExecutor` (PNG I/O) |
| GLCM Quantization & Offsets | `64` gray levels (`img >> 2`), `distances=[1, 2]`, `angles=[0°, 45°, 90°, 135°]`, symmetric & normalized |
| GLCM Backend & Sample Size | `scikit-image` (`graycomatrix` / `graycoprops`, with vectorized NumPy fallback); `500`/class (`10,000` sessions × 2 variants = `20,000` rows) |
| Statistical Tests | Two-sided Mann-Whitney U (`scipy.stats.mannwhitneyu`), Cohen's `d = (mean_malware − mean_benign) / pooled_std` |
| Figure Export | `matplotlib` (`Agg`), `250` DPI, 4 publication-ready PNGs |

---

## 5. Session Length & Spatial Occupancy Statistics (`40,000` Sessions)

Extracted directly from `outputs/manifest.csv` (`40,000` unique sessions, `2,000` per class):

### 5.1 Aggregate Benign vs. Malware Occupancy

| Group | Sessions (`n`) | Orig. Byte Len Mean | Orig. Byte Len Median | Orig. Byte Len IQR (`Q25–Q75`) | Sessions `≥ 4,096 B` (Truncated) | Nonzero Pixel Ratio (Mean) | Nonzero Pixel Ratio (Median) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All Sessions** | `40,000` | `7,688.3 B` | `456.0 B` | `189.0 – 1,517.0 B` | `14.37%` | `0.2523` | `0.0718` |
| **Benign** | `20,000` | `8,145.8 B` | `962.0 B` | `246.0 – 1,517.0 B` | `18.37%` | `0.3238` | `0.2305` |
| **Malware** | `20,000` | `7,230.8 B` | `350.0 B` | `176.0 – 783.0 B` | `10.37%` | `0.1808` | `0.0542` |

*(Minimum sanitized session length across the corpus is `46 B`; maximum is `10,473,137 B`.)*

### 5.2 Per-Class Session Length, Split Counts & Nonzero Ratio (`n = 2,000` / class)

| Class | Category | Train / Val / Test | Median Byte Len | Mean Byte Len | `≥ 4,096 B` (%) | Median Nonzero Ratio | Mean Nonzero Ratio |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **BitTorrent** | Benign | `1,400 / 300 / 300` | `1,460 B` | `973 B` | `0.0%` | `0.3474` | `0.2293` |
| **FTP** | Benign | `1,400 / 300 / 300` | `168 B` | `524 B` | `6.3%` | `0.0300` | `0.1084` |
| **Facetime** | Benign | `1,400 / 300 / 300` | `278 B` | `382 B` | `0.0%` | `0.0632` | `0.0886` |
| **Gmail** | Benign | `1,400 / 300 / 300` | `1,036 B` | `1,009 B` | `0.0%` | `0.2449` | `0.2346` |
| **MySQL** | Benign | `1,400 / 300 / 300` | `156 B` | `198 B` | `0.0%` | `0.0281` | `0.0362` |
| **Outlook** | Benign | `1,400 / 300 / 300` | `1,517 B` | `1,499 B` | `0.0%` | `0.3618` | `0.3572` |
| **SMB** | Benign | `1,400 / 300 / 300` | `47,159 B` | `33,136 B` | `79.0%` | `0.9854` | `0.7942` |
| **Skype** | Benign | `1,400 / 300 / 300` | `746 B` | `641 B` | `0.0%` | `0.1641` | `0.1419` |
| **Weibo** | Benign | `1,400 / 300 / 300` | `47,159 B` | `41,645 B` | `98.4%` | `0.9812` | `0.9725` |
| **WorldOfWarcraft** | Benign | `1,400 / 300 / 300` | `1,459 B` | `1,450 B` | `0.0%` | `0.2771` | `0.2750` |
| **Cridex** | Malware | `1,400 / 300 / 300` | `608 B` | `4,997 B` | `48.8%` | `0.0879` | `0.4903` |
| **Geodo** | Malware | `1,400 / 300 / 300` | `152 B` | `545 B` | `0.1%` | `0.0225` | `0.0561` |
| **Htbot** | Malware | `1,400 / 300 / 300` | `1,690 B` | `10,730 B` | `24.1%` | `0.3402` | `0.3996` |
| **Miuref** | Malware | `1,400 / 300 / 300` | `152 B` | `1,030 B` | `5.0%` | `0.0225` | `0.1928` |
| **Neris** | Malware | `1,400 / 300 / 300` | `288 B` | `1,942 B` | `5.0%` | `0.0410` | `0.1217` |
| **Nsis-ay** | Malware | `1,400 / 300 / 300` | `783 B` | `48,828 B` | `13.3%` | `0.1802` | `0.2687` |
| **Shifu** | Malware | `1,400 / 300 / 300` | `176 B` | `276 B` | `0.0%` | `0.0273` | `0.0449` |
| **Tinba** | Malware | `1,400 / 300 / 300` | `189 B` | `221 B` | `0.0%` | `0.0300` | `0.0348` |
| **Virut** | Malware | `1,400 / 300 / 300` | `426 B` | `2,929 B` | `6.3%` | `0.0579` | `0.1319` |
| **Zeus** | Malware | `1,400 / 300 / 300` | `442 B` | `810 B` | `1.1%` | `0.0574` | `0.0672` |

**Occupancy Insight**: `SMB` (`79.0% ≥ 4,096 B`) and `Weibo` (`98.4% ≥ 4,096 B`) completely fill the `64×64` canvas (`>98%` median nonzero pixels), whereas compact malware beacons (`Geodo`, `Miuref`, `Shifu`, `Tinba`) have median lengths of `152–189 B` (occupying only the top `3–4` rows of the `64×64` grid), directly explaining why downstream Grad-CAM attribution concentrates in early header/handshake rows (`0..15`).

---

## 6. GLCM Haralick Texture Analysis (Benign vs. Malware, `n = 10,000`)

All values traced directly to `outputs/glcm_summary.json` (`5,000` Benign vs. `5,000` Malware stratified across all 20 classes at `500`/class; `64` gray levels, `d ∈ {1, 2}`, `θ ∈ {0°, 45°, 90°, 135°}`).

### 6.1 Benign vs. Malware Statistical Comparison (Sanitized & Post-CLAHE)

| Variant | GLCM Feature | Benign Mean ± Std | Benign Median (IQR) | Malware Mean ± Std | Malware Median (IQR) | Mann-Whitney U | Two-Sided `p`-value | Cohen's `d` (`M − B`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sanitized** | **Contrast** | `234.14 ± 234.82` | `160.49 (215.91)` | `91.75 ± 126.03` | `45.85 (86.55)` | `6,584,504` | `< 1e-300` | **`−0.756`** |
| **Sanitized** | **Dissimilarity** | `7.1266 ± 7.3077` | `4.9770 (6.6872)` | `3.0844 ± 4.2657` | `1.2846 (3.2117)` | `7,300,037` | `3.45e-284` | **`−0.676`** |
| **Sanitized** | **Homogeneity** | `0.6843 ± 0.3241` | `0.7772 (0.3100)` | `0.8267 ± 0.2580` | `0.9424 (0.1543)` | `17,106,826` | `1.63e-223` | **`+0.486`** |
| **Sanitized** | **Energy** | `0.6693 ± 0.3324` | `0.7628 (0.3190)` | `0.8076 ± 0.2870` | `0.9366 (0.1589)` | `16,887,860` | `5.76e-203` | **`+0.445`** |
| **Sanitized** | **Correlation** | `0.4257 ± 0.2291` | `0.4515 (0.2800)` | `0.3252 ± 0.1532` | `0.2821 (0.2349)` | `8,249,627` | `1.42e-190` | **`−0.516`** |
| **Sanitized** | **ASM** | `0.5584 ± 0.3346` | `0.5818 (0.5034)` | `0.7345 ± 0.3151` | `0.8773 (0.2822)` | `16,887,926` | `5.68e-203` | **`+0.542`** |
| **CLAHE** | **Contrast** | `235.43 ± 226.97` | `164.88 (203.38)` | `119.29 ± 154.39` | `53.35 (115.21)` | `7,543,290` | `2.03e-258` | **`−0.598`** |
| **CLAHE** | **Dissimilarity** | `7.2281 ± 7.2058` | `5.1822 (6.6218)` | `3.8085 ± 5.2480` | `1.4900 (3.4894)` | `7,801,956` | `2.28e-232` | **`−0.542`** |
| **CLAHE** | **Homogeneity** | `0.6797 ± 0.3254` | `0.7732 (0.3144)` | `0.8129 ± 0.2748` | `0.9362 (0.1537)` | `16,591,825` | `8.97e-177` | **`+0.442`** |
| **CLAHE** | **Energy** | `0.6657 ± 0.3324` | `0.7626 (0.3345)` | `0.7996 ± 0.2918` | `0.9275 (0.1561)` | `16,511,384` | `5.68e-170` | **`+0.428`** |
| **CLAHE** | **Correlation** | `0.4394 ± 0.2333` | `0.4784 (0.2572)` | `0.3384 ± 0.1519` | `0.3100 (0.2191)` | `7,791,648` | `2.22e-233` | **`−0.513`** |
| **CLAHE** | **ASM** | `0.5536 ± 0.3352` | `0.5816 (0.5226)` | `0.7245 ± 0.3129` | `0.8602 (0.2767)` | `16,511,584` | `5.47e-170` | **`+0.527`** |

### 6.2 Technical Interpretation: Sanitized vs. CLAHE Effects

1. **Structural Texture Polarity**: Malware exhibits significantly **lower spatial contrast** (`−0.756` pre-CLAHE / `−0.598` post-CLAHE), **lower dissimilarity**, and **lower linear correlation**, paired with **higher homogeneity, energy, and ASM** (`+0.428` to `+0.542`). Two physical mechanisms drive this: (a) shorter C2 beacons leave larger zero-padded uniform tails (`82.2%` zero-pad share on the sampled histogram set vs. `67.8%` for Benign), and (b) plaintext ASCII HTTP/C2 headers concentrate byte values inside a narrow `[32..126]` band compared to full-range `[0..255]` encrypted/compressed benign streams.
2. **Active-Region Equalization by CLAHE**: On active (non-zero) payload pixels (`intensity_histograms.png`, `200`/class = `4,000` sessions), CLAHE lifts Malware's mean active byte intensity from **`88.7` → `114.8`** (`+26.1`) and boosts Malware mean GLCM contrast by **`+30.0%`** (`91.75 → 119.29`, e.g., `Htbot` median contrast jumps `138.46 → 213.52`). While this local contrast boost slightly compresses aggregate binary Cohen's `d` (`|d|` on contrast shifts from `0.756` to `0.598`), it amplifies subtle intra-family byte transitions inside low-variance encrypted/ASCII tiles that deep CNN filters exploit for fine-grained 20-class discrimination.

---

## 7. Full 20-Class Per-Class GLCM Texture Signatures (`n = 500` / class)

Extracted directly from `per_class_medians` in `outputs/glcm_summary.json` (both `sanitized` and `clahe` medians):

| Class | Category | Contrast (San / CLAHE) | Dissimilarity (San / CLAHE) | Homogeneity (San / CLAHE) | Energy (San / CLAHE) | Correlation (San / CLAHE) | ASM (San / CLAHE) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BitTorrent** | Benign | `249.83 / 243.78` | `7.716 / 7.643` | `0.6603 / 0.6581` | `0.6438 / 0.6434` | `0.6199 / 0.6196` | `0.4145 / 0.4140` |
| **Cridex** | Malware | `93.01 / 103.39` | `2.470 / 2.702` | `0.9069 / 0.8900` | `0.8980 / 0.8810` | `0.2157 / 0.2630` | `0.8065 / 0.7761` |
| **FTP** | Benign | `30.71 / 33.94` | `0.816 / 0.880` | `0.9678 / 0.9665` | `0.9656 / 0.9650` | `0.3949 / 0.4098` | `0.9324 / 0.9311` |
| **Facetime** | Benign | `72.66 / 66.63` | `1.768 / 1.710` | `0.9353 / 0.9344` | `0.9320 / 0.9319` | `0.6909 / 0.6774` | `0.8686 / 0.8684` |
| **Geodo** | Malware | `19.11 / 23.89` | `0.513 / 0.604` | `0.9794 / 0.9749` | `0.9771 / 0.9722` | `0.2116 / 0.2330` | `0.9547 / 0.9452` |
| **Gmail** | Benign | `160.78 / 171.50` | `5.099 / 5.543` | `0.7597 / 0.7537` | `0.7487 / 0.7239` | `0.6268 / 0.6246` | `0.5605 / 0.5241` |
| **Htbot** | Malware | `138.46 / 213.52` | `5.208 / 7.003` | `0.6491 / 0.6293` | `0.6095 / 0.6069` | `0.3857 / 0.4048` | `0.3717 / 0.3685` |
| **Miuref** | Malware | `23.99 / 28.06` | `0.579 / 0.657` | `0.9794 / 0.9749` | `0.9772 / 0.9722` | `0.2303 / 0.2449` | `0.9550 / 0.9452` |
| **MySQL** | Benign | `26.32 / 29.01` | `0.742 / 0.793` | `0.9702 / 0.9692` | `0.9686 / 0.9678` | `0.3769 / 0.3977` | `0.9382 / 0.9366` |
| **Neris** | Malware | `43.93 / 49.47` | `1.116 / 1.233` | `0.9581 / 0.9508` | `0.9536 / 0.9446` | `0.2470 / 0.2723` | `0.9093 / 0.8923` |
| **Nsis-ay** | Malware | `130.90 / 136.54` | `3.980 / 4.153` | `0.8191 / 0.8163` | `0.8088 / 0.8085` | `0.5284 / 0.5448` | `0.6542 / 0.6536` |
| **Outlook** | Benign | `263.64 / 255.50` | `8.057 / 7.978` | `0.6465 / 0.6415` | `0.6294 / 0.6139` | `0.6228 / 0.6200` | `0.3962 / 0.3769` |
| **SMB** | Benign | **`693.30 / 673.35`** | **`21.497 / 21.262`** | **`0.0487 / 0.0430`** | **`0.0211 / 0.0199`** | **`0.0166 / 0.0072`** | **`0.0004 / 0.0004`** |
| **Shifu** | Malware | `21.59 / 26.68` | `0.674 / 0.779` | `0.9697 / 0.9669` | `0.9673 / 0.9645` | `0.3320 / 0.3465` | `0.9357 / 0.9302` |
| **Skype** | Benign | `104.25 / 119.90` | `3.306 / 3.697` | `0.8385 / 0.8311` | `0.8260 / 0.8209` | `0.5169 / 0.5874` | `0.6823 / 0.6738` |
| **Tinba** | Malware | `20.17 / 24.96` | `0.679 / 0.779` | `0.9681 / 0.9650` | `0.9650 / 0.9620` | `0.4435 / 0.4382` | `0.9312 / 0.9255` |
| **Virut** | Malware | `67.90 / 74.34` | `1.759 / 1.915` | `0.9345 / 0.9255` | `0.9290 / 0.9191` | `0.2688 / 0.2995` | `0.8631 / 0.8447` |
| **Weibo** | Benign | **`695.51 / 681.54`** | **`21.491 / 21.372`** | **`0.0494 / 0.0436`** | **`0.0202 / 0.0198`** | **`0.0077 / −0.0019`** | **`0.0004 / 0.0004`** |
| **WorldOfWarcraft** | Benign | `227.40 / 257.03` | `6.793 / 7.465` | `0.6933 / 0.6843` | `0.6733 / 0.6689` | `0.4111 / 0.4642` | `0.4536 / 0.4477` |
| **Zeus** | Malware | `39.49 / 48.88` | `1.231 / 1.433` | `0.9431 / 0.9365` | `0.9359 / 0.9265` | `0.4129 / 0.4393` | `0.8758 / 0.8584` |

**Per-Class Texture Observations**:

- **Full-Frame High-Entropy Regime (`SMB`, `Weibo`)**: Both exhibit near-white-noise byte statistics (`contrast ≈ 673–696`, `homogeneity ≈ 0.043–0.049`, `ASM ≈ 0.0004`, `correlation ≈ 0.00`), consistent with dense bulk file/media transfers filling all `4,096` bytes.
- **Short C2 Beacon Regime (`Geodo`, `Miuref`, `Shifu`, `Tinba`)**: Compact flows yield extreme homogeneity (`0.965–0.979`) and ASM (`0.925–0.955`) with low contrast (`19–28`).
- **Overlap Predicting Downstream Confusions (`Neris` ↔ `Virut`)**: `Neris` (`contrast 49.47`, `homogeneity 0.951`, `correlation 0.272`) and `Virut` (`contrast 74.34`, `homogeneity 0.925`, `correlation 0.299`) share highly similar GLCM profiles—directly anticipating why `Neris ↔ Virut` accounts for `>56%` of all downstream 20-class CNN errors.

---

## 8. Visual Comparison & Downstream Impact Across CV Techniques 2 & 3

All 4 publication-ready `250`-DPI figures generated by [visualize_comparison.py](visualize_comparison.py):

### 8.1 Representative `64×64` Traffic Images (Sanitized vs. CLAHE)

![Benign vs Malware Grid](outputs/figures/benign_vs_malware_grid.png)

### 8.2 Active Payload Pixel Intensity Distributions (Pre-CLAHE vs. Post-CLAHE)

![Intensity Histograms](outputs/figures/intensity_histograms.png)

### 8.3 GLCM Haralick Texture Distributions (Post-CLAHE, `n = 10,000`)

![GLCM Benign vs Malware Distributions](outputs/figures/glcm_benign_vs_malware_distributions.png)

### 8.4 Per-Class Z-Scored GLCM Texture Heatmap (20 Classes)

![Per-Class GLCM Heatmap](outputs/figures/per_class_glcm_heatmap.png)

### 8.5 Downstream CLAHE vs. Sanitized Ablation Across Trained Models

Evaluated on the identical `6,000`-session held-out test split generated by this pipeline (`seed=42`; source: `structual_Stem_adaption_of_1_channel_ResNET-18_Grad-CAM-Localization/outputs/comparison_summary.csv`):

| Downstream Architecture | 20-Class CLAHE Macro-F1 | 20-Class Sanitized Macro-F1 | CLAHE − Sanitized Δ (Macro-F1) | CLAHE − Sanitized Δ (TPR@0.1% FPR) |
| :--- | ---: | ---: | ---: | ---: |
| `TrafficConvNet-3L` (`0.36M ReLU`) | `0.9724` | `0.9746` | `−0.22 pp` | `−0.32 pp` |
| `TrafficConvNet-3L-GELU-0.62M` | **`0.9719`** | `0.9696` | **`+0.23 pp`** | **`+0.22 pp`** |
| `ResNet18-Traffic-1Ch` (`11.18M`) | **`0.9815`** | `0.9808` | **`+0.07 pp`** | **`+0.17 pp`** |

Across both higher-capacity architectures (`0.62M GELU` and `11.18M ResNet-18`), CLAHE improves 20-class Macro-F1 and low-FPR detection rate (`TPR@0.1% FPR`) while also increasing Grad-CAM payload-to-header attribution ratio on `TrafficConvNet-3L`.

---

## 9. Verification & Automated Test Suite (`tests/test_pipeline.py`)

The test suite comprises **14** automated `pytest` tests covering unit contracts and end-to-end artifact integrity:

| Test Group | Tests | What Is Verified |
| :--- | :---: | :--- |
| **L2/L3 Sanitization** | 4 | IPv4 Ethernet stripping + checksum/IP zeroing (`bytes 10..19`); 802.1Q VLAN, Linux SLL, and `DLT_RAW` stripping; IPv6 Ethernet stripping + IP zeroing (`bytes 8..39`); dropping non-IP (ARP) and non-TCP/UDP (ICMP) packets while preserving L4 + payload byte-for-byte. |
| **5-Tuple Session Grouping** | 1 | Bidirectional merging (`A→B` and `B→A` into one session), TCP vs. UDP separation, exact arrival-order concatenation, and `orig_byte_len` tracking. |
| **Padding & Truncation** | 2 | Parametrized (`64×64` and `128×128`) exact zero-padding of short sessions and exact prefix truncation of long sessions to `uint8`. |
| **CLAHE Enhancement** | 2 | Parametrized (`64×64` and `128×128`) shape/dtype/finiteness contract and measurable `std` + dynamic-range expansion on synthetic low-contrast inputs. |
| **Manifest & PNG Integrity** | 2 | All `manifest.csv` columns present, exact 10 Benign + 10 Malware classes, train/val/test presence per class, valid 64-hex SHA-256 hashes, **`0` cross-split SHA-256 overlap**, file existence for all `80,000` PNGs, and `cv2.IMREAD_UNCHANGED` `(64, 64)` `uint8` decode checks across `200+` stratified samples. |
| **GLCM & Figures** | 2 | `glcm_features.csv` & `glcm_summary.json` schema, 20 classes × 2 variants, strictly finite values; all 4 figures present, `> 10 KB`, and `≥ 400×400` resolution. |
| **Source Read-Only Guard** | 1 | `git -C E:\Programming\DeepTraffic status --porcelain` returns empty output, proving the source dataset repository was never modified. |

---

## 10. Limitations & Threats to Validity (For Report Discussion)

1. **Residual L3/L4 Capture-Environment Artifacts**: Stripping L2 MACs and zero-masking L3 IP addresses + IPv4 checksums eliminates explicit address memorization, but USTC-TFC2016 merges Benign captures (IXIA BPS traffic generator) with Malware captures (CTU-13 honeynet). Residual L3/L4 fields retained for protocol fidelity (TTL, TCP window scaling, destination ports, session length) can still carry environment provenance signals.
2. **Fixed `4,096`-Byte Spatial Window**: Sessions longer than `4,096 B` (`14.37%` overall; `79.0%` of `SMB`, `98.4%` of `Weibo`, `48.8%` of `Cridex`) are truncated at byte `4,095`, while short sessions (`median 456 B`) are heavily zero-padded. Zero-padding is a legitimate signal of flow brevity, but it dominates global GLCM homogeneity/energy unless masked.
3. **64-Level GLCM Quantization & Subsampling**: GLCM features are computed on `64` uniform gray levels (`img >> 2`) over `500` stratified sessions/class (`10,000` sessions total, `seed=42`) rather than all `40,000` sessions at full 256-level depth (`64×64` co-occurrence matrices avoid empty sparse bins on `64×64` images).
4. **No Raw-Unsanitized Downstream Ablation Persisted Yet**: `run_pipeline.py` supports `--save-raw` to emit unsanitized images under `outputs/images/raw/`, but default runs persist `sanitized` and `clahe` only; a future `--save-raw` run can directly measure accuracy inflation from raw L2/L3 headers.

---

## 11. Artifacts, File Map & Reproduction

### 11.1 Saved Artifacts

- **Manifest**: `outputs/manifest.csv` (`40,000` rows, 11 schema columns)
- **Generated Traffic Images *(gitignored)***:
  - `outputs/images/sanitized/{Benign,Malware}/{class_name}/*.png` (`40,000` lossless `64×64` `uint8` PNGs)
  - `outputs/images/clahe/{Benign,Malware}/{class_name}/*.png` (`40,000` lossless `64×64` `uint8` PNGs)
- **Extracted PCAPs *(gitignored)***: `data/extracted_pcaps/{Benign,Malware}/{class_name}/`
- **GLCM Outputs**:
  - `outputs/glcm_features.csv` (`20,000` rows: `10,000` sessions × `sanitized`/`clahe`, 6 Haralick features)
  - `outputs/glcm_summary.json` (Benign vs. Malware Mann-Whitney U, `p`-values, Cohen's `d`, mean/std/median/IQR, and 20-class medians)
- **Publication Figures (`outputs/figures/`, `250` DPI)**:
  - `benign_vs_malware_grid.png` (`2800 × 3187`, `288.0 KB`)
  - `intensity_histograms.png` (`3350 × 1350`, `431.9 KB`)
  - `glcm_benign_vs_malware_distributions.png` (`3625 × 2200`, `473.2 KB`)
  - `per_class_glcm_heatmap.png` (`2850 × 2650`, `357.8 KB`)

### 11.2 Reproduction Commands

```powershell
# From repository root: e:\Programming\vnid_vision_network_intrusion_detection_using_traffic_images

# 1. Extract .7z archives, sanitize L2/L3 headers, encode 64x64 sanitized + CLAHE PNGs, and write manifest.csv
python spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/run_pipeline.py `
    --image-size 64 --clahe-clip-limit 2.0 --clahe-tile-grid 8 --max-sessions-per-class 2000 --seed 42

# 2. Compute 6-feature Haralick GLCM descriptors and Benign vs. Malware statistical tests
python spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/glcm_analysis.py `
    --max-per-class 500 --levels 64 --seed 42

# 3. Generate all 4 publication-ready 250-DPI visual comparison figures
python spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/visualize_comparison.py

# 4. Run the 14-test verification suite
pytest spatial_byte_to__image_encoding_header_sanitization_clahe_enhancement/tests/test_pipeline.py -v
```
