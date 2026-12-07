"""Unit and integration tests for CV Technique 1:
Spatial Byte-to-Image Encoding, Header Sanitization, CLAHE Enhancement,
GLCM Texture Analysis, and Visual Comparison.
"""

from __future__ import annotations

import json
import re
import socket
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

# Ensure project and technique directories are importable
TESTS_DIR = Path(__file__).resolve().parent
TECHNIQUE_DIR = TESTS_DIR.parent
PROJECT_ROOT = TECHNIQUE_DIR.parent

for p in (str(PROJECT_ROOT), str(TECHNIQUE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from sanitize_and_encode import (  # noqa: E402
    DLT_EN10MB,
    DLT_LINUX_SLL,
    DLT_RAW,
    IPPROTO_TCP,
    IPPROTO_UDP,
    apply_clahe,
    bytes_to_image,
    group_packets_into_sessions,
    sanitize_packet,
    strip_l2_header,
)

OUTPUTS_DIR = config.OUTPUTS_DIR
MANIFEST_PATH = config.MANIFEST_PATH
GLCM_CSV_PATH = OUTPUTS_DIR / "glcm_features.csv"
GLCM_JSON_PATH = OUTPUTS_DIR / "glcm_summary.json"
FIGURES_DIR = config.FIGURES_DIR
DEEPTRAFFIC_DIR = Path(r"E:\Programming\DeepTraffic")

GLCM_FEATURES = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
]

EXPECTED_FIGURES = [
    "benign_vs_malware_grid.png",
    "intensity_histograms.png",
    "glcm_benign_vs_malware_distributions.png",
    "per_class_glcm_heatmap.png",
]


# ---------------------------------------------------------------------------
# Synthetic packet builders for unit tests
# ---------------------------------------------------------------------------


def _build_ipv4_l3(
    src_ip: str,
    dst_ip: str,
    proto: int,
    src_port: int,
    dst_port: int,
    payload: bytes,
    checksum: int = 0xABCD,
) -> tuple[bytes, bytes]:
    """Build synthetic IPv4 L3 packet (20B header + L4 header + payload).

    Returns (l3_bytes, l4_bytes).
    """
    if proto == IPPROTO_TCP:
        # Minimal 20-byte TCP header
        l4_hdr = struct.pack(
            "!HHIIBBHHH",
            src_port,
            dst_port,
            0x01020304,  # seq
            0x05060708,  # ack
            (5 << 4),  # data offset = 20B
            0x18,  # PSH + ACK
            0x4000,  # window
            0x1234,  # checksum
            0,  # urgent
        )
    elif proto == IPPROTO_UDP:
        udp_len = 8 + len(payload)
        l4_hdr = struct.pack("!HHHH", src_port, dst_port, udp_len, 0x5678)
    else:
        l4_hdr = b"\x08\x00\x00\x00\x00\x01\x00\x01"

    l4_bytes = l4_hdr + payload
    total_len = 20 + len(l4_bytes)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,  # version=4, IHL=5 (20B)
        0x00,  # DSCP/ECN
        total_len,
        0x1122,  # identification
        0x4000,  # flags/fragment offset
        64,  # TTL
        proto,
        checksum,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    return ip_hdr + l4_bytes, l4_bytes


def _build_eth_ipv4(
    dst_mac: bytes,
    src_mac: bytes,
    src_ip: str,
    dst_ip: str,
    proto: int,
    src_port: int,
    dst_port: int,
    payload: bytes,
    checksum: int = 0xABCD,
    vlan_tci: int | None = None,
) -> tuple[bytes, bytes]:
    """Build Ethernet (+ optional 802.1Q VLAN) + IPv4 + L4 packet."""
    l3_bytes, l4_bytes = _build_ipv4_l3(
        src_ip, dst_ip, proto, src_port, dst_port, payload, checksum=checksum
    )
    if vlan_tci is not None:
        eth_hdr = dst_mac + src_mac + struct.pack("!HHH", 0x8100, vlan_tci, 0x0800)
    else:
        eth_hdr = dst_mac + src_mac + struct.pack("!H", 0x0800)
    return eth_hdr + l3_bytes, l4_bytes


def _build_eth_ipv6(
    dst_mac: bytes,
    src_mac: bytes,
    src_ip: str,
    dst_ip: str,
    proto: int,
    src_port: int,
    dst_port: int,
    payload: bytes,
) -> tuple[bytes, bytes]:
    """Build Ethernet + IPv6 + L4 packet."""
    if proto == IPPROTO_TCP:
        l4_hdr = struct.pack(
            "!HHIIBBHHH",
            src_port,
            dst_port,
            0x11112222,
            0x33334444,
            (5 << 4),
            0x18,
            0x2000,
            0x9999,
            0,
        )
    else:
        l4_hdr = struct.pack("!HHHH", src_port, dst_port, 8 + len(payload), 0x7777)

    l4_bytes = l4_hdr + payload
    ip6_hdr = struct.pack(
        "!IHBB16s16s",
        (6 << 28) | 0x0012345,  # version=6, traffic class, flow label
        len(l4_bytes),
        proto,
        64,  # hop limit
        socket.inet_pton(socket.AF_INET6, src_ip),
        socket.inet_pton(socket.AF_INET6, dst_ip),
    )
    eth_hdr = dst_mac + src_mac + struct.pack("!H", 0x86DD)
    return eth_hdr + ip6_hdr + l4_bytes, l4_bytes


# ---------------------------------------------------------------------------
# 1. Unit tests: L2 stripping & L3 header sanitization
# ---------------------------------------------------------------------------


def test_ipv4_ethernet_stripping_and_sanitization() -> None:
    dst_mac = b"\xAA\xBB\xCC\xDD\xEE\xFF"
    src_mac = b"\x11\x22\x33\x44\x55\x66"
    src_ip = "192.168.77.88"
    dst_ip = "10.99.88.77"
    payload = b"PAYLOAD_IPV4_INTACT_1234567890"

    raw_pkt, l4_bytes = _build_eth_ipv4(
        dst_mac=dst_mac,
        src_mac=src_mac,
        src_ip=src_ip,
        dst_ip=dst_ip,
        proto=IPPROTO_TCP,
        src_port=54321,
        dst_port=443,
        payload=payload,
        checksum=0xBEEF,
    )

    stripped = strip_l2_header(raw_pkt, DLT_EN10MB)
    assert stripped is not None
    ip_ver, l3 = stripped
    assert ip_ver == 4
    assert len(l3) == len(raw_pkt) - 14
    assert dst_mac not in l3
    assert src_mac not in l3

    res = sanitize_packet(raw_pkt, DLT_EN10MB)
    assert res is not None
    _, san = res

    assert len(san) == len(raw_pkt) - 14
    assert dst_mac not in san
    assert src_mac not in san
    # IPv4 checksum (bytes 10..11) and src/dst IPs (bytes 12..19) must be zeroed
    assert san[10:12] == b"\x00\x00"
    assert san[12:16] == b"\x00\x00\x00\x00"
    assert san[16:20] == b"\x00\x00\x00\x00"
    assert socket.inet_aton(src_ip) not in san[:20]
    assert socket.inet_aton(dst_ip) not in san[:20]
    # L4 header + payload must remain completely intact
    assert san[20:] == l4_bytes
    assert payload in san[20:]


def test_ipv4_vlan_sll_and_raw_l2_stripping() -> None:
    dst_mac = b"\xDE\xAD\xBE\xEF\x01\x02"
    src_mac = b"\xFE\xED\xFA\xCE\x03\x04"
    payload = b"UDP_VLAN_PAYLOAD_OK"

    # 802.1Q VLAN-tagged Ethernet
    vlan_pkt, l4_bytes = _build_eth_ipv4(
        dst_mac=dst_mac,
        src_mac=src_mac,
        src_ip="172.16.5.6",
        dst_ip="8.8.8.8",
        proto=IPPROTO_UDP,
        src_port=12345,
        dst_port=53,
        payload=payload,
        checksum=0xCAFE,
        vlan_tci=0x0064,
    )
    res = sanitize_packet(vlan_pkt, DLT_EN10MB)
    assert res is not None
    _, san = res
    assert len(san) == len(vlan_pkt) - 18
    assert dst_mac not in san and src_mac not in san
    assert san[10:20] == b"\x00" * 10
    assert san[20:] == l4_bytes

    # Raw IP (DLT_RAW)
    l3_raw, l4_raw = _build_ipv4_l3(
        "10.1.2.3", "10.4.5.6", IPPROTO_UDP, 1111, 2222, b"RAW_IP_OK", checksum=0x4321
    )
    res_raw = sanitize_packet(l3_raw, DLT_RAW)
    assert res_raw is not None
    _, san_raw = res_raw
    assert san_raw[10:20] == b"\x00" * 10
    assert san_raw[20:] == l4_raw

    # Linux SLL (16-byte L2 header with ethertype at bytes 14..15)
    sll_hdr = b"\x00" * 14 + struct.pack("!H", 0x0800)
    res_sll = sanitize_packet(sll_hdr + l3_raw, DLT_LINUX_SLL)
    assert res_sll is not None
    _, san_sll = res_sll
    assert san_sll == san_raw


def test_ipv6_ethernet_stripping_and_sanitization() -> None:
    dst_mac = b"\xA1\xB2\xC3\xD4\xE5\xF6"
    src_mac = b"\x6F\x5E\x4D\x3C\x2B\x1A"
    src_ip6 = "2001:db8:abcd:1234::1111"
    dst_ip6 = "2001:db8:face:b00c::2222"
    payload = b"PAYLOAD_IPV6_INTACT_ABCDEF"

    raw_pkt, l4_bytes = _build_eth_ipv6(
        dst_mac=dst_mac,
        src_mac=src_mac,
        src_ip=src_ip6,
        dst_ip=dst_ip6,
        proto=IPPROTO_TCP,
        src_port=40000,
        dst_port=80,
        payload=payload,
    )

    res = sanitize_packet(raw_pkt, DLT_EN10MB)
    assert res is not None
    _, san = res

    assert len(san) == len(raw_pkt) - 14
    assert dst_mac not in san
    assert src_mac not in san
    # IPv6 src/dst IP (bytes 8..39) must be zeroed
    assert san[8:40] == b"\x00" * 32
    assert socket.inet_pton(socket.AF_INET6, src_ip6) not in san[:40]
    assert socket.inet_pton(socket.AF_INET6, dst_ip6) not in san[:40]
    # L4 header + payload intact
    assert san[40:] == l4_bytes
    assert payload in san[40:]


def test_non_ip_and_non_tcp_udp_dropped() -> None:
    # ARP frame (ethertype 0x0806)
    arp_pkt = b"\xff" * 6 + b"\x11" * 6 + struct.pack("!H", 0x0806) + b"\x00" * 28
    assert strip_l2_header(arp_pkt, DLT_EN10MB) is None
    assert sanitize_packet(arp_pkt, DLT_EN10MB) is None

    # ICMP over IPv4 (proto=1)
    icmp_pkt, _ = _build_eth_ipv4(
        b"\xAA" * 6, b"\xBB" * 6, "192.168.1.1", "192.168.1.2", 1, 0, 0, b"PING"
    )
    assert sanitize_packet(icmp_pkt, DLT_EN10MB) is None


# ---------------------------------------------------------------------------
# 2. Unit tests: Bidirectional 5-tuple session grouping
# ---------------------------------------------------------------------------


def test_bidirectional_5tuple_grouping_preserves_arrival_order() -> None:
    mac_a = b"\x01\x02\x03\x04\x05\x06"
    mac_b = b"\x0A\x0B\x0C\x0D\x0E\x0F"

    # Session 1: A:50000 <-> B:443 (TCP)
    pkt1_fwd, _ = _build_eth_ipv4(
        mac_b, mac_a, "192.168.1.10", "10.0.0.5", IPPROTO_TCP, 50000, 443, b"PKT1_FWD"
    )
    pkt2_rev, _ = _build_eth_ipv4(
        mac_a, mac_b, "10.0.0.5", "192.168.1.10", IPPROTO_TCP, 443, 50000, b"PKT2_REV"
    )
    pkt3_fwd, _ = _build_eth_ipv4(
        mac_b, mac_a, "192.168.1.10", "10.0.0.5", IPPROTO_TCP, 50000, 443, b"PKT3_FWD"
    )

    # Session 2: same endpoints/ports but UDP (must be distinct session)
    pkt_other, _ = _build_eth_ipv4(
        mac_b, mac_a, "192.168.1.10", "10.0.0.5", IPPROTO_UDP, 50000, 443, b"OTHER_UDP"
    )

    stream = [
        (DLT_EN10MB, pkt1_fwd),
        (DLT_EN10MB, pkt_other),
        (DLT_EN10MB, pkt2_rev),
        (DLT_EN10MB, pkt3_fwd),
    ]
    sessions = group_packets_into_sessions(stream, target_bytes=4096)
    assert len(sessions) == 2

    s1, s2 = sessions[0], sessions[1]
    assert s1.packet_count == 3
    assert s2.packet_count == 1

    # Verify exact arrival order inside merged bidirectional session
    _, san1 = sanitize_packet(pkt1_fwd, DLT_EN10MB)  # type: ignore[misc]
    _, san2 = sanitize_packet(pkt2_rev, DLT_EN10MB)  # type: ignore[misc]
    _, san3 = sanitize_packet(pkt3_fwd, DLT_EN10MB)  # type: ignore[misc]
    expected_concat = san1 + san2 + san3

    assert s1.sanitized_bytes == expected_concat
    assert s1.orig_byte_len == len(expected_concat)
    idx1 = s1.sanitized_bytes.index(b"PKT1_FWD")
    idx2 = s1.sanitized_bytes.index(b"PKT2_REV")
    idx3 = s1.sanitized_bytes.index(b"PKT3_FWD")
    assert idx1 < idx2 < idx3


# ---------------------------------------------------------------------------
# 3. Unit tests: Truncation & zero-padding (64x64 and 128x128)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("image_size", [64, 128])
def test_bytes_to_image_padding_and_truncation(image_size: int) -> None:
    target_len = image_size * image_size

    # Zero-padding case
    short_bytes = bytes((i % 251) + 1 for i in range(137))
    img_pad = bytes_to_image(short_bytes, image_size=image_size)
    assert img_pad.shape == (image_size, image_size)
    assert img_pad.dtype == np.uint8
    flat_pad = img_pad.ravel()
    assert np.array_equal(flat_pad[: len(short_bytes)], np.frombuffer(short_bytes, dtype=np.uint8))
    assert np.all(flat_pad[len(short_bytes) :] == 0)

    # Truncation case
    long_bytes = bytes((i * 7 + 3) % 256 for i in range(target_len + 500))
    img_trunc = bytes_to_image(long_bytes, image_size=image_size)
    assert img_trunc.shape == (image_size, image_size)
    assert img_trunc.dtype == np.uint8
    assert np.array_equal(
        img_trunc.ravel(), np.frombuffer(long_bytes[:target_len], dtype=np.uint8)
    )


# ---------------------------------------------------------------------------
# 4. Unit tests: CLAHE enhancement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("image_size", [64, 128])
def test_apply_clahe_output_contract_and_contrast_increase(image_size: int) -> None:
    # Construct low-contrast structured image with values tightly compressed in [100, 120]
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    low_contrast = (100 + ((xx + yy) % 21)).astype(np.uint8)

    out = apply_clahe(low_contrast, clip_limit=2.0, tile_grid_size=(8, 8))

    assert out.shape == (image_size, image_size)
    assert out.dtype == np.uint8
    assert np.all(np.isfinite(out))
    assert int(out.min()) >= 0 and int(out.max()) <= 255

    # Measurable contrast enhancement on low-contrast input
    in_std = float(np.std(low_contrast))
    out_std = float(np.std(out))
    in_range = int(low_contrast.max()) - int(low_contrast.min())
    out_range = int(out.max()) - int(out.min())

    assert not np.array_equal(out, low_contrast)
    assert out_std > in_std
    assert out_range > in_range


# ---------------------------------------------------------------------------
# 5. Integration tests: outputs/manifest.csv & generated PNGs
# ---------------------------------------------------------------------------


def _resolve_manifest_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return TECHNIQUE_DIR / p


def test_manifest_schema_classes_and_leakage_free_splits() -> None:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    df = pd.read_csv(MANIFEST_PATH)

    assert len(df) > 0
    for col in config.MANIFEST_COLUMNS:
        assert col in df.columns, f"Missing column {col} in manifest.csv"

    # All 20 USTC-TFC2016 classes: 10 Benign + 10 Malware
    benign_classes = set(df.loc[df["binary_label"] == "Benign", "class_name"].unique())
    malware_classes = set(df.loc[df["binary_label"] == "Malware", "class_name"].unique())
    assert len(benign_classes) == 10, f"Expected 10 Benign classes, got {len(benign_classes)}: {sorted(benign_classes)}"
    assert len(malware_classes) == 10, f"Expected 10 Malware classes, got {len(malware_classes)}: {sorted(malware_classes)}"
    assert benign_classes.isdisjoint(malware_classes)

    # Stratified splits present
    assert set(df["split"].unique()) == {"train", "val", "test"}
    for cls_name, grp in df.groupby("class_name"):
        assert set(grp["split"].unique()) == {"train", "val", "test"}, (
            f"Class {cls_name} missing one of train/val/test splits"
        )

    # Zero SHA-256 overlap across train/val/test (leakage-free)
    sha_regex = re.compile(r"^[0-9a-f]{64}$")
    assert df["sha256"].notna().all()
    assert df["sha256"].astype(str).str.match(sha_regex).all()

    train_hashes = set(df.loc[df["split"] == "train", "sha256"])
    val_hashes = set(df.loc[df["split"] == "val", "sha256"])
    test_hashes = set(df.loc[df["split"] == "test", "sha256"])

    assert len(train_hashes & val_hashes) == 0, "SHA-256 leakage between train and val!"
    assert len(train_hashes & test_hashes) == 0, "SHA-256 leakage between train and test!"
    assert len(val_hashes & test_hashes) == 0, "SHA-256 leakage between val and test!"


def test_manifest_pngs_exist_and_are_valid_64x64_grayscale_uint8() -> None:
    assert MANIFEST_PATH.exists()
    df = pd.read_csv(MANIFEST_PATH)

    # Verify every referenced sanitized_path and clahe_path exists on disk
    missing_paths: list[str] = []
    for row in df.itertuples(index=False):
        for col_val in (row.sanitized_path, row.clahe_path):
            p = _resolve_manifest_path(str(col_val))
            if not p.is_file():
                missing_paths.append(str(p))
                if len(missing_paths) >= 10:
                    break
        if len(missing_paths) >= 10:
            break
    assert not missing_paths, f"Missing PNG files referenced in manifest: {missing_paths}"

    # Decode and validate image dimensions, channels, and dtype across all 20 classes
    sampled = (
        df.groupby("class_name", group_keys=False)
        .apply(lambda g: g.sample(n=min(10, len(g)), random_state=42))
    )
    assert len(sampled) >= 200
    for row in sampled.itertuples(index=False):
        for col_val in (row.sanitized_path, row.clahe_path):
            p = _resolve_manifest_path(str(col_val))
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            assert img is not None, f"Failed to decode PNG: {p}"
            assert img.ndim == 2, f"Expected 1-channel grayscale image, got shape {img.shape} for {p}"
            assert img.shape == (64, 64), f"Expected (64, 64), got {img.shape} for {p}"
            assert img.dtype == np.uint8, f"Expected uint8, got {img.dtype} for {p}"


# ---------------------------------------------------------------------------
# 6. Integration tests: GLCM outputs & figures
# ---------------------------------------------------------------------------


def test_glcm_features_csv_and_summary_json() -> None:
    assert GLCM_CSV_PATH.exists(), f"Missing GLCM features CSV: {GLCM_CSV_PATH}"
    assert GLCM_JSON_PATH.exists(), f"Missing GLCM summary JSON: {GLCM_JSON_PATH}"

    gdf = pd.read_csv(GLCM_CSV_PATH)
    expected_cols = {
        "session_id",
        "binary_label",
        "class_name",
        "split",
        "variant",
        *GLCM_FEATURES,
    }
    assert expected_cols.issubset(set(gdf.columns))
    assert len(gdf) > 0
    assert set(gdf["variant"].unique()) == {"sanitized", "clahe"}
    assert gdf["class_name"].nunique() == 20
    assert set(gdf["binary_label"].unique()) == {"Benign", "Malware"}

    feat_matrix = gdf[GLCM_FEATURES].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(feat_matrix)), "Found NaN or Inf in glcm_features.csv!"

    with GLCM_JSON_PATH.open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    for top_key in ("metadata", "comparisons", "per_class_medians"):
        assert top_key in summary, f"Missing top-level key '{top_key}' in glcm_summary.json"

    for variant in ("sanitized", "clahe"):
        assert variant in summary["comparisons"]
        vcomp = summary["comparisons"][variant]
        assert vcomp["n_benign"] > 0 and vcomp["n_malware"] > 0
        for feat in GLCM_FEATURES:
            fstat = vcomp["features"][feat]
            for stat_key in ("mann_whitney_u", "p_value", "cohens_d"):
                assert np.isfinite(float(fstat[stat_key])), f"Non-finite {variant}.{feat}.{stat_key}"
            for grp_key in ("benign", "malware"):
                for sub_key in ("mean", "std", "median", "iqr"):
                    assert np.isfinite(float(fstat[grp_key][sub_key]))

        assert variant in summary["per_class_medians"]
        pcm = summary["per_class_medians"][variant]
        assert len(pcm) == 20
        for cls_name, entry in pcm.items():
            assert entry["binary_label"] in ("Benign", "Malware")
            for feat in GLCM_FEATURES:
                assert np.isfinite(float(entry[feat])), f"Non-finite median {variant}.{cls_name}.{feat}"


def test_generated_figures_exist_and_are_valid() -> None:
    assert FIGURES_DIR.exists(), f"Missing figures directory: {FIGURES_DIR}"
    for fname in EXPECTED_FIGURES:
        fpath = FIGURES_DIR / fname
        assert fpath.is_file(), f"Missing figure: {fpath}"
        assert fpath.stat().st_size > 10_000, f"Figure suspiciously small ({fpath.stat().st_size}B): {fpath}"
        img = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        assert img is not None, f"Could not decode figure PNG: {fpath}"
        h, w = img.shape[:2]
        assert h >= 400 and w >= 400, f"Figure resolution too low ({w}x{h}): {fpath}"


# ---------------------------------------------------------------------------
# 7. Integration test: DeepTraffic read-only integrity
# ---------------------------------------------------------------------------


def test_deeptraffic_repository_unmodified() -> None:
    assert DEEPTRAFFIC_DIR.exists()
    proc = subprocess.run(
        ["git", "-C", str(DEEPTRAFFIC_DIR), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git status failed: {proc.stderr}"
    assert proc.stdout.strip() == "", f"DeepTraffic repository was modified:\n{proc.stdout}"
