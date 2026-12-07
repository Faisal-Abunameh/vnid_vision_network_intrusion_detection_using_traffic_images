"""Fast PCAP/PCAPNG parsing, L2/L3 header sanitization, 5-tuple session reconstruction,
spatial byte-to-image encoding, and OpenCV CLAHE enhancement.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator

import cv2
import numpy as np

# Common libpcap Link-Layer Header Types (DLT)
DLT_NULL = 0
DLT_EN10MB = 1
DLT_RAW_ALT = 12
DLT_RAW = 101
DLT_LOOP = 108
DLT_LINUX_SLL = 113
DLT_IPV4 = 228
DLT_IPV6 = 229
DLT_LINUX_SLL2 = 276

# Ethertypes
ETH_P_IP = 0x0800
ETH_P_IPV6 = 0x86DD
VLAN_ETHERTYPES = (0x8100, 0x88A8, 0x9100)

# Transport protocols for 5-tuple sessions
IPPROTO_TCP = 6
IPPROTO_UDP = 17

# IPv6 extension headers to walk past to find L4
IPV6_EXT_HEADERS = {0, 43, 44, 60}

SessionKey = tuple[tuple[bytes, int], tuple[bytes, int], int]


@dataclass
class SessionRecord:
    """Reconstructed bidirectional 5-tuple session."""

    key: SessionKey
    sanitized_bytes: bytes
    orig_byte_len: int
    packet_count: int
    raw_bytes: bytes | None = None


def _iter_classic_pcap(fh: BinaryIO, magic: bytes) -> Iterator[tuple[int, bytes]]:
    """Stream (linktype, raw_packet_bytes) from a classic libpcap file."""
    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
        endian = "<"
    elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
        endian = ">"
    else:
        raise ValueError(f"Unrecognized PCAP magic: {magic.hex()}")

    rest_hdr = fh.read(20)
    if len(rest_hdr) < 20:
        return
    # version_major(H), version_minor(H), thiszone(i), sigfigs(I), snaplen(I), network(I)
    _, _, _, _, _, linktype = struct.unpack(f"{endian}HHiIII", rest_hdr)
    pkt_hdr_struct = struct.Struct(f"{endian}IIII")
    read = fh.read

    while True:
        hdr = read(16)
        if len(hdr) < 16:
            break
        _, _, incl_len, _ = pkt_hdr_struct.unpack(hdr)
        if incl_len == 0:
            continue
        pkt = read(incl_len)
        if len(pkt) < incl_len:
            break
        yield linktype, pkt


def _iter_pcapng(fh: BinaryIO) -> Iterator[tuple[int, bytes]]:
    """Stream (linktype, raw_packet_bytes) from a PCAPNG file."""
    fh.seek(0)
    endian = "<"
    interfaces: list[int] = []
    read = fh.read

    while True:
        block_hdr = read(8)
        if len(block_hdr) < 8:
            break

        # Section Header Block (0x0a0d0d0a) is palindromic and determines endianness
        if block_hdr[:4] == b"\x0a\x0d\x0d\x0a":
            bom = read(4)
            if len(bom) < 4:
                break
            if bom == b"\x4d\x3c\x2b\x1a":
                endian = "<"
            elif bom == b"\x1a\x2b\x3c\x4d":
                endian = ">"
            else:
                raise ValueError(f"Invalid PCAPNG byte-order magic: {bom.hex()}")
            block_total_len = struct.unpack(f"{endian}I", block_hdr[4:8])[0]
            remaining = block_total_len - 12
            if remaining < 0:
                break
            fh.seek(remaining, 1)
            interfaces = []
            continue

        block_type, block_total_len = struct.unpack(f"{endian}II", block_hdr)
        body_len = block_total_len - 12
        if body_len < 0:
            break
        body = read(body_len)
        trailer = read(4)
        if len(body) < body_len or len(trailer) < 4:
            break

        if block_type == 0x00000001:  # Interface Description Block (IDB)
            if len(body) >= 2:
                linktype = struct.unpack_from(f"{endian}H", body, 0)[0]
                interfaces.append(linktype)
        elif block_type == 0x00000006:  # Enhanced Packet Block (EPB)
            if len(body) >= 20:
                iface_id, _, _, cap_len, _ = struct.unpack_from(
                    f"{endian}IIIII", body, 0
                )
                linktype = (
                    interfaces[iface_id]
                    if iface_id < len(interfaces)
                    else DLT_EN10MB
                )
                pkt = body[20 : 20 + cap_len]
                if len(pkt) == cap_len:
                    yield linktype, pkt
        elif block_type == 0x00000003:  # Simple Packet Block (SPB)
            if len(body) >= 4:
                linktype = interfaces[0] if interfaces else DLT_EN10MB
                yield linktype, body[4:]


def iter_pcap_packets(pcap_path: Path | str) -> Iterator[tuple[int, bytes]]:
    """Yield `(linktype, raw_packet_bytes)` from a PCAP or PCAPNG file."""
    path = Path(pcap_path)
    with path.open("rb") as fh:
        magic = fh.read(4)
        if len(magic) < 4:
            return
        if magic == b"\x0a\x0d\x0d\x0a":
            yield from _iter_pcapng(fh)
        else:
            yield from _iter_classic_pcap(fh, magic)


def strip_l2_header(
    raw_packet: bytes, linktype: int = DLT_EN10MB
) -> tuple[int, bytes] | None:
    """Strip L2 link-layer header (MACs, VLAN tags, SLL) and return `(ip_version, l3_bytes)`.

    Returns None for non-IP packets (e.g. ARP, LLDP) or truncated frames.
    """
    pkt_len = len(raw_packet)
    if pkt_len == 0:
        return None

    if linktype == DLT_EN10MB:
        if pkt_len < 14:
            return None
        ethertype = (raw_packet[12] << 8) | raw_packet[13]
        offset = 14
        while ethertype in VLAN_ETHERTYPES:
            if pkt_len < offset + 4:
                return None
            ethertype = (raw_packet[offset + 2] << 8) | raw_packet[offset + 3]
            offset += 4
        if ethertype == ETH_P_IP:
            return 4, raw_packet[offset:]
        if ethertype == ETH_P_IPV6:
            return 6, raw_packet[offset:]
        return None

    if linktype in (DLT_RAW, DLT_RAW_ALT, DLT_IPV4, DLT_IPV6):
        version = raw_packet[0] >> 4
        if version in (4, 6):
            return version, raw_packet
        return None

    if linktype == DLT_LINUX_SLL:
        if pkt_len < 16:
            return None
        ethertype = (raw_packet[14] << 8) | raw_packet[15]
        offset = 16
        while ethertype in VLAN_ETHERTYPES:
            if pkt_len < offset + 4:
                return None
            ethertype = (raw_packet[offset + 2] << 8) | raw_packet[offset + 3]
            offset += 4
        if ethertype == ETH_P_IP:
            return 4, raw_packet[offset:]
        if ethertype == ETH_P_IPV6:
            return 6, raw_packet[offset:]
        return None

    if linktype == DLT_LINUX_SLL2:
        if pkt_len < 20:
            return None
        ethertype = (raw_packet[0] << 8) | raw_packet[1]
        offset = 20
        while ethertype in VLAN_ETHERTYPES:
            if pkt_len < offset + 4:
                return None
            ethertype = (raw_packet[offset + 2] << 8) | raw_packet[offset + 3]
            offset += 4
        if ethertype == ETH_P_IP:
            return 4, raw_packet[offset:]
        if ethertype == ETH_P_IPV6:
            return 6, raw_packet[offset:]
        return None

    if linktype in (DLT_NULL, DLT_LOOP):
        if pkt_len < 5:
            return None
        l3 = raw_packet[4:]
        version = l3[0] >> 4
        if version in (4, 6):
            return version, l3
        return None

    return None


def sanitize_packet(
    raw_packet: bytes, linktype: int = DLT_EN10MB
) -> tuple[SessionKey, bytes] | None:
    """Strip L2 header, extract canonical bidirectional 5-tuple, and zero-mask L3 IPs/checksum.

    - IPv4: strips L2, zero-masks header checksum (bytes 10..11) and src/dst IP (bytes 12..19).
    - IPv6: strips L2, zero-masks src/dst IP (bytes 8..39).
    - Only TCP (6) and UDP (17) packets are returned.
    """
    stripped = strip_l2_header(raw_packet, linktype)
    if stripped is None:
        return None

    ip_version, l3 = stripped
    l3_len = len(l3)

    if ip_version == 4:
        if l3_len < 20 or (l3[0] >> 4) != 4:
            return None
        ihl = (l3[0] & 0x0F) * 4
        if ihl < 20 or l3_len < ihl + 4:
            return None

        proto = l3[9]
        if proto != IPPROTO_TCP and proto != IPPROTO_UDP:
            return None

        src_ip = l3[12:16]
        dst_ip = l3[16:20]
        src_port = (l3[ihl] << 8) | l3[ihl + 1]
        dst_port = (l3[ihl + 2] << 8) | l3[ihl + 3]

        ep1 = (src_ip, src_port)
        ep2 = (dst_ip, dst_port)
        key: SessionKey = (ep1, ep2, proto) if ep1 <= ep2 else (ep2, ep1, proto)

        san = bytearray(l3)
        san[10:20] = b"\x00" * 10  # bytes 10..11 checksum + bytes 12..19 src/dst IP
        return key, bytes(san)

    if ip_version == 6:
        if l3_len < 40 or (l3[0] >> 4) != 6:
            return None

        proto = l3[6]
        l4_offset = 40
        while proto in IPV6_EXT_HEADERS:
            if proto == 44:  # Fragment header (fixed 8 bytes)
                if l3_len < l4_offset + 8:
                    return None
                proto = l3[l4_offset]
                l4_offset += 8
            else:
                if l3_len < l4_offset + 2:
                    return None
                next_proto = l3[l4_offset]
                hdr_len = (l3[l4_offset + 1] + 1) * 8
                l4_offset += hdr_len
                if l3_len < l4_offset:
                    return None
                proto = next_proto

        if proto != IPPROTO_TCP and proto != IPPROTO_UDP:
            return None
        if l3_len < l4_offset + 4:
            return None

        src_ip = l3[8:24]
        dst_ip = l3[24:40]
        src_port = (l3[l4_offset] << 8) | l3[l4_offset + 1]
        dst_port = (l3[l4_offset + 2] << 8) | l3[l4_offset + 3]

        ep1 = (src_ip, src_port)
        ep2 = (dst_ip, dst_port)
        key = (ep1, ep2, proto) if ep1 <= ep2 else (ep2, ep1, proto)

        san = bytearray(l3)
        san[8:40] = b"\x00" * 32  # bytes 8..39 src/dst IPv6
        return key, bytes(san)

    return None


def group_packets_into_sessions(
    packets: Iterable[tuple[int, bytes]],
    target_bytes: int = 4096,
    keep_raw: bool = False,
) -> list[SessionRecord]:
    """Group `(linktype, raw_packet)` stream into bidirectional 5-tuple sessions.

    Preserves packet arrival order within each session and preserves first-seen
    session order. Only retains up to `target_bytes` in memory per session while
    tracking the full `orig_byte_len`.
    """
    # key -> [san_buf, orig_byte_len, pkt_count, raw_buf_or_None]
    sessions: dict[SessionKey, list] = {}

    for linktype, raw_pkt in packets:
        result = sanitize_packet(raw_pkt, linktype)
        if result is None:
            continue
        key, san_pkt = result
        entry = sessions.get(key)
        if entry is None:
            san_buf = bytearray(san_pkt[:target_bytes])
            raw_buf = bytearray(raw_pkt[:target_bytes]) if keep_raw else None
            sessions[key] = [san_buf, len(san_pkt), 1, raw_buf]
        else:
            san_buf = entry[0]
            if len(san_buf) < target_bytes:
                need = target_bytes - len(san_buf)
                san_buf.extend(san_pkt[:need])
            entry[1] += len(san_pkt)
            entry[2] += 1
            if keep_raw:
                raw_buf = entry[3]
                if len(raw_buf) < target_bytes:
                    need_raw = target_bytes - len(raw_buf)
                    raw_buf.extend(raw_pkt[:need_raw])

    records: list[SessionRecord] = []
    for key, (san_buf, orig_len, pkt_count, raw_buf) in sessions.items():
        records.append(
            SessionRecord(
                key=key,
                sanitized_bytes=bytes(san_buf),
                orig_byte_len=orig_len,
                packet_count=pkt_count,
                raw_bytes=bytes(raw_buf) if raw_buf is not None else None,
            )
        )
    return records


def reconstruct_sessions_from_pcap(
    pcap_path: Path | str,
    target_bytes: int = 4096,
    keep_raw: bool = False,
) -> list[SessionRecord]:
    """Read a PCAP/PCAPNG file and return reconstructed sanitized bidirectional sessions."""
    return group_packets_into_sessions(
        iter_pcap_packets(pcap_path),
        target_bytes=target_bytes,
        keep_raw=keep_raw,
    )


def bytes_to_image(session_bytes: bytes, image_size: int = 64) -> np.ndarray:
    """Truncate or zero-pad a byte sequence to `image_size * image_size` and reshape to uint8 2D."""
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")
    target_len = image_size * image_size
    if len(session_bytes) >= target_len:
        buf = session_bytes[:target_len]
    else:
        buf = session_bytes + b"\x00" * (target_len - len(session_bytes))
    return np.frombuffer(buf, dtype=np.uint8).reshape((image_size, image_size)).copy()


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply OpenCV CLAHE to a 2D uint8 grayscale traffic image."""
    if image.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    return clahe.apply(image)
