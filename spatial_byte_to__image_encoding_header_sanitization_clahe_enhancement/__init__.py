"""CV Technique 1: Spatial Byte-to-Image Encoding, Header Sanitization & CLAHE Enhancement."""

from .extract_archives import ClassPcapSource, prepare_dataset_pcaps
from .sanitize_and_encode import (
    SessionRecord,
    apply_clahe,
    bytes_to_image,
    group_packets_into_sessions,
    iter_pcap_packets,
    reconstruct_sessions_from_pcap,
    sanitize_packet,
    strip_l2_header,
)

__all__ = [
    "ClassPcapSource",
    "SessionRecord",
    "prepare_dataset_pcaps",
    "strip_l2_header",
    "sanitize_packet",
    "iter_pcap_packets",
    "group_packets_into_sessions",
    "reconstruct_sessions_from_pcap",
    "bytes_to_image",
    "apply_clahe",
]
