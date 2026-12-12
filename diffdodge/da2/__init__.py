"""Shared DA2 model identifiers."""

import hashlib

BASE_SHA = "base:" + hashlib.sha256(b"Depth-Anything-V2-Metric-Indoor-Small-hf").hexdigest()[:16]
