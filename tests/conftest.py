"""
tests/conftest.py

Global test configuration and Windows DLL safeguards.
"""

import sys
import os

if sys.platform == "win32":
    if "torchvision" not in sys.modules:
        sys.modules["torchvision"] = None
    if "torchaudio" not in sys.modules:
        sys.modules["torchaudio"] = None

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

try:
    import faiss
except Exception:
    pass
