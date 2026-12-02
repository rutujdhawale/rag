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

# Keep tests offline: a real TAVILY_API_KEY in .env would offer the web_search tool to the
# fake models. load_dotenv never overrides a variable that is already set, so this wins.
os.environ["TAVILY_API_KEY"] = ""
