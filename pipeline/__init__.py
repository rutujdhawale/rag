"""
pipeline/__init__.py
"""

import sys

# On Windows, optional PyTorch audio/vision C-extensions often have missing MSVC DLLs
# (error 0xc0000139 / WinError 127) when transformers searches optional submodules.
# Explicitly prevent transformers from pulling broken optional dependencies.
if sys.platform == "win32":
    if "torchvision" not in sys.modules:
        sys.modules["torchvision"] = None
    if "torchaudio" not in sys.modules:
        sys.modules["torchaudio"] = None
