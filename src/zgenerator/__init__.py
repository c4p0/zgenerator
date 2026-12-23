# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
import os
import sys

if sys.platform == "darwin":  # before PyTorch: what the GPU of Apple cannot do is done by the CPU
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

__version__ = "0.4.8"
