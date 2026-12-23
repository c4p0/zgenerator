# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""`zgenerator.serve` with a fake network, on the CPU: the queue can be tested without a GPU."""

import sys
import time

import torch

from zgenerator import models, serve


class Net(torch.nn.Module):
    def forward(self, x):
        time.sleep(DELAY)
        return x[:, :, 0] + 3


DELAY = float(sys.argv[1]) if len(sys.argv) > 1 else 0
torch.set_num_threads(1)
models.load_vda = lambda device: Net()
sys.exit(serve.main())
