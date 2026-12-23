# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
import pytest


@pytest.fixture(autouse=True)
def private_queue(tmp_path, monkeypatch):
    """No test may touch the user's queue or its configuration."""
    monkeypatch.setenv("ZGEN_QUEUE", str(tmp_path / "queue"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
