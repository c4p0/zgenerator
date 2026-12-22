# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
import nuke
import zgen_nuke

nuke.menu("Nodes").addMenu("zgenerator").addCommand("ZGen", "zgen_nuke.create()")
