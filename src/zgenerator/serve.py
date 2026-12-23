# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Child process of the queue: runs `zgen` for each line that it receives: {"args": [...], "maps": [...]}.

PyTorch and the models stay loaded between shots. It ends at the first error, so that nothing
damaged is carried over to the next shot.
"""

from __future__ import annotations

import json
import signal
import sys
import traceback

from . import cli, system


def main() -> int:
    # If the queue is killed, this must not go on by itself with a shot that others may take.
    if not system.end_with_parent():
        return 1
    try:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        system.listen()
        from . import media, pipeline

        pipeline.KEEP = {}
        for line in sys.stdin:
            try:
                task = json.loads(line)
                media.ALIASES = [(here, queued) for queued, here in task.get("maps", [])]
                code = cli.main(task["args"])
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
            except Exception as e:  # noqa: BLE001  reported by the queue
                traceback.print_exc()
                print(f"Error: {type(e).__name__}: {e}", file=sys.stderr)
                code = 1
            system.free_memory()
            print(f"\n@zgen-end {code}", flush=True)
            if code:
                return code
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
