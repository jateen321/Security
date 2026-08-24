#!/usr/bin/env python3
"""
Stop hook — refuse to finish silently after measuring something.

Fires when Claude tries to end its turn. If diagnostics ran since findings.md
was last written, exit 2: stderr is fed back into Claude's context and the turn
continues instead of ending.

Loop safety: the payload carries `stop_hook_active`, which is true when Claude
is already responding to this hook. Blocking again in that state would loop
forever, so we clear the marker and allow the stop.
"""

import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARKER = os.path.join(BASE, ".claude", ".analysis-pending")
FINDINGS = os.path.join(BASE, "findings.md")


def clear_marker():
    try:
        os.remove(MARKER)
    except OSError:
        pass


def main():
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0

    if not os.path.exists(MARKER):
        return 0

    # Already re-prompted once this turn — clear and let the turn end, or we
    # would block forever.
    if payload.get("stop_hook_active"):
        clear_marker()
        return 0

    try:
        with open(MARKER, encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
    except OSError:
        lines = []

    # First line stamps findings.md's mtime as of the turn's first diagnostic.
    # If it has changed since, findings.md was updated and there is nothing to
    # nag about. Comparing mtimes directly does NOT work: this marker is
    # written by PostToolUse, so it is always newer than a file edited by the
    # same command.
    stamped = None
    if lines and lines[0].startswith("#findings_mtime "):
        try:
            stamped = float(lines[0].split(None, 1)[1])
        except (ValueError, IndexError):
            stamped = None
        lines = lines[1:]

    current = os.path.getmtime(FINDINGS) if os.path.exists(FINDINGS) else 0.0
    if stamped is not None and current != stamped:
        clear_marker()
        return 0

    commands = lines

    shown = "\n".join(f"    - {c}" for c in commands[-6:]) or "    (unrecorded)"
    n = len(commands)

    clear_marker()  # fire once per turn, not once per diagnostic

    sys.stderr.write(
        f"""findings.md has not been updated, but {n} diagnostic command(s) ran this turn:

{shown}

Before ending the turn, decide whether any of that produced a finding worth
recording in findings.md, and if so write it there now — with the measured
numbers and any caveat about what the measurement does not establish.

If a diagnostic CONTRADICTED something findings.md already claims, correcting
the existing section matters more than appending a new one.

If none of it rises to a finding, say so in one line and finish.
"""
    )
    return 2  # exit 2 => stderr goes back into Claude's context, turn continues


if __name__ == "__main__":
    sys.exit(main())
