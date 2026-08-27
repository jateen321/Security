#!/usr/bin/env python3
"""
PostToolUse[Bash] hook — flag that a diagnostic ran.

Claude Code pipes the tool call to us as JSON on stdin. If the command looks
like analysis against the model or the dataset, drop a marker file. The Stop
hook later compares that marker's mtime against findings.md to decide whether
a measurement was taken but never written down.

This deliberately does NOT try to judge whether a result is interesting — a
shell script has no way to know that. It only records "measuring happened".
"""

import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARKER = os.path.join(BASE, ".claude", ".analysis-pending")
SNAPSHOT = os.path.join(BASE, ".claude", ".findings-snapshot")
FINDINGS = os.path.join(BASE, "findings.md")

_BOILERPLATE = ("cd ", "export ", "echo ", "set ", "source ", "mkdir ", "ls ")


def _summarise(command):
    """First line that actually does something, for the Stop reminder."""
    for line in command.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if any(line.startswith(b) for b in _BOILERPLATE):
            continue
        return line[:120]
    return command.strip().splitlines()[0][:120]

# Substrings that indicate a command is probing the model or the dataset,
# rather than routine file/git work.
ANALYSIS_SIGNALS = (
    "ids_model.pth",
    "KDDTrain+",
    "KDDTest+",
    "feature_columns.pkl",
    "label_encoder.pkl",
    "build_model",
    "load_and_preprocess",
    "classify",
    "predict",
    "softmax",
    "evaluate.py",
    "train.py",
    "/api/export",
    "/api/stats",
    "feature_extractor",
)


def main():
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # malformed input is not our problem — never block on it

    command = (payload.get("tool_input") or {}).get("command", "")
    if not command:
        return 0

    if not any(sig in command for sig in ANALYSIS_SIGNALS):
        return 0

    # Record what was run, so the Stop hook can show it in the reminder.
    # Skip pure-boilerplate lines (cd, exports, echo) — the first line of a
    # command is almost always `cd`, which tells the reader nothing.
    try:
        os.makedirs(os.path.dirname(MARKER), exist_ok=True)

        # On the first diagnostic of a turn, stamp findings.md's current mtime.
        # The Stop hook compares against this to detect whether findings.md
        # CHANGED, rather than comparing timestamps directly — a PostToolUse
        # marker is always newer than a file edited by the same command, so an
        # ordering comparison can never see that update.
        if not os.path.exists(MARKER):
            stamp = os.path.getmtime(FINDINGS) if os.path.exists(FINDINGS) else 0.0
            with open(MARKER, "w", encoding="utf-8") as fh:
                fh.write(f"#findings_mtime {stamp!r}\n")

            # Also snapshot the content. An mtime says findings.md changed; it
            # cannot say whether an existing section was corrected or a new one
            # was appended, and appending is what quietly happens instead of
            # editing. git diff cannot answer it either, because this project
            # commits during a turn, so by Stop time the diff is empty.
            try:
                with open(FINDINGS, encoding="utf-8") as src:
                    content = src.read()
            except OSError:
                content = ""
            with open(SNAPSHOT, "w", encoding="utf-8") as fh:
                fh.write(content)

        with open(MARKER, "a", encoding="utf-8") as fh:
            fh.write(_summarise(command) + "\n")
    except OSError:
        pass  # a hook must never break the session

    return 0


if __name__ == "__main__":
    sys.exit(main())
