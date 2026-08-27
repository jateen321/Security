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
import re
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARKER = os.path.join(BASE, ".claude", ".analysis-pending")
SNAPSHOT = os.path.join(BASE, ".claude", ".findings-snapshot")
FINDINGS = os.path.join(BASE, "findings.md")

_BOILERPLATE = ("cd ", "export ", "echo ", "set ", "source ", "mkdir ", "ls ")

# Lines inside a heredoc that are never the point of the diagnostic.
_SCRIPT_NOISE = ("import ", "from ", "sys.path", "warnings.", "@", "def ",
                 "class ", "try:", "else:", "pass", "return")

# `cmd <<'EOF'`, `cmd <<EOF`, `cmd <<-"EOF"` — the delimiter is what ends it.
_HEREDOC = re.compile(r"<<-?\s*[\'\"]?([A-Za-z_][A-Za-z0-9_]*)[\'\"]?")


def _heredoc_body(lines):
    """
    The lines inside the first heredoc, or None if the command opens none.

    Every diagnostic in this project is `python - <<'PY' ... PY`, so the first
    line is always the invocation. Summarising it produced reminders that read
    `python3 - <<'PYEOF'` and named nothing that was measured.
    """
    for index, line in enumerate(lines):
        match = _HEREDOC.search(line)
        if not match:
            continue
        delimiter = match.group(1)
        body = []
        for following in lines[index + 1:]:
            if following.strip() == delimiter:
                break
            body.append(following)
        return body
    return None


def _first_meaningful(lines, noise):
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or line.startswith('"""'):
            continue
        if any(line.startswith(prefix) for prefix in noise):
            continue
        return line[:120]
    return None


def _summarise(command):
    """
    The line that best says what a command measured, for the Stop reminder.

    Prefers the heredoc body when there is one, because the shell line that
    opens a heredoc describes the interpreter and not the measurement.
    """
    lines = command.strip().splitlines()
    body = _heredoc_body(lines)
    if body:
        inside = _first_meaningful(body, _SCRIPT_NOISE)
        if inside:
            return inside
    return _first_meaningful(lines, _BOILERPLATE) or lines[0][:120]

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
