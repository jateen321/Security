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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from findings_sections import parse_sections, similar_sections  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARKER = os.path.join(BASE, ".claude", ".analysis-pending")
SNAPSHOT = os.path.join(BASE, ".claude", ".findings-snapshot")
FINDINGS = os.path.join(BASE, "findings.md")

# Share of a new section's rarity-weighted vocabulary that must already appear
# in one existing section before the append is worth questioning.
#
# Measured against this file rather than picked. Scoring all 20 sections
# against each other, the top-match scores cluster at 0.22-0.44 and then jump
# to 0.50 for section 19 against section 7 — the one pairing that genuinely
# restates ground already covered. The threshold sits in that gap, so it fires
# on 1 of 20 rather than 6 of 20 (which is what 0.40 gave). A reminder that
# fires on a third of turns is a reminder nobody reads.
SIMILARITY = float(os.environ.get("IDS_FINDINGS_SIMILARITY", "0.48"))


def clear_marker():
    for path in (MARKER, SNAPSHOT):
        try:
            os.remove(path)
        except OSError:
            pass


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def _append_only_sections():
    """
    (new_section_numbers, an_existing_section_was_edited).

    Compares the snapshot taken at the turn's first diagnostic against the file
    now. Editing an existing section is the outcome we want and is never
    questioned; appending is the one worth a second look.
    """
    before = {n: b for n, _, b in parse_sections(_read(SNAPSHOT))}
    after = {n: b for n, _, b in parse_sections(_read(FINDINGS))}
    new = {n for n in after if n not in before}
    edited = any(before[n] != after[n] for n in after if n in before)
    return new, edited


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
        # findings.md was written this turn. Ask a different question: was an
        # existing section corrected, or was a new one appended next to one
        # that already covers the same ground?
        new_sections, edited = _append_only_sections()
        if edited or not new_sections:
            clear_marker()
            return 0

        hits = similar_sections(_read(FINDINGS), new_sections, SIMILARITY)
        if not hits:
            clear_marker()
            return 0

        listed = "\n".join(
            f"    - section {num} ({score:.2f} overlap): {title}"
            for score, num, title in hits[:3]
        )
        added = ", ".join(sorted(new_sections, key=lambda n: int(n)))
        clear_marker()
        sys.stderr.write(
            f"""findings.md gained section(s) {added} this turn, and existing
section(s) already cover similar ground:

{listed}

findings.md is append-only in practice, and it should not be. Before ending
the turn, check whether the new material belongs *inside* one of those
sections — especially if it refines, qualifies, or contradicts what that
section already claims. A correction folded into the section it corrects is
worth more than a new section a reader has to reconcile against the old one.

If the new section really is a separate finding, keep it, add a cross-
reference from the related section, and say in one line why it stands alone.
"""
        )
        return 2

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
