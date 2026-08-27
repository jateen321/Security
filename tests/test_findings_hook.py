"""
The findings.md hooks: do they fire when they should, and stay quiet otherwise?

A hook that nags on every turn gets ignored, so the quiet cases are tested as
carefully as the loud ones. Both hooks are driven the way Claude Code drives
them — a JSON payload on stdin, and the exit code is the answer.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

HOOKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     ".claude", "hooks")
sys.path.insert(0, HOOKS)

from findings_sections import parse_sections, similar_sections, tokens  # noqa: E402
from track_analysis import _summarise  # noqa: E402

_SECTION = """
## {n}. {title}

{body}
"""


def _doc(*sections):
    return "# Findings\n\n" + "".join(_SECTION.format(**s) for s in sections)


class SectionParsingTests(unittest.TestCase):
    def test_only_numbered_headings_become_sections(self):
        text = _doc({"n": 1, "title": "First", "body": "alpha"},
                    {"n": 2, "title": "Second", "body": "beta"})
        text += "\n### Not a section\n\nignored\n"
        self.assertEqual([(n, t) for n, t, _ in parse_sections(text)],
                         [("1", "First"), ("2", "Second")])

    def test_body_is_captured_so_edits_are_detectable(self):
        one = parse_sections(_doc({"n": 1, "title": "T", "body": "original"}))
        two = parse_sections(_doc({"n": 1, "title": "T", "body": "corrected"}))
        self.assertNotEqual(one[0][2], two[0][2])

    def test_common_words_are_not_treated_as_topics(self):
        # Every section in this file is about a model measuring a feature, so
        # those words must carry no signal at all.
        self.assertEqual(tokens("the model measured a feature of the dataset"),
                         set())


class SummaryTests(unittest.TestCase):
    """
    The reminder has to name what was measured, or it cannot be acted on.

    Every diagnostic in this project is a heredoc, so the first line is always
    the interpreter invocation and never the measurement.
    """

    def test_a_heredoc_is_summarised_from_its_body(self):
        command = ("./venv/bin/python - <<'PY'\n"
                   "import pandas as pd\n"
                   "from preprocess import COLUMN_NAMES\n"
                   'df = pd.read_csv("data/KDDTrain+.txt", names=COLUMN_NAMES)\n'
                   "PY")
        self.assertEqual(_summarise(command),
                         'df = pd.read_csv("data/KDDTrain+.txt", names=COLUMN_NAMES)')

    def test_comments_and_docstrings_are_not_the_summary(self):
        command = ("python3 - <<'PYEOF'\n"
                   "# set up the sweep\n"
                   "import pathlib\n"
                   "count = sweep(model)\n"
                   "PYEOF")
        self.assertEqual(_summarise(command), "count = sweep(model)")

    def test_quoted_and_unquoted_delimiters_both_parse(self):
        for opener, delim in (("<<'PY'", "PY"), ("<<PY", "PY"),
                              ('<<-"EOF"', "EOF")):
            with self.subTest(opener=opener):
                command = f"python - {opener}\nresult = classify(row)\n{delim}"
                self.assertEqual(_summarise(command), "result = classify(row)")

    def test_a_plain_shell_command_is_unchanged(self):
        command = "curl -s http://localhost:8080/api/stats | python3 -m json.tool"
        self.assertEqual(_summarise(command), command)

    def test_an_all_boilerplate_heredoc_falls_back_to_the_opener(self):
        # Better to admit the opener than to invent a summary from noise.
        command = "./venv/bin/python - <<'PY'\nimport json\nPY"
        self.assertEqual(_summarise(command), "./venv/bin/python - <<'PY'")


class SimilarityTests(unittest.TestCase):
    def test_a_restatement_of_an_existing_section_is_flagged(self):
        text = _doc(
            {"n": 1, "title": "Neptune flood saturates the window",
             "body": "neptune flood saturates window saturation halfopen"},
            {"n": 2, "title": "Unrelated scaler provenance",
             "body": "scaler provenance pickle checkpoint restore epoch"},
            {"n": 3, "title": "More about the neptune flood window",
             "body": "neptune flood saturates window saturation halfopen"},
        )
        hits = similar_sections(text, {"3"}, 0.48)
        self.assertTrue(hits)
        self.assertEqual(hits[0][1], "1")

    def test_a_genuinely_new_finding_is_not_flagged(self):
        text = _doc(
            {"n": 1, "title": "Neptune flood saturates the window",
             "body": "neptune flood saturates window saturation halfopen"},
            {"n": 2, "title": "Brotli passthrough in the reverse proxy",
             "body": "brotli zstd encoding passthrough upstream representation"},
        )
        self.assertEqual(similar_sections(text, {"2"}, 0.48), [])

    def test_a_long_section_does_not_match_everything(self):
        # The failure this weighting exists to prevent: an oversized section
        # whose vocabulary covers the document matched every other section at
        # 0.37-0.57 before rarity weighting.
        sprawling = " ".join(
            "neptune scaler brotli abstention heuristic gateway sniffer "
            "provenance encoding saturation".split() * 40)
        text = _doc(
            {"n": 1, "title": "Sprawling section", "body": sprawling},
            {"n": 2, "title": "Kerberos ticket lifetime",
             "body": "kerberos ticket lifetime renewal principal realm"},
        )
        self.assertEqual(similar_sections(text, {"2"}, 0.48), [])


class HookProcessTests(unittest.TestCase):
    """Run the hooks as subprocesses against a scratch project tree."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, ".claude", "hooks"))
        for name in ("track_analysis.py", "check_findings.py",
                     "findings_sections.py"):
            with open(os.path.join(HOOKS, name), encoding="utf-8") as src:
                body = src.read()
            with open(os.path.join(self.root, ".claude", "hooks", name), "w",
                      encoding="utf-8") as dst:
                dst.write(body)
        self.findings = os.path.join(self.root, "findings.md")

    def write(self, text):
        with open(self.findings, "w", encoding="utf-8") as fh:
            fh.write(text)

    def run_hook(self, name, payload):
        return subprocess.run(
            [sys.executable, os.path.join(self.root, ".claude", "hooks", name)],
            input=json.dumps(payload), capture_output=True, text=True,
        )

    def diagnostic(self, command="python -c \"torch.load('ids_model.pth')\""):
        return self.run_hook("track_analysis.py",
                             {"tool_input": {"command": command}})

    def stop(self):
        return self.run_hook("check_findings.py", {"stop_hook_active": False})

    # ── the loud cases ───────────────────────────────────────────────
    def test_diagnostic_with_no_findings_update_blocks(self):
        self.write(_doc({"n": 1, "title": "A", "body": "alpha"}))
        self.diagnostic()
        result = self.stop()
        self.assertEqual(result.returncode, 2)
        self.assertIn("has not been updated", result.stderr)

    def test_appending_a_near_duplicate_section_blocks(self):
        self.write(_doc({"n": 1, "title": "Neptune flood window",
                         "body": "neptune flood saturates window halfopen"}))
        self.diagnostic()
        self.write(_doc({"n": 1, "title": "Neptune flood window",
                         "body": "neptune flood saturates window halfopen"},
                        {"n": 2, "title": "More on the neptune flood window",
                         "body": "neptune flood saturates window halfopen"}))
        result = self.stop()
        self.assertEqual(result.returncode, 2)
        self.assertIn("already cover similar ground", result.stderr)
        self.assertIn("section 1", result.stderr)

    # ── the quiet cases, which matter just as much ───────────────────
    def test_editing_an_existing_section_is_never_questioned(self):
        self.write(_doc({"n": 1, "title": "A", "body": "the original claim"}))
        self.diagnostic()
        self.write(_doc({"n": 1, "title": "A", "body": "the corrected claim"}))
        self.assertEqual(self.stop().returncode, 0)

    def test_appending_an_unrelated_section_is_allowed(self):
        self.write(_doc({"n": 1, "title": "Neptune flood window",
                         "body": "neptune flood saturates window halfopen"}))
        self.diagnostic()
        self.write(_doc({"n": 1, "title": "Neptune flood window",
                         "body": "neptune flood saturates window halfopen"},
                        {"n": 2, "title": "Kerberos ticket lifetime",
                         "body": "kerberos ticket lifetime renewal realm"}))
        self.assertEqual(self.stop().returncode, 0)

    def test_routine_commands_do_not_arm_the_hook(self):
        self.write(_doc({"n": 1, "title": "A", "body": "alpha"}))
        self.diagnostic("git status --short")
        self.assertEqual(self.stop().returncode, 0)

    def test_a_second_stop_never_loops(self):
        self.write(_doc({"n": 1, "title": "A", "body": "alpha"}))
        self.diagnostic()
        self.assertEqual(self.stop().returncode, 2)
        # marker cleared, so the follow-up stop is free
        self.assertEqual(self.stop().returncode, 0)

    def test_stop_hook_active_always_allows(self):
        self.write(_doc({"n": 1, "title": "A", "body": "alpha"}))
        self.diagnostic()
        result = self.run_hook("check_findings.py", {"stop_hook_active": True})
        self.assertEqual(result.returncode, 0)

    def test_malformed_payload_never_breaks_the_session(self):
        for name in ("track_analysis.py", "check_findings.py"):
            with self.subTest(hook=name):
                result = subprocess.run(
                    [sys.executable,
                     os.path.join(self.root, ".claude", "hooks", name)],
                    input="not json", capture_output=True, text=True)
                self.assertEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
