#!/usr/bin/env python3
"""
Shared parsing for the findings.md hooks.

Kept separate from both hooks so the section logic can be unit-tested without
running a hook, and so the two hooks cannot drift on what "a section" means.
"""

import math
import re

HEADING = re.compile(r"^## (\d+)\.\s+(.*)$")

# Words too common in this document to indicate two sections share a topic.
# Every finding is about the model measuring something, so those words carry
# no signal at all here.
_STOPWORDS = frozenset("""
about above after again against because been before being below between both
came does down during each from have here into itself just more most much must
name once only other over same some such than that their them then there these
they this those through under until very what when where which while with
would your
model models data dataset rows measured measure feature features connection
connections finding findings section sections traffic normal attack attacks
project repo code test tests value values number numbers case cases thing
does done make made take taken give given show shown says said also still
""".split())


def tokens(text):
    """Distinctive lowercase words: alphabetic, 4+ chars, not boilerplate."""
    return {w for w in re.findall(r"[a-z_]{4,}", text.lower())
            if w not in _STOPWORDS}


def parse_sections(text):
    """
    [(number, title, body)] for each `## N. Title` section, in file order.

    Bodies are stripped. Appending a section puts a blank line at the end of
    the one before it, and without stripping that made the previous section
    compare as *edited* — so an append silently satisfied the very check that
    exists to notice appends.

    Anything before the first numbered heading (the intro and the index) is
    not a section and is skipped: the index lists every title, so including it
    would make every section look like it overlaps every other one.
    """
    sections, current, body = [], None, []
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            if current:
                sections.append((current[0], current[1], "\n".join(body).strip()))
            current, body = (match.group(1), match.group(2)), []
        elif current:
            body.append(line)
    if current:
        sections.append((current[0], current[1], "\n".join(body).strip()))
    return sections


def _idf(sections):
    """
    Rarity weight per token: log(sections / sections containing it).

    Plain shared-word counting does not work on this file. Section 7 is 20,593
    characters, so its vocabulary covers most of the document and every other
    section scored 0.37-0.57 against it — the reminder would have fired on
    every append. Weighting by rarity fixes that: a word used in most sections
    contributes almost nothing, and a word used in two sections is the signal.
    """
    total = len(sections) or 1
    counts = {}
    for _, title, body in sections:
        for token in tokens(title + "\n" + body):
            counts[token] = counts.get(token, 0) + 1
    # Smoothed: log((1+N)/(1+df)) + 1, never log(N/df). Unsmoothed, a term
    # present in every section weighs exactly 0, so two identical sections in
    # a short document score 0.00 similarity — the one case that must score
    # 1.00. The +1 floor keeps ubiquitous terms cheap without zeroing them.
    return {t: math.log((1 + total) / (1 + c)) + 1 for t, c in counts.items()}


def overlap(new_tokens, other_tokens, idf):
    """
    Share of the new section's *distinctive* vocabulary already used elsewhere.

    Asymmetric on purpose. A short new section whose rare words all appear in
    an existing one is likely a restatement of it; the reverse says nothing,
    because a long section naturally covers many short ones' vocabulary.
    """
    weight = sum(idf.get(t, 0.0) for t in new_tokens)
    if weight <= 0:
        return 0.0
    return sum(idf.get(t, 0.0) for t in new_tokens & other_tokens) / weight


def similar_sections(text, new_numbers, threshold):
    """
    [(score, number, title)] for existing sections a new one may duplicate.

    `new_numbers` are the sections added this turn; they are scored against
    what was already in the file, never against each other.
    """
    sections = parse_sections(text)
    idf = _idf(sections)
    existing = [s for s in sections if s[0] not in new_numbers]
    hits = []
    for number, title, body in sections:
        if number not in new_numbers:
            continue
        new_tokens = tokens(title + "\n" + body)
        for other_num, other_title, other_body in existing:
            score = overlap(new_tokens, tokens(other_title + "\n" + other_body), idf)
            if score >= threshold:
                hits.append((round(score, 2), other_num, other_title))
    hits.sort(reverse=True)
    return hits
