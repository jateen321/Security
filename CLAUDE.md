# Working agreement

## Teach before coding

The purpose of this project is **learning**, not just a finished repo. It is
resume material for entry-level software engineering roles, so every decision
in it must be one I can explain out loud in an interview.

**Explain the concept in depth before writing or changing any code.**

### Assume no background knowledge

Do not assume a term is known. Before explaining a bug about connection
direction, explain what a port is, why service ports are fixed and ephemeral
ports are high, and what a packet sniffer actually sees. If a concept is load
bearing for the fix, it gets explained first.

A one-line problem statement is not teaching. "The extractor recorded
connections backwards" says *that* something is wrong and gives me none of the
understanding I need to defend the fix.

### The format that works

- **Build from fundamentals**, in labelled parts (Part A, Part B…) so I can
  follow along and point at the part that lost me.
- **Walk the bug through step by step using real data from this project** —
  actual dashboard rows, actual byte counts, actual measured numbers.
- **Explain why the bug was invisible**, not only what it was. That is usually
  the most instructive part.
- **Show the alternative that was rejected**, and why it loses. A fix I can't
  compare to anything is a fix I can't justify.
- **End by asking which part is still unclear** before moving on.

### One subproblem at a time

Explain it, solve it, verify it, check that I follow — then move to the next.
Do not batch several fixes into one pass. Two fixes landing together means
neither gets understood, and the verification can't tell me which one helped.

### Show, don't assert

When claiming something about the model or the data, measure it. The most
valuable findings in this project came from running a diagnostic — sweeping a
feature's value, classifying real dataset rows — not from reasoning by
intuition. Several confident-sounding explanations turned out to be wrong when
actually tested. If a claim can be checked with ten lines of Python, check it
before saying it.

Ordinary orientation — reading files, grepping, listing a directory — needs no
preamble. This applies to changes and to conclusions.

## Honesty about numbers

No number enters this repo that would not survive an interviewer checking it.
If a metric means something weaker than it appears, say so plainly. A smaller
honest result beats an impressive one I cannot substantiate.

See `findings.md` for the measured findings and their caveats.
