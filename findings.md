# Findings

Engineering findings for the NSL-KDD intrusion detection system, recorded
2026-08-24. Every number here was measured, not estimated. Where a claim rests
on an assumption, the assumption is stated.

**Contents**

1. [Train/serve skew: the model could not be served](#1-trainserve-skew-the-model-could-not-be-served)
2. [Live-profile retrain results](#2-live-profile-retrain-results)
3. [Dropping 13 features cost nothing](#3-dropping-13-features-cost-nothing)
4. [Class-weighted loss was a silent no-op](#4-class-weighted-loss-was-a-silent-no-op)
5. [Why R2L and U2R recall are low](#5-why-r2l-and-u2r-recall-are-low)
6. [The simulation harness was measuring itself](#6-the-simulation-harness-was-measuring-itself)
7. [Live deployment: ~53% false positive rate](#7-live-deployment--53-false-positive-rate)
8. [Open issues](#8-open-issues)
9. [SMOTE vs class-weighted loss](#9-smote-vs-class-weighted-loss--the-benchmark-and-the-deployment-disagree)

Additional session findings:

- [18. RAG gateway verification](#18-rag-gateway-verification-2026-08-27)
- [19. DoS false positives are edge-of-burst artifacts](#19-the-dos-false-positives-are-edge-of-burst-artifacts-2026-08-27)
- [20. What a public IP would have opened](#20-what-a-public-ip-would-have-opened-the-proxy-target-and-ingest-2026-08-27)
- [21. Behaviour under active attack](#21-behaviour-under-active-attack-what-the-sensor-sees-and-what-it-cannot-2026-08-28)

---

## 1. Train/serve skew: the model could not be served

**Finding.** The originally committed model was trained on all 41 NSL-KDD
fields, but 13 of them describe authenticated session state that no runtime
sensor can observe.

The 13 unobservable fields (NSL-KDD positions 10–22):

```
hot, num_failed_logins, logged_in, num_compromised, root_shell,
su_attempted, num_root, num_file_creations, num_shells,
num_access_files, num_outbound_cmds, is_host_login, is_guest_login
```

A packet sniffer sees headers; an HTTP reverse proxy sees one request. Neither
can report whether a root shell was obtained. Under TLS the question is moot.
Both sensors were therefore filling these with zeros at inference — feeding the
model 13 constant values it had been trained to treat as informative.

**Resolution.** `feature_schema.py` defines the contract explicitly:

| Profile | Raw fields | Model input dim | Purpose |
|---|---|---|---|
| `full` | 41 | 122 | Offline NSL-KDD benchmarking only |
| `live` | 28 | 109 | Production — what both sensors run |

`require_live_compatible()` raises at sensor startup rather than degrading
silently, so a mismatched model fails closed instead of emitting confident
nonsense. Verified: the legacy 122-dim checkpoint is refused by both `app.py`
and `gateway.py`.

**Why this matters.** The failure was invisible to every offline metric. The
model scored 77.80% on the test set while being unservable in the deployment it
was written for.

---

## 2. Live-profile retrain results

Retrained with `--feature-profile live`. Evaluated on the held-out `KDDTest+`
split (22,544 connections).

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| DoS | 0.96 | 0.81 | 0.88 | 7,460 |
| Normal | 0.70 | 0.95 | 0.81 | 9,711 |
| Probe | 0.78 | 0.73 | 0.75 | 2,421 |
| R2L | 0.85 | 0.22 | 0.35 | 2,885 |
| U2R | 0.17 | 0.19 | 0.18 | 67 |

**Accuracy 78.43% · Macro-F1 0.59 · Weighted-F1 0.76**

Run details: 72,453 parameters; early-stopped at epoch 45; best weights from
epoch 33; SMOTE balanced the training split from 100,779 to 269,605 samples
(53,921 per class).

**Accuracy is a weak metric here.** Always predicting `Normal` scores 43% on
this split. Macro-F1 weights all five classes equally and cannot be inflated by
ignoring the rare ones — it is the honest number.

**78.43% is one seed's draw, not a stable property of the architecture.**
Three runs that differ *only* in random seed (weight initialisation, batch
shuffling, train/validation split) — everything else identical:

| seed | test acc | macro-F1 | epochs |
|---|---|---|---|
| 42 | 0.7795 | 0.5445 | 47 |
| 7 | 0.7722 | 0.5399 | 80 (hit the cap, did not converge) |
| 1234 | 0.7623 | 0.5256 | 62 |
| **mean ± sd** | **0.7713 ± 0.0086** | **0.5367 ± 0.0099** | |

**Range: 1.72 pp on accuracy, 1.89 pp on macro-F1.** Any comparison between two
configurations that differ by less than roughly 2 pp is inside this noise and
cannot be called a difference on a single run each.

*Two caveats.* (1) These three runs were trained **without SMOTE**, so their
absolute values are not comparable to the 78.43% above — only the *spread* is
being claimed. Whether the SMOTE configuration has similar seed variance is
untested; only one SMOTE run exists at a second seed (42 → 0.7788). (2) Part of
this spread is unequal training budget rather than seed sensitivity proper:
seed 7 hit the 80-epoch ceiling while still improving, so it was cut off mid-
learning.

---

## 3. Dropping 13 features cost nothing

Measured against the 41-field baseline under identical hyperparameters — same
seed (42), architecture, schedule, batch size, and patience. Confirmed by
diffing `train.py` at commit `2c31dd7`: only the argparse flag, the profile
pass-through, and one checkpoint key changed. No hyperparameter was altered, so
the two runs are a matched pair.

| | Full (41) | Live (28) |
|---|---|---|
| Accuracy | 77.80% | **78.43%** |
| DoS F1 | 0.89 | 0.88 |
| Normal F1 | 0.81 | 0.81 |
| Probe F1 | 0.72 | **0.75** |
| R2L F1 | 0.23 | **0.35** |
| U2R F1 | 0.24 | 0.18 |

**Interpretation.** The excluded fields are near-constant zeros for most rows,
so they carried little signal while adding 13 dimensions of noise. Closing the
train/serve gap was free — and R2L F1 improved by 52%.

---

## 4. Class-weighted loss was a silent no-op

**Finding.** `train.py` computed inverse-frequency class weights and passed
them to `CrossEntropyLoss`. But the weights were derived from `y_tr_np`
*after* SMOTE had reassigned that variable and balanced every class to 53,921
samples. All five weights evaluated to exactly `1.0000`.

Confirmed in the training log:

```
Class weights:
  Class 0: weight = 1.0000
  Class 1: weight = 1.0000
  Class 2: weight = 1.0000
  Class 3: weight = 1.0000
  Class 4: weight = 1.0000
```

**Verification before removal.** `CrossEntropyLoss(weight=all_ones)` was tested
against unweighted `CrossEntropyLoss` on identical input: both returned
`1.9957494735717773` — bit-identical. Removal therefore required no retrain and
invalidated no published metric.

The code has been removed and replaced with a comment explaining that balance
is handled in one place (SMOTE) rather than split across resampling and loss.
The README claim of "class-weighted loss" was corrected.

---

## 5. Why R2L and U2R recall are low

**This is the benchmark behaving as designed, not a pipeline defect.**

`KDDTest+` deliberately contains attack variants absent from the training
split:

| Class | Share of train | Share of test | Ratio |
|---|---|---|---|
| R2L | 0.79% | 12.80% | **16×** |
| U2R | 52 samples total | 67 samples | — |

The detector is being scored on novel-attack generalisation, not memorisation.

The gap is visible in the training logs: **validation loss 0.035 (98.9%
accuracy) against test loss 2.846 (78.43%)**. Validation is a random slice of
the training distribution; the test set deliberately is not.

R2L precision 0.85 against recall 0.22 shows the shape of it — when the model
does flag R2L it is usually right; it simply misses attack types it never saw.

---

## 6. The simulation harness was measuring itself

`simulate_attacks.py` contained 15 hand-authored attack scenarios and reported
a headline "67% detection" figure. **The scenarios did not resemble the attacks
they claimed to represent.**

Compared against real NSL-KDD rows carrying the same labels:

| Scenario | Field | Scenario said | Real data |
|---|---|---|---|
| `guess_passwd` | `service` | `ftp` | **`telnet` (53/53 rows)** |
| `guess_passwd` | `flag` | `SF` | **`RSTO` (45/53)** |
| `guess_passwd` | `count` | 50 | 2 (p10–p90: 1–2) |
| `perl` | `service` | `ftp` | **`telnet` (3/3)** |
| `perl` | `dst_host_count` | 2 | 255 |
| `satan` | `flag` | `S0` | **`REJ` 1964 / `SF` 1559 of 3633** |
| `phf` | `dst_bytes` | 1000 | 8127 |
| `phf` | `dst_host_count` | 10 | 255 |

**The decisive test.** Real NSL-KDD rows were pushed through the exact same
`classify()` path as the synthetic scenarios:

| Attack | Synthetic scenario | Real rows |
|---|---|---|
| `guess_passwd` (R2L) | missed | **38/40 detected (95%)** |
| `ftp_write` (R2L) | missed | **7/8 detected (88%)** |
| `satan` (Probe) | missed | **40/40 detected (100%)** |
| `perl` (U2R) | missed | 2/3 detected (67%) |
| `phf` (R2L) | missed | 1/4 detected (25%) |

*Caveat: these are training-split rows, so absolute rates are optimistic. The
contrast is the point, not the magnitude.*

**Conclusion.** The 67% figure measured how well the scenario author guessed
NSL-KDD's feature conventions, not how well the detector works. It understated
the model.

Secondary defects in the same file: it never called `require_live_compatible()`
(the one place the fail-closed guarantee was absent); its `Avg Conf` column
averaged confidence in the *predicted* class regardless of correctness,
producing the nonsensical row `R2L — 0 detected — 0% — 85.7% confidence`; and
it duplicated the inference path from `app.py` rather than importing it, which
is how the drift happened.

**Action taken.** `simulate_attacks.py` and `results/simulation_report.json`
were deleted. Recoverable from commit `2c31dd7` if ever needed.

---

## 7. Live deployment: ~53% false positive rate

**The most important finding in this document.**

The dashboard was run with the live packet sniffer against real traffic from an
ordinary laptop on a home network — DNS to the local router, HTTPS to
Cloudflare/Google endpoints, mDNS discovery.

**Snapshot at 692 seconds uptime, 1,765 connections:**

| Metric | Value |
|---|---|
| Total connections | 1,765 |
| Flagged as attack | **928 (52.6%)** |
| CRITICAL | 306 |
| HIGH | 610 |
| MEDIUM | 12 |
| INFO (Normal) | 837 |

Class breakdown: DoS 610 · R2L 211 · U2R 95 · Probe 12 · Normal 837.

**Assumption stated plainly:** essentially all of this traffic is benign, so
these are false positives. That assumption is the basis of the 52.6% figure.

The threat-level meter reads CRITICAL permanently and is therefore
non-functional as an indicator.

**A test-set macro-F1 of 0.59 did not predict this.** Two mechanisms account
for 854 of the 928 alerts (92%).

### 7a. Bug — connection direction is never normalized

`feature_extractor.py:424`:

```python
# Normalize: smaller IP/port is always "source" for lookup
fwd_key = (src_ip, src_port, dst_ip, dst_port)
rev_key = (dst_ip, dst_port, src_ip, src_port)
```

The comment describes normalization. **The code performs none** — there is no
comparison, no `min()`, no ordering. It keys on whichever direction the first
observed packet happened to travel. When the sniffer starts mid-conversation or
misses the client SYN, a server→client packet creates the `Connection`, giving
`src=server:443, dst=client:55410`.

Two consequences follow:

1. `service` is derived from `dst_port` (`feature_extractor.py:104`), which is
   now an ephemeral port → falls through to **`other`**.
2. `src_bytes` and `dst_bytes` are swapped relative to NSL-KDD's strictly
   client→server record semantics.

Measured impact:

| Flow direction | Rows | Flagged attack |
|---|---|---|
| Backwards (source = well-known port) | 378 | **253 (66.9%)** |
| Normal direction | 1,387 | 675 (48.7%) |

Backwards flows break down as R2L 189, U2R 55, DoS 9, Normal 125.

**189 of 211 total R2L alerts (89.6%) and 55 of 95 U2R alerts (57.9%) are
produced by this bug.** Every CRITICAL "R2L at 98.3% confidence" in the feed is
the same artifact: a server→client flow mislabelled `service=other` with
reversed byte counts.

The `other` service bucket is the visible symptom — 301 of its 460 rows (65%)
are alerts:

| Service | Verdict | Count |
|---|---|---|
| `other` | R2L | 197 |
| `other` | U2R | 95 |
| `other` | DoS | 9 |
| `other` | Normal | 159 |

**FIXED.** `_client_is_source()` now resolves direction from the ports alone,
never from arrival order: a recognised service port marks the server; otherwise
the lower port does; ports equal (ICMP 0/0, mDNS 5353) tie-break on IP so both
halves still collapse to one key. Verified in
`tests/test_feature_extractor.py` — a server-first packet now yields one
connection with `service=http_443s` and correctly attributed bytes, where it
previously yielded `service=other` with the byte counts swapped.

No prediction is offered for how far this drops the alert count. An earlier
draft estimated "-253 alerts"; that was unfounded, because corrected flows do
not become Normal — they become `http_443s`, which has its own problem (§7b).
The real figure requires a fresh capture.

### 7b. Bug — `http_443s` matches nothing in the model's vocabulary

601 alerts are `http_443s → DoS`. **58% of all HTTPS traffic was classified as
a denial-of-service attack** (601 DoS vs 442 Normal vs 12 Probe).

> **Correction.** An earlier version of this section attributed these alerts to
> expired `count` thresholds — the claim that NSL-KDD learned ">20 connections
> in 2 seconds means DoS" while modern browsers do that routinely. That was
> inferred from a confidence gradient across one burst and **it is wrong**.
> Sweeping `count` from 1 to 50 on real NSL-KDD rows barely moves the
> prediction (200/200 stay Normal at every value ≥10). The real cause is below.
>
> **That correction stands for `http_443s` but not in general.** §7g finds that
> for services that *are* in the vocabulary, connection count does appear to
> drive false positives. Both are true in their own domain: `http_443s` failed
> because of the all-zero vector, while in-vocabulary web traffic fails because
> of modern connection rates.

`feature_extractor.py` maps port 443 to the service label **`http_443s`**.
NSL-KDD's actual label is **`http_443`** — no trailing `s`. The invented label
matches no column in `feature_columns.pkl`, so at inference:

1. `pd.get_dummies` creates a `service_http_443s` column.
2. Reindexing to the model's 70 known service columns **silently drops it**.
3. Every HTTPS flow reaches the model with **all 70 service columns set to
   zero** — not "service = HTTPS", but "service = nothing at all".

**Measured, rather than assumed.** Checking every training row against the
saved vocabulary in `feature_columns.pkl`:

```
train rows                                  : 125,973
rows whose service IS in the vocabulary     : 125,973  (100.0000%)
rows that would encode as all-70-zeros      :       0
occurrences of 'http_443s' in the dataset   :       0

test rows                                   :  22,544
test rows with a service unseen in training :       0
```

The test set is 100% in-vocabulary too. **No benchmark number this project
reports — accuracy, macro-F1, per-class recall — can detect this bug**, because
the input pattern that triggers it never occurs during evaluation. It only
appears on the wire. Same structural blind spot as §1.

Zero out of 125,973. The all-zero pattern is guaranteed impossible by
construction — one-hot encoding always sets exactly one column — but stating it
as a measurement is the point: the model is not interpolating between known
cases here, it is extrapolating into a region that held no training data at
all. Softmax has no sixth output for "unlike anything I was trained on", so it
answers confidently anyway.

Scale, over the full alert log rather than one observation window
(`logs/alerts_2026-08-24.jsonl`, 7,540 records, all `is_attack: true`):

```
http_443s : 5,318  (70.5%)
other     : 2,122
imap4     :   100
```

**70.5% of every alert this sensor has raised is HTTPS traffic classified from
a vector carrying no service value.** *Caveat: this counts alerts, not
connections — the log has no Normal rows, so it cannot give a false-positive
rate on its own. The per-window rates are in §7e.*

This is the same failure class as §1: a silent train/serve mismatch that
produces confident output instead of an error.

**Correcting the typo would make things worse, not better.** NSL-KDD's real
`http_443` label is **523 of 530 rows `neptune`** — 98.7% SYN flood. In 1999
almost nothing benign ran on 443, so the dataset has no concept of normal
HTTPS. Mapping live HTTPS traffic onto that label would map it onto a class
that is essentially defined as an attack.

**That part is a genuine dataset validity limit** and cannot be tuned away:
NSL-KDD cannot represent benign HTTPS, and benign HTTPS is the majority of
modern traffic. The honest fix is a modern dataset, not a threshold.

### 7f. Fix — refuse to classify an unknown service

**Measured before the change** (`/api/export`, 4,508 buffered connections):

| service | DoS | Normal | Probe | R2L | U2R | total |
|---|---:|---:|---:|---:|---:|---:|
| `http_443s` | 1,204 | 1,974 | 157 | 0 | 0 | 3,335 |
| `domain_u` | 0 | 793 | 0 | 0 | 0 | 793 |
| `other` | 0 | 190 | 0 | 122 | 4 | 316 |
| `http` | 19 | 31 | 0 | 0 | 0 | 50 |

```
flagged as attack             : 1,514 / 4,508  (33.6%)
http_443s share of ALL alerts : 89.9%
HTTPS flows flagged           : 1,361 / 3,335  (40.8%)
```

**The fix is a gate, not a relabel.** `classify_connection` now checks whether
any of the 70 `service_*` columns is set. If none is, it returns `Unknown` with
confidence 0.0 and does not consult the model at all.

Three properties that made this the right choice over mapping `443 -> http`:

1. **It is honest.** Mapping HTTPS onto `http` asserts that TLS traffic is 1999
   cleartext HTTP. Mapping it onto NSL-KDD's real `http_443` is worse — 523 of
   530 such rows are `neptune`, so browsing would be labelled a SYN flood.
2. **It generalises.** `PORT_TO_SERVICE` will always be incomplete against real
   traffic; 443 was simply the first gap noticed. The gate covers every unknown
   service, including ones not yet encountered.
3. **One-hot encoding is what makes it possible.** §10 found ordinal encoding
   ties one-hot on benchmark accuracy while using 40 dimensions instead of 109.
   The tie is broken here: ordinal has no "no value" state, so this gate could
   not be written against it.

`Unknown` is deliberately a **third state**, not `Normal`. Calling it normal
would assert the traffic is benign, which the model equally cannot support.
`is_attack` was `predicted_class != "Normal"` in both `app.py` and
`gateway.py`; both now exclude `Unknown`, and `SEVERITY_MAP` / `MITRE_MAPPING`
carry explicit entries — without them, `.get(cls, ...["Normal"])` would have
rendered abstentions as green INFO with no error, which looks like success.

**Implementation note that cost a bug elsewhere in this project.** The check
runs *before* `scaler.transform()`. `StandardScaler` subtracts each column's
training mean, so the all-zero block becomes all-nonzero — measured: sum
`0.0 -> -5.77`, with **0 of 70** columns still zero. A gate placed one line
later would silently never fire.

**Predicted residual, stated before implementing:** 1,514 − 1,361 = **153
alerts (3.4%)** — 126 `other`, 19 `http`, 8 `imap4`. The gate does not touch
`other`: those rows are fully in-vocabulary (`service_other` = 1), so the model
has a basis and the gate correctly stays out of the way. §7e identified them as
mDNS, FCM, ICMP and Apple push — modern protocols with no NSL-KDD equivalent.
That is a separate defect requiring a separate fix.

Covered by 9 regression tests in `tests/test_unknown_service_gate.py`,
including that the gate never fires on a known service and that the check
precedes scaling.

**Two things this does not establish.** (1) The 89.9% suppression is
deterministic — the gate ignores the other 27 features, so it holds by
construction — but the 153-alert residual is a model output and needs a sensor
restart to confirm against live traffic. (2) **The gate suppresses genuine
HTTPS attacks along with the false ones.** This capture has no ground truth and
no known attacks in it, so that cost is *unmeasured*, not zero. What the gate
buys is that the system now reports "I cannot judge this traffic" instead of
calling 40.8% of normal browsing an attack. Roughly 74% of live traffic becomes
unclassifiable, which is the accurate statement of what a 1999-vintage dataset
can do against modern encrypted traffic.

### 7g. Relabelling port 443 to `http` does not fix it

Proposed on sound reasoning: HTTPS is HTTP with the content encrypted, and the
live profile contains **no content features** — NSL-KDD's fields 10-22 were
dropped because a sniffer cannot observe them. So encryption hides nothing this
model was going to use, and `http` looks like the natural label for port 443.

The premise is correct. The conclusion does not survive measurement.

**1. The re-encode is inconclusive — the answer is dominated by features the
alert log does not record.** The same 3,335 live HTTPS flows, only `service`
changed, sweeping count/rate over a plausible range:

| count | dst_host_count | as `http_443s` | as `http` |
|---:|---:|---|---|
| 2 | 10 | abstain (gate) | 55/3,335 — **1.6%** |
| 6 | 104 | abstain (gate) | 2,320/3,335 — **69.6%** |
| 23 | 255 | abstain (gate) | 31/3,335 — **0.9%** |
| 50 | 255 | abstain (gate) | 31/3,335 — **0.9%** |

A swing from **0.9% to 69.6%** driven entirely by guessed inputs. The service
label is not what decides these classifications. *This table establishes only
that the question cannot be answered without real count/rate values — it is not
evidence for any particular rate.*

**2. Real port-80 traffic is flagged at nearly the HTTPS rate.** 50 live `http`
flows with genuine feature vectors, nothing guessed:

```
service='http'      :    19 of    50 flagged DoS  (38.0%)
service='http_443s' : 1,361 of 3,335 flagged      (40.8%)
```

`http` is not a safe harbour. And the discriminator is visible:

```
                src_bytes(med)  dst_bytes(med)  duration(med)
DoS     (19)         283.0           501.0           0.0
Normal  (31)         283.0           501.0           0.0

all 19 DoS -> one destination (a single external host)
```

**Identical bytes, identical duration, opposite verdicts.** The 19 flagged
flows all went to a single host, so what separates them from the 31 benign ones
is connection count. A browser opening repeated parallel connections to one
server resembles a flood to a model trained when a page was one request.

**Conclusion.** The false positives on web traffic are not caused by the model
being unable to see inside TLS. They are caused by **modern connection
patterns**, which the `http` label carries just as badly. Relabelling would
move the problem and trade an honest abstention for a confident wrong answer.
The §7f gate stays.

*Caveats.* (1) 50 flows is a small sample for the 38.0% figure. (2) The count
values were **not directly observed** — the export does not carry them; the
single-destination pattern is strong circumstantial evidence, not proof. (3)
Settling this properly needs `IDS_FEATURE_DUMP` on a live capture, after which
`443 -> http` becomes measurable rather than arguable.

### 7h. Attempted method — replaying the export to rebuild count features (failed)

The count/rate features are pure functions of the connection stream: order,
timestamps, `dst_ip`, `service`, `flag`, `src_port`. The `/api/export` CSV
carries all of those, so in principle they can be recomputed exactly rather
than guessed, and §7g's inconclusive sweep resolved without a new capture.

Replayed 4,508 exported connections through the extractor's own
`TimeWindowTracker` and `HostTracker`, driving their clock from each record's
timestamp and preserving the `add`-then-`get_features` order of
`feature_extractor.py:504-510`. With only `service` changed on 2,986 real HTTPS
flows:

| label | flagged |
|---|---|
| `http_443s` (gate) | 0 / 2,986 — abstained |
| `http` | 0 / 2,986 (0.0%) |
| `http_443` | 36 / 2,986 (1.2%) |
| `private` | 2 / 2,986 (0.1%) |
| `other` | 0 / 2,986 (0.0%) |

**These numbers are artifacts and must not be quoted.** The validation step —
re-classifying each connection under its *original* service and comparing
against the prediction already on record — showed 86.0% agreement overall, but
that aggregate is misleading:

```
service      n     agree    mismatches
domain_u   793   100.0%     {}
imap4        8   100.0%     {}
ntp_u        6   100.0%     {}
other      316    54.1%     {R2L->Normal: 114, Normal->U2R: 18}
http        50    62.0%     {DoS->Normal: 19}
```

The 86% is carried entirely by 793 `domain_u` rows that are trivially Normal.
**On the connections that were actually flagged, the reconstruction reproduces
almost none of them** — every one of the 19 port-80 DoS alerts and 114 of the
`other` R2L alerts come back Normal.

Cause: `all_connections` is a rolling buffer capped at 5,000 and trimmed by
1,000, so the export held 4,508 of the sensor's 14,464 connections. The live
trackers had full history; the replay has only the tail. Reconstructed
`dst_host_count` never exceeds **32**, against `HostTracker`'s buffer size of
**100**. Every count comes out systematically low, and at low counts this model
calls everything Normal — as §7g's sweep already showed (count=2 → 1.6%).

**What the failure does corroborate.** The flows the replay got wrong are
exactly those whose real counts were high, and lowering their counts flipped
them to Normal. That is independent support for §7g's conclusion that
connection count, not the service label, drives these false positives.

**Status of the `443 -> http` proposal: still open, not refuted.** If count is
the real driver then the label may be harmless. It cannot be demonstrated from
truncated data, and `IDS_FEATURE_DUMP` on a live capture remains the way to
settle it.

*Caveat on the method itself: `land`, `wrong_fragment` and `urgent` are not in
the export and were set to 0 (defensible for benign traffic, but assumed). The
method would become sound if the export were not truncated — the failure is
missing history, not a flaw in the replay logic.*

### 7d. Why the false positives are R2L and U2R specifically

The reversed flows of §7a are off-distribution — they cannot occur in NSL-KDD.
A softmax has no "I don't know" output, so the model must assign them to one of
five classes. Which one is decided by which decision regions are largest.

Training data says these flows should be Normal or Probe. `service=other` in
KDDTrain+ is **Normal 2,604 / Probe 1,689 / R2L 5 / U2R 3** — R2L is 0.1% of
it. Yet the live model called them R2L and U2R.

Measured directly: for one reversed flow from the dashboard, the **20 nearest
real training rows are 18 Normal, 1 R2L, 1 U2R** — and the model predicted
**U2R at 89.5% confidence**.

The cause was SMOTE. See §9.

### 7c. Handshake-only flows scored as complete sessions

456 connections carried exactly `20B / 32B` — bare TCP header pairs, i.e. a
SYN/SYN-ACK with no payload. **364 of them (79.8%) were flagged**, many as U2R
at >96% confidence.

These are incomplete or aborted handshakes being scored as if they were
finished sessions with meaningful byte counts.

**FIXED.** The cause was `len(pkt[IP].payload)`, which measures the whole
transport segment — TCP/UDP header included. NSL-KDD counts application data
only, so a bare SYN registered 20 bytes it never carried and every flow was
inflated by header bytes. Now measured as `len(pkt[TCP].payload)` /
`len(pkt[UDP].payload)`. Verified: a SYN/SYN-ACK pair now reports 0/0 bytes.

### 7e. Post-fix measurement

Re-measured after §7a and §7c were fixed. 453 connections over ~5 minutes.

Note on method: a running sensor holds its code in memory from process start,
so `app.py` was **restarted** (18:24:05) after the last code change (16:33:40).
Without that restart the measurement would have silently reported pre-fix
behaviour on a dashboard that looked perfectly healthy.

**The two targeted fixes worked:**

| Target | Before | After |
|---|---|---|
| R2L alerts (§7a direction bug) | 12.0% of connections | **0.7%** |
| `20B/32B` phantom sessions (§7c) | 456 rows, 364 flagged | **0** |

**The headline rate did not improve — it went 52.6% → 58.9%.**

That is a change in composition, not a regression. **82% of all alerts are now
`http_443s`** (219 of 267: DoS 178, Probe 41) — §7b, which was never fixed.
Removing the other causes left HTTPS as nearly the whole remainder.

**This comparison is not apples-to-apples.** 453 connections over ~5 minutes
versus 1,765 over ~11, with a different traffic mix and a more HTTPS-heavy
sample. The per-cause figures above are sound; the 52.6% → 58.9% headline is
not, and should not be quoted as a before/after.

**Projected residual.** Excluding `http_443s` and zero-payload flows:

```
32 alerts / 453 connections = 7.1%
```

So fixing §7b plus the zero-byte flows should land the system near 7%, not
near 50%. That is a projection from this sample, not a measurement.

**What the residual consists of.** All 45 U2R alerts carry `service='other'`:

| Count | Traffic |
|---|---|
| 23 | mDNS / Bonjour discovery (5353) |
| 17 | Google FCM push (5228) |
| 4 | ICMP |
| 1 | Apple push (5223) |

Modern background chatter that did not exist in 1999. It lands in `other` with
tiny payloads and falls into the SMOTE-inflated U2R region described in §9 —
the same mechanism as §7d, reached by different inputs.

**New issue found: zero-payload flows are still classified.** 52 connections
carried no application data in either direction; 39 were flagged (DoS 23,
U2R 14, R2L 2). The §7c fix corrected their byte counts from a phantom 20/32
to a truthful 0/0, but they are still emitted as connections and scored. A
flow with no payload is a handshake or a teardown, not a session, and NSL-KDD
contains almost no such records — so every verdict on one is an
off-distribution guess.

### What works

The dashboard software itself is sound. SSE streaming, severity colouring,
MITRE ATT&CK mapping, per-alert detail, and CSV export all functioned correctly
throughout. The defects are in detection semantics, not the application.

---

## 9. SMOTE vs class-weighted loss — the benchmark and the deployment disagree

**Motivation.** §7d showed SMOTE inflated the R2L and U2R decision regions:

| Class | Real samples | After SMOTE | Factor |
|---|---|---|---|
| Normal | 53,921 | 53,921 | 1.0× |
| DoS | 36,747 | 53,921 | 1.5× |
| Probe | 9,299 | 53,921 | 5.8× |
| R2L | 771 | 53,921 | 69.9× |
| **U2R** | **41** | 53,921 | **1,315×** |

SMOTE creates synthetic minority samples by interpolating between real ones —
53,880 synthetic U2R points from 41 real ones. Those interpolated regions
correspond to no observed traffic, and off-distribution inputs land in them.

**Hypothesis (mine).** Replacing SMOTE with inverse-frequency class-weighted
loss should reach the same class balance *without inventing data points*, so
decision boundaries would be drawn from real samples only and off-distribution
false positives would fall.

Verified before training that the weighting hits the same target: every class
ends with identical effective gradient mass (weight × count = 193.5), and a
U2R:Normal weight ratio of 1315:1 — matching SMOTE's 1,315× factor exactly.

**Result on the benchmark — slightly better:**

| Metric | SMOTE | Class-weighted |
|---|---|---|
| Accuracy | 78.43% | **79.43%** |
| **Macro-F1** | 0.59 | **0.60** |
| Weighted-F1 | 0.76 | **0.79** |
| DoS F1 | 0.88 | 0.87 |
| Normal F1 | 0.81 | **0.84** |
| Probe F1 | 0.75 | **0.78** |
| R2L F1 | 0.35 | **0.41** |
| U2R F1 | 0.18 | **0.11** |

**Result on false positives — substantially worse. The hypothesis was wrong.**

Test 1 — U2R precision on `KDDTest+` collapsed from 0.17 to **0.06** while
recall rose 0.19 → 0.48. Translated to counts: false U2R predictions rose from
~63 to **~501**.

Test 2 — take 5,000 **real benign** rows and add increasing Gaussian noise;
measure how readily each model calls them an attack:

| Noise σ | SMOTE flagged | Class-weighted flagged |
|---|---|---|
| 0.00 (unperturbed) | 1.8% | **4.5%** |
| 0.25 | 3.9% | 6.5% |
| 0.50 | 4.1% | 9.9% |
| 1.00 | 6.3% | **22.9%** |
| 2.00 | 12.5% | **47.3%** |

The class-weighted model is 2–4× more eager to call benign traffic an attack at
every noise level — **including at zero noise on clean, in-distribution rows**.

Test 3 — on uniform off-distribution probes, R2L's share rose from 11.7% to
**57.8%** (true base rate 0.9%).

**Why the hypothesis failed.** Class weighting has no anchor. It tells the
model "missing R2L costs 70× more than a false R2L," so the model expands R2L
to cover any uncertain territory. SMOTE's synthetic points at least sit on
line segments between real samples — an inflated region, but a *bounded* one.
Weighting tilts the boundary globally with nothing constraining how far.

**Caveat.** The comparison is not perfectly clean. Weighting the loss also
weights the validation loss, which changed the early-stopping criterion: the
weighted run stopped at epoch 24 with best weights at epoch 12, versus epoch 45
and best-at-33 for SMOTE. Some of the gap may be undertraining rather than the
weighting itself. Three independent tests agreeing makes the direction solid;
the magnitudes are less certain.

### 9a. Testing a gentler weighting — the effect is not proportional

If weighting causes the problem, a milder weighting should cause less of it.
Square-root weighting (`1/√n`) keeps the same class ordering but compresses the
U2R:Normal ratio from **1315:1 to 36:1** — a 36-fold reduction in how hard the
model is pushed toward rare classes.

To make this run comparable, `train.py` was also changed so that **validation
always uses an unweighted criterion** regardless of the training scheme. Early
stopping now measures the same quantity in every run, removing the confound
noted above. The sqrt run stopped at epoch 54, in the same range as SMOTE's 45.

**Benchmark — all three are indistinguishable:**

| | SMOTE | sqrt (36:1) | inverse (1315:1) |
|---|---|---|---|
| Accuracy | 78.43% | 79.26% | 79.43% |
| **Macro-F1** | **0.59** | **0.60** | **0.60** |
| R2L F1 | 0.35 | 0.35 | 0.41 |
| U2R F1 | 0.18 | 0.14 | 0.11 |

**False positives — a 3.8× spread:**

Percentage of 5,000 **real benign** rows called an attack:

| Noise σ | SMOTE | sqrt (36:1) | inverse (1315:1) |
|---|---|---|---|
| 0.00 | **1.8%** | 2.4% | 4.5% |
| 0.25 | **3.4%** | 6.9% | 6.5% |
| 0.50 | **4.2%** | 9.4% | 9.9% |
| 1.00 | **5.7%** | 20.6% | 22.9% |
| 2.00 | **12.5%** | 38.6% | 47.3% |

**The 36× reduction in weight ratio bought almost nothing.** At every noise
level from 0.25 upward, sqrt tracks inverse closely (6.9 vs 6.5, 9.4 vs 9.9,
20.6 vs 22.9) and sits nowhere near SMOTE.

So the effect is **not proportional to weighting strength**. It behaves like a
switch, not a dial: *any* loss weighting expands the minority regions, and
making it gentler does not meaningfully walk that back.

That supports the mechanism proposed above. Weighting has no anchor — even a
modest cost asymmetry tilts the boundary outward wherever the model is
uncertain, and uncertain territory is large. SMOTE's synthetic points, whatever
else is wrong with them, are pinned to line segments between real samples, so
the region they create is bounded by real data.

### 9b. Conclusion

**Macro-F1 cannot tell these three models apart** — 0.59, 0.60, 0.60. On the
metric this project reports, the choice of balancing method is a coin flip.

The same three models differ by **3.8×** in how often they flag benign traffic.

That is the sharpest result in this project: *the headline metric is blind to
the property that dominates the deployed system's behaviour.* Reporting
macro-F1 alone would have made this decision look like it didn't matter.

**SMOTE is the right choice here** — best false-positive behaviour at every
noise level, at no measurable benchmark cost. Not because resampling is
inherently better, but because it is measurably better *for this system, on
this traffic*.

Neither method addresses the root cause, which remains §7a and §7b.

### 9c. Methodology note — the first timed arm on MPS is not trustworthy

While timing a later experiment, a probe reported that training **with** SMOTE
was 10× *faster per epoch* than without it — despite SMOTE supplying 2.67× more
data. That is not something more data can do, so the number was measuring
something other than what it claimed.

Re-running the identical probe with the two arms **swapped** isolated it:

| probe order | arm | batches/epoch | s/epoch | ms/batch |
|---|---|---:|---:|---:|
| no-SMOTE first | no SMOTE | 788 | 79.12 | **100.41** |
| no-SMOTE first | SMOTE | 2,107 | 7.98 | 3.79 |
| SMOTE first | SMOTE | 2,107 | 7.79 | 3.70 |
| SMOTE first | no SMOTE | 788 | 2.91 | 3.69 |

Per-batch cost is constant at **~3.7 ms** in three of four cells. The single
outlier is whichever arm ran first in a fresh process. PyTorch's MPS backend
compiles and caches kernels on first use; one warm-up epoch of 788 batches did
not finish that compilation, while the SMOTE arm's 2,107-batch warm-up did —
which is why the artifact appeared in only one ordering.

**Consequences for how this repo measures things:**

1. Per-epoch wall time on MPS is meaningless unless the arm order is swapped or
   warm-up is sized in *batches*, not epochs.
2. SMOTE's real cost is exactly its batch ratio (2,107 / 788 = **2.67×** per
   epoch), plus roughly double the epochs before early stopping — about **5×**
   end to end. The 10× "speedup" was an artifact.
3. This nearly caused a real error: the artifact was briefly used as grounds to
   drop SMOTE from an experiment, i.e. to change what was being measured on the
   basis of a number that was wrong.

*Caveat: this measures wall time on one Apple Silicon machine with `app.py`
sniffing in the background at ~11% CPU. It says nothing about model quality —
identical training, different clock.*

---

## 10. One-hot vs numeric encoding of `service` — no measurable difference

**Question.** `service` is a categorical field one-hot encoded into 70 of the
model's 109 input columns — 64% of the input width. Would encoding it as a
single integer (0–69, alphabetical) instead cost accuracy?

**Setup.** Six runs: two encodings × three seeds (42, 7, 1234). Everything else
held identical — same loader, same `live` feature profile, same architecture,
same optimizer, schedule and early-stopping rule. `protocol_type` and `flag`
stay one-hot in both arms, so the only variable is `service`. The ordinal
mapping is fitted on **train only**, with unseen values falling to a sentinel,
so the arm does not leak test vocabulary.

| arm | seed | dims | test acc | macro-F1 | DoS | Normal | Probe | R2L | U2R | epochs |
|---|---|---|---|---|---|---|---|---|---|---|
| one-hot | 42 | 109 | 0.7795 | 0.5445 | 0.877 | 0.800 | 0.766 | 0.280 | 0.000 | 47 |
| one-hot | 7 | 109 | 0.7722 | 0.5399 | 0.875 | 0.793 | 0.731 | 0.301 | 0.000 | 80 |
| one-hot | 1234 | 109 | 0.7623 | 0.5256 | 0.876 | 0.782 | 0.705 | 0.266 | 0.000 | 62 |
| ordinal | 42 | 40 | 0.7780 | 0.5354 | 0.878 | 0.805 | 0.719 | 0.275 | 0.000 | 79 |
| ordinal | 7 | 40 | 0.7812 | 0.5400 | 0.876 | 0.807 | 0.754 | 0.263 | 0.000 | 41 |
| ordinal | 1234 | 40 | 0.7697 | 0.5237 | 0.875 | 0.799 | 0.687 | 0.257 | 0.000 | 61 |

```
test accuracy   one-hot 0.7713 +/- 0.0086   ordinal 0.7763 +/- 0.0059   gap +0.50 pp
macro-F1        one-hot 0.5367 +/- 0.0099   ordinal 0.5330 +/- 0.0084   gap -0.36 pp
```

**The two arms are indistinguishable.** Their ranges overlap on both metrics,
the gaps point in *opposite directions* (ordinal wins on accuracy, loses on
macro-F1), and both gaps are smaller than the 1.72 pp seed spread measured in
§2. Welch t-test: p = 0.46 (accuracy), p = 0.65 (macro-F1).

Per-class the largest movements — Normal +1.24 pp, Probe −1.39 pp, R2L
−1.72 pp — are all within that same seed noise and do not survive as findings.

**The epoch confound was checked and dismissed.** One-hot ran 47/80/62 epochs,
ordinal 79/41/61. The counts interleave with no arm-wise pattern; epoch count
tracks the seed, not the encoding.

**What this does and does not establish.**

Ordinal matches one-hot while using **40 input dimensions instead of 109** and
**54,789 parameters instead of 72,453** — 24% fewer, all of the difference in
layer 1. On NSL-KDD's benchmark, 69 of the model's 109 input columns are
carrying no measurable information.

That is a statement about the benchmark, not a recommendation. **The project
should stay on one-hot**, for a reason unrelated to accuracy: an unrecognised
service under one-hot produces an all-70-zeros vector, a state that occurs in
0 of 125,973 training rows (§7b) and can therefore be *detected* with
`service_columns.sum() == 0`. That test is the basis of the proposed "refuse to
classify" gate. Ordinal has no such state — every unknown must be assigned an
integer, which lands adjacent to real categories on the number line and is
indistinguishable from them downstream. **A tie on accuracy is decided by which
option preserves the ability to detect the failure, and one-hot is the only one
that does.**

*Caveats.* (1) Both arms were trained **without SMOTE** (for runtime; see §9c),
so absolute values are not comparable to the shipped 78.43%, and U2R F1 is 0.000
in every run — with 52 unresampled training rows the model never predicts the
class. Whether the encodings would also tie *with* SMOTE is untested. (2) The
architecture was not width-matched, so ordinal ran with 24% fewer parameters;
this is harmless given ordinal did not lose, but would confound a loss. (3) The
test set is **100% in-vocabulary** (§7b), so neither arm was evaluated on the
unknown-service condition that motivates the whole question. This experiment
measures in-distribution behaviour only — it cannot speak to `http_443s`.

---

## 11. "Restored best model weights" never restored anything

Reported by an external reviewer of the published branch; confirmed here.

`train.py` kept the best epoch aside and reloaded it before saving:

```python
best_state = model.state_dict().copy()   # snapshot the best epoch
...
model.load_state_dict(best_state)
print("  Restored best model weights.")
```

`state_dict()` does not copy anything. It returns a dict whose **values are
the model's live tensors**, and `optimizer.step()` mutates those tensors in
place. `.copy()` on a dict is shallow: new dict, same tensors. So `best_state`
tracked the model instead of snapshotting it, and the restore copied the
current weights onto themselves.

Measured:

```
same memory as the live parameter:            True
'saved best' changed after a later epoch:     True
deepcopy: 'saved best' changed after 5 epochs: False
```

**Which epoch actually shipped.** The checkpoint stores `input_dim`,
`num_classes`, `feature_profile`, `class_balance` — nothing about epochs, so
it cannot be read from the file. But `saved_model/ids_model.pth` and
`results/training_history.png` share an mtime to the second
(`2026-08-24 18:05:04`), so the plot is the published model's own curve. It is
annotated **early stop at epoch 45**, and `EARLY_STOP_PATIENCE = 12`.

> The published checkpoint holds **epoch-45** weights. The best-val-loss epoch
> was **33**. The restore was 12 epochs off.

This is structural, not bad luck: when early stopping fires, the loop breaks
exactly `patience` epochs *after* the best one, so under this bug the best
epoch can never be the one saved. Only a run that exhausts the epoch cap
without early stopping is unaffected — which is the seed-7 run in §2, and not
the published one.

**What this does and does not invalidate.** 78.43% / 0.59 macro-F1 are real:
`evaluate.py` loaded that exact file and measured that exact score. What was
false is the *provenance* — the repo said "best model" and shipped the
epoch-45 model. Same for the §2 seed table and all six runs of §10; each is a
correctly measured score of a differently-selected checkpoint than claimed.

**Why the effect on the number is probably small, and why that is not an
excuse.** Reading the same plot: val loss is worse at 45 (~0.042) than at 33
(~0.035), but val *accuracy* is marginally **higher** at 45 (~0.988 vs
~0.9865). And val accuracy sits at ~98.8% while test accuracy is 78.43% —
the KDDTest+ shift is so large that val-loss selection barely predicts test
performance. Selecting the "right" epoch may change little. That is a
prediction; it is not measured, and it does not repair the provenance claim.

**Why it was invisible.** Every ordinary signal stayed green: training ran,
early stopping triggered, the checkpoint loaded, evaluation produced a
plausible number, and the run *printed* that it had restored the best weights.
Nothing compares the saved tensors to the epoch they claim to come from. The
one artifact that could have exposed it — the epoch identity — was never
written to the checkpoint.

**Rejected alternative.** Snapshot to CPU with
`{k: v.detach().cpu().clone() for k, v in model.state_dict().items()}`. It
fixes the aliasing and saves MPS memory, but silently changes the tensors'
device, so `load_state_dict` later moves them back and the code has two device
transitions to reason about for no benefit at this model size (109 -> 5, a few
hundred KB). `copy.deepcopy` preserves device and is the obvious read.

**Fixed** in this commit, with `tests/test_best_weight_restore.py` (4 tests):
the failure mode itself is pinned, deepcopy is shown to survive later epochs,
restore is shown to rewind the model, and the call site is guarded by source
inspection so the shallow form cannot come back.

**Not done:** the model on disk has not been retrained. Every number in this
file still describes the epoch-45 checkpoint. Retraining will produce a
different model, and any changed number must be re-measured, not assumed.

---

## 12. `S0` and `REJ` cannot be produced by the sniffer

Found while checking an external reviewer's claim that `flags & 0x12` is not a
SYN+ACK test. It is not, and the consequence is larger than the reviewer
supposed.

`0x12` is `SYN(0x02) | ACK(0x10)`. `flags & 0x12` is truthy when **either**
bit is set, so it does not mean "SYN and ACK" — it means "SYN or ACK":

```
SYN      0x02   flags & 0x12 -> True    (flags & 0x12) == 0x12 -> False
ACK      0x10   flags & 0x12 -> True    (flags & 0x12) == 0x12 -> False
SYN+ACK  0x12   flags & 0x12 -> True    (flags & 0x12) == 0x12 -> True
PSH+ACK  0x18   flags & 0x12 -> True    (flags & 0x12) == 0x12 -> False
```

The mechanism the reviewer missed: **the client's own SYN satisfies the test.**
The packet that sets `syn_sent = True` sets `syn_ack_received = True` on the
very next line. Replaying the state machine over real flag sequences:

| sequence | should be | `syn_ack` now | `rejected` now | with `== 0x12` |
|---|---|---|---|---|
| `SYN` only | `S0` | True | False | `syn_ack=False` -> `S0` |
| `SYN`, `RST` | `REJ` | True | **False** | `rejected=True` -> `REJ` |
| `SYN`, `SYN+ACK`, `ACK` | `SF` | True | False | unchanged -> `SF` |
| `PSH+ACK`, `ACK` (mid-session) | `SF`-ish | established | False | **`established=False`** |

So `REJ` is unreachable — `self.rejected` requires `syn_sent and not
syn_ack_received`, which one packet has already made contradictory. And `S0`
is unreachable — it requires `not syn_ack_received`. A SYN with no reply comes
out as **`S1`** instead.

**Confirmed on real traffic.** 12,109 live alert records (`logs/`, Aug 24-25),
all `source=sniffer`:

| flag | count | share |
|---|---|---|
| `SF` | 11,243 | 92.8% |
| `RSTR` | 729 | 6.0% |
| `RSTO` | 129 | 1.1% |
| `S2` | 6 | 0.0% |
| `S1` | 2 | 0.0% |
| **`S0`** | **0** | — |
| **`REJ`** | **0** | — |

The two `S1` records are the predicted S0-mislabel: SYN seen, nothing after.

*Caveat:* this log holds alerts only, not all connections, so the population is
biased. The bias runs the right way for this claim — `S0` and `REJ` are strong
attack signatures in NSL-KDD, so genuine ones would be over-represented among
alerts, not hidden. Zero of 12,109 is therefore meaningful, though a full
connection dump would be stronger.

**Why this matters beyond one field.** `flag` is one of the 28 live features,
and this pins two of its values at unreachable. It also propagates:
`is_rej_error = flag == "REJ"` (lines 275, 347) can never fire, so
`rerror_rate`, `srv_rerror_rate`, `dst_host_rerror_rate` and
`dst_host_srv_rerror_rate` are **identically 0.0 in live capture** while
carrying real values in training. That is four more features silently pinned —
the same class of defect as §1 and §7, in a field the live profile claims is
observable.

**Not a one-line fix.** The strict mask alone breaks mid-session capture (last
row of the table): a connection first seen mid-flight would report
`established=False` and fall through to `S0`, inventing scans out of ordinary
traffic. The correct change is a strict SYN+ACK test *plus* an explicit,
separately-named mid-session fallback, so "we saw a real handshake" and "we
joined late and are assuming establishment" are distinguishable states rather
than one conflated boolean.

**Open.** Not fixed in this commit — §11 was taken first, one at a time. The
effect on the false-positive rate is unmeasured; note that `S2`/`S3` *are*
reachable and are counted as `serror` by NSL-KDD's convention (line 275),
which is a plausible false-positive driver worth testing separately.

---

## 13. The live dashboard stopped updating after 200 connections

Reported by an external reviewer; confirmed, and the effect is worse than
reported — not intermittent loss but a permanent, deterministic stall.

Two things were true at once. The SSE queue is a **sliding window**: newest
kept, oldest evicted at 200. The SSE reader tracked its place with an
**absolute list position**:

```python
last_idx = 0
while True:
    new_entries = classified_queue[last_idx:]
    last_idx = len(classified_queue)
```

A positional cursor is only meaningful while the list never forgets anything.
On the first eviction every surviving entry shifts down one index, so
`last_idx` no longer names an event — and because `len()` is now pinned at
200, it is re-pinned to 200 on every pass. `classified_queue[200:]` is `[]`
forever.

**Measured before the fix**, replaying the exact loop:

```
events produced : 600
events delivered: 200
first event silently dropped at #200
final queue len 200, client last_idx 200 -> slice q[200:] = []
```

**Why it was invisible.** It requires the queue to *saturate*. Every manual
run during development was shorter than 200 connections, so the feed always
worked while anyone was watching; on a real interface 200 connections is about
thirty seconds. Nothing errors — the socket stays open, the server keeps
serving, the browser keeps waiting. There is no signal anywhere except the
absence of new rows.

**The fix.** Stop counting positions, start naming events. `record_entry`
already assigns `entry["id"] = stats["total_connections"]` under `stats_lock`
— monotonic, assigned once, never reused, so it survives eviction. The reader
now filters on `id > cursor`, and the queue became a `deque(maxlen=200)` so
the cap is enforced by the container rather than by a trim at the call site
that a future edit could omit.

Adding SSE's `id:` field also made `Last-Event-ID` work, so a reconnecting
browser resumes instead of replaying the whole backlog as duplicates. The
header must be read outside the generator — inside it, Flask's request context
is already gone.

**Verified end to end against a running dashboard** (`SNIFFER_ENABLED=0` on
port 8099, driven through the real `/ingest` -> `record_entry` -> queue path):

```
ingested during test : 1,200      (queue cap 200 — saturated 6x)
streamed             : 800 unique, ids 401..1200
gaps inside range    : 0
duplicates           : 0
still delivering at the end: yes
```

Reconnect behaviour:

| client | result |
|---|---|
| fresh | 200 events (full backlog) |
| `Last-Event-ID: 1195` | 5 events, ids 1196–1200, nothing below the cursor |
| `Last-Event-ID: 999999` | 0 events, correctly quiet |
| `Last-Event-ID: not-a-number` | falls back to full backlog, no 500 |

*Note on the first run of this test:* pushing all 600 events faster than the
reader's 1 Hz poll delivered only ids 401–600. That is not the bug — it is a
200-entry backlog behaving correctly under burst. The test was re-paced below
the eviction rate so that continued delivery, not burst tolerance, was what
got measured. Worth recording because the first result looked like a failure
and was not.

**Rejected alternative.** Keep the list and have each client store the last
entry it saw, comparing by object identity or by value. That works but is
O(queue) per poll with no ordering guarantee, and it breaks silently if two
entries ever compare equal. The id already existed and is already unique;
inventing a second notion of "where am I" would have been the worse read.

Covered by `tests/test_sse_stream.py` (6 tests), including one that pins the
original positional stall so the reasoning stays checkable, and one that
asserts the queue's cap comes from `deque.maxlen` rather than a call-site trim.

---

## 14. Private trackers fragment the windowed features

Found while designing the log-ingest collector, after an external reviewer
argued the gateway and the sniffer produce different kinds of "connection".
They do, but the sharper problem is that they *count* separately.

**Nineteen of the 28 live features are not properties of a connection.**
`count`, `srv_count`, the four `*error_rate` families, `same_srv_rate`,
`diff_srv_rate`, `srv_diff_host_rate` and all ten `dst_host_*` fields answer
questions like "how many connections to this host in the last 2 seconds" or
"what fraction of the last 100 hit the same service". They exist only relative
to a window of *other* connections. Verified as an exact partition:

```
time-window derived : 9
host derived        : 10
observed by sender  : 9   -> dst_bytes, duration, flag, land, protocol_type,
                             service, src_bytes, urgent, wrong_fragment
overlap             : none
covers live profile : True   (9 + 19 = 28)
```

Each sensor process builds its own window. `gateway.py:66-67` instantiates
`TimeWindowTracker` and `HostTracker` at module level; `LiveFeatureExtractor`
instantiates its own pair at `feature_extractor.py:423-424`. Two processes,
two windows, and neither can see the other's traffic — so a host watched by
both is counted twice at half strength.

**Measured.** 60 connections to one host, one service, all `SF`, fed first to
a single tracker pair and then split alternately across two:

| feature | one tracker | two sensors |
|---|---|---|
| `count` | 60 | 30 |
| `srv_count` | 60 | 30 |
| `dst_host_count` | 60 | 30 |
| `dst_host_srv_count` | 60 | 30 |
| `dst_host_same_src_port_rate` | 0.0167 | **0.0333** |

Counts halve, which is the obvious half. The rate is the instructive half: it
*doubles*, because the denominator halved while the matching connection stayed
in the numerator. So fragmentation does not merely scale the features down —
it moves different features in opposite directions, and rates are exactly what
the model leans on for DoS and Probe.

**Why it is invisible.** It cannot appear with one sensor running, and this
repo has only ever run one. Of 12,109 live alert records, **all 12,109 carry
`source=sniffer` and none carry `source=gateway`** — so the fragmentation has
never actually occurred in any data measured here. It is latent, not observed.
That is precisely why it is worth recording before the collector is built: the
second sensor is the thing that triggers it, and adding sensors is the point
of the feature being built.

**Design consequence.** The collector — the only component that sees every
sender — must own one window and derive those 19 itself. A sender ships the 9
per-connection facts it genuinely observed. This is implemented in
`observation.py` (`FeatureAssembler`), with the split declared in
`feature_schema.py` and asserted at import to partition `LIVE_FEATURES`
exactly, so editing one tuple without the other fails loudly instead of
silently zero-filling a model input.

It also removes a second problem for free. The current `/ingest` accepts a
**finished verdict** (`gateway.py:158` classifies locally, then POSTs
`predicted_class`), so anything that can reach the dashboard can assert an
attack. If the collector accepts only observations and classifies them itself,
there is no verdict field to forge — the same move as bounding the SSE queue
with `deque(maxlen=...)` rather than a trim: make the wrong state
unrepresentable instead of guarding against it.

**Rejected alternative.** Keep per-sender trackers and reconcile the counts at
the collector. That needs every sender's full window on the wire, not just its
totals, since windows overlap in time and cannot be summed. Strictly more data
for a strictly worse result.

**What this does not establish.** The distortion is measured in the *features*,
not in the *verdicts*. Nothing here shows how much a halved `dst_host_count`
or a doubled rate changes the predicted class, or what it would do to the
false-positive rate. That needs a classification sweep and has not been run.

---

## 15. The dashboard hid every abstention

Found by opening the application and adding up the numbers on screen.

Replayed 115 observations through `/ingest` — 45 http, 30 https
(`http_443s`), 15 DNS, 25 zero-byte connections across a port range. The
classifier returned 60 Normal, 20 DoS, 5 U2R and **30 Unknown**. The dashboard
reported:

```
TOTAL CONNECTIONS  115
THREATS DETECTED    25
CLEAN TRAFFIC       60          25 + 60 = 85
Severity: CRITICAL 5, HIGH 20, MEDIUM 0, INFO 60   = 85
Attack Classification: DoS 20, Probe 0, R2L 0, U2R 5, Normal 60 = 85
```

**Thirty rows — 26% of all traffic — appeared in no summary panel.** The
per-connection table showed them correctly as `UNKNOWN / Unknown / 0.0%`; every
aggregate silently dropped them.

Cause: `templates/dashboard.html` iterated fixed literal lists —
`['CRITICAL','HIGH','MEDIUM','INFO']` for severity and
`['DoS','Probe','R2L','U2R','Normal']` for the class distribution. Both predate
the abstention gate (§7f), which introduced a sixth class and a fifth severity.
The `Unknown` counts were in `/api/stats` the whole time; nothing read them.

**Why it matters more than a cosmetic miscount.** Abstention is this project's
central design decision — the model refuses rather than guessing on a service
it never trained on. A dashboard that renders abstentions as absence reports
the opposite: it looks like 115 connections were confidently handled, when 30
were explicitly declined. It also inflates apparent coverage, which is exactly
the sort of quiet overstatement the rest of this file exists to prevent.

**Why it was invisible.** The numbers are only wrong in relation to each other.
No panel is internally inconsistent, nothing errors, and the live table — the
part anyone actually watches — is correct. It shows up only if you add the
severity rows and compare them to the total, which no test did.

**Fixed:** an `UNKNOWN` row in the severity grid and an `Unknown` bar in the
class distribution, both in neutral grey (`#64748b`) rather than a threat or a
clean colour, since an abstention is neither. Verified in the browser after the
fix: severity sums to 115 and the class distribution sums to 115.

**Rejected alternative.** Fold `Unknown` into `Clean Traffic`, so the two
existing cards add to the total. That is the reading the gate was built to
avoid — an unclassifiable connection is not an endorsed one, and §7f notes the
gate suppresses genuine HTTPS attacks by an unmeasured amount. Counting them as
clean would encode that unmeasured cost as zero.

**Not fixed:** the literal lists are still literals, just longer. A seventh
class would reintroduce the same bug. Deriving them from
`label_encoder.classes_` plus `SEVERITY_MAP` would close it properly.

---

## 16. Switching to UNSW-NB15 would make the false positives worse

The motivation was concrete: every connection worth watching in the target
deployment is HTTPS, NSL-KDD has no TLS vocabulary, and ~74% of live traffic
therefore abstains (§7f). UNSW-NB15 (2015) was the candidate replacement, and
a widely-repeated claim is that its `service` column contains `ssl`.

**The claim is technically true and practically worthless.** Measured on
`UNSW_NB15_training-set.csv` (175,341 rows, 45 columns):

| service | rows | share | attack rate |
|---|---|---|---|
| `-` | 94,168 | 53.71% | 61.2% |
| `dns` | 47,294 | 26.97% | 84.2% |
| `http` | 18,724 | 10.68% | 71.4% |
| `smtp` | 5,058 | 2.88% | 68.8% |
| `ftp-data` | 3,995 | 2.28% | 36.1% |
| `ftp` | 3,428 | 1.96% | 64.5% |
| `ssh` | 1,302 | 0.74% | 0.8% |
| `pop3` | 1,105 | 0.63% | 99.6% |
| **`ssl`** | **56** | **0.03%** | **100.0%** |

`ssl` is 56 rows — 0.03% of the dataset — and **every one of them is an
attack** (39 Exploits, 13 Generic, 4 DoS). There is not a single benign TLS
record. A model trained on this learns `ssl => attack`, so switching would
flag *100% of HTTPS traffic* rather than abstaining on it. Strictly worse than
the current behaviour, which at least declines to accuse.

Note also that the official feature documentation does not list `ssl` at all
— it defines `service` as "http, ftp, smtp, ssh, dns, ftp-data, irc and (-) if
not much used". The value exists in the published CSV but not in the schema
description, which is the kind of discrepancy that makes a summary a bad
substitute for opening the file.

The fallback is no better. HTTPS not labelled `ssl` lands in `-`, which is
**53.7% of the entire dataset at a 61.2% attack rate** — a catch-all with a
built-in lean toward "attack". That is `service='other'` (§8) under a new name.

### The finding underneath the finding

The comparison that matters is not the vocabulary. It is the **base rate**:

| corpus | rows | attack rate |
|---|---|---|
| NSL-KDD `KDDTrain+` | 125,973 | **46.5%** |
| UNSW-NB15 training set | 175,341 | **68.1%** |
| this project's own live capture (§7) | 4,508 | **~0%** |

Both benchmark corpora are lab-balanced. Real traffic is overwhelmingly
benign. A classifier trained where attacks are 46.5% of examples carries that
prior into deployment and over-predicts attack; one trained at 68.1% carries a
*stronger* one. **That is the mechanism behind the false-positive rate, and no
dataset in this family fixes it — UNSW-NB15 makes it worse.**

This also reframes §9's result. Four class-balance strategies produced
macro-F1 within 0.59-0.60 while their false-positive rates differed 3.8x; the
strategies were all adjusting the same mismatched prior, and macro-F1 on a
balanced test set cannot see a prior error at all.

### What actually follows

The correct lever is not a new corpus but the **decision rule**. `argmax` over
softmax outputs implicitly accepts the training prior. Choosing a threshold on
the attack probability — calibrated against known-benign capture, of which
this project has 4,508 connections — targets the deployment base rate directly
and costs one function, no retrain. Untested here; recorded as the next
experiment rather than a claim.

### What the relabel actually restored, and what it did not

With `IDS_HTTPS_POLICY=relabel`, an all-HTTPS workload of 80 connections
classified 80/80 `Normal` — previously 80/80 `Unknown`. Zero false positives on
that benign workload.

But "classifies" is not "detects". Probing four HTTPS flow shapes through the
live collector:

| shape on port 443 | verdict |
|---|---|
| ordinary request/response | `Normal` 99.2% |
| zero-payload burst, `RSTR` | **`DoS` 100.0%** |
| 900 KB upload, no response | `Normal` 99.2% |
| 900 s duration, 20 B each way | `Normal` 99.5% |

So the relabel restores detection for flow shapes NSL-KDD contains — the
zero-payload burst is recognisably its DoS signature — and leaves the model
blind to shapes it never had: bulk exfiltration and low-and-slow beaconing both
read as `Normal` with >99% confidence. That is a property of the 1998 label
set, not of the relabel, and no threshold fixes it.

The honest summary is that the gate traded false positives for missed attacks
in one direction, and the relabel trades them back in the other. Neither is
measured against ground truth, because this capture has none.

**What this does not establish.** Nothing here says UNSW-NB15 is a bad dataset,
only that it does not solve *this* problem. Its per-flow features (`sttl`,
`swin`, `tcprtt`, `synack`, `ackdat`, and the `ct_*` family, the last computed
over the same 100-connection window as `HostTracker`) are richer than
NSL-KDD's and would suit a project that measured them. The measurement here is
about vocabulary coverage and base rate, not about feature quality.

---

## 17. The model's blind spots, and what a rule layer is actually worth

### The blind spots are structural, not tuning

Probing the live model over two flow shapes, everything else held at a benign
HTTPS baseline:

```
SWEEP 1 — outbound volume (dst_bytes=0, duration=1)
   src_bytes         1,000  -> Normal   98.9%
   src_bytes        10,000  -> Normal   98.9%
   src_bytes       100,000  -> Normal   98.8%
   src_bytes     1,000,000  -> Normal   98.4%
   src_bytes    10,000,000  -> Normal   99.2%
   src_bytes   100,000,000  -> Normal   64.1%
   src_bytes 1,000,000,000  -> Probe   100.0%

SWEEP 2 — duration (20 B each way)
   duration        1s  -> Normal  98.9%
   duration      900s  -> Normal  99.3%
   duration    3,600s  -> Normal  99.9%
   duration   42,908s  -> Normal 100.0%
```

Sweep 1: flat from 1 KB to 10 MB. The model only reacts at 100 MB, and at 1 GB
it says `Probe` — it is not recognising exfiltration, it has left the training
distribution.

Sweep 2 is the striking one: **confidence in `Normal` rises monotonically with
duration**, reaching 100.0% at 42,908 s (11.9 hours). The longer a beacon
runs, the surer the model is that nothing is wrong.

**The model is not malfunctioning.** It is reporting what it was taught:

| shape in `KDDTrain+` | share labelled normal |
|---|---|
| `duration` > 900 s | **60.9%** |
| `duration` > 3,600 s | **49.1%** |
| `src_bytes` > 1 MB | **78.0%** |

A multi-megabyte upload genuinely is benign in that corpus 78% of the time. No
threshold on the model's output can contradict a labelled fact, and neither
class rebalancing (§9) nor a dataset swap (§16) reaches it. Only a detector
that never consults the model can.

### Thresholds chosen by measurement

Swept against the 67,343 benign rows of `KDDTrain+`, reading off where the
false-positive count collapses:

| rule | threshold | benign rows flagged |
|---|---|---|
| bulk outbound | 1 MB | 232 (0.34%) |
| bulk outbound | **5 MB** | **9 (0.013%)** |
| low-and-slow | 512 B cap | ~1,340 (2.0%) — unusable |
| low-and-slow | **128 B cap**, 900 s | **16 (0.024%)** |

*Caveat:* NSL-KDD is 1998-scale traffic. 5 MB was extraordinary then and is
unremarkable now, so the real false-positive rate on modern traffic is
certainly higher. These are starting points to recalibrate against a benign
capture of the monitored network, which this project does not have — its alert
log records only attacks (§8).

### So is the model redundant?

The bulk-outbound rule was later exercised end to end under a real 9 MB upload
in §21: the model said Normal at 0.995 and only the rule caught it.

The question is whether rules could just replace it. Measured on `KDDTest+`
(22,544 rows, 12,833 attacks), running both independently:

| attacks caught by | count | share |
|---|---|---|
| **model only** | **8,896** | **69.3%** |
| rules only | 449 | 3.5% |
| both | 23 | 0.2% |
| neither | 3,465 | 27.0% |

| false positives on 9,711 benign rows | count | rate |
|---|---|---|
| model | 468 | 4.82% |
| rules | 4 | **0.04%** |

Three things follow, and none of them is "the rules won".

1. **The model does the work.** 69.3% of attacks are found by the model and by
   nothing else; rules alone find 3.5%. If rules could substitute, those
   numbers would be reversed.
2. **They are complementary, not redundant.** The overlap is 23 attacks —
   **0.2%**. They are almost disjoint, which is the whole argument for running
   both. The 449 attacks only the rules catch are the model's structural blind
   spot, priced exactly.
3. **They trade precision against coverage.** The rules are ~100x more precise
   (0.04% vs 4.82% FP) and find ~20x fewer attacks. Neither number is better
   on its own; they are different instruments.

The uncomfortable part, stated plainly: **27.0% of attacks are caught by
neither.** That is the honest ceiling of this system on this corpus, and no
arrangement of the two layers moves it.

### Why the layers are kept apart

A rule hit is reported in `heuristic_flags`, never merged into
`predicted_class` or `is_attack`. A hand-written rule and a classifier output
are different kinds of evidence — one is a hypothesis someone wrote down, the
other is a pattern induced from 125,973 examples. Averaging them would make
both unreadable, and would hide which one fired.

Covered by `tests/test_heuristics.py` (13 tests), including that a large upload
with a large reply is a file sync and must stay silent, and that the module
never imports the classifier it exists to compensate for.

---

## 8. Open issues

Known, unfixed at time of writing. Resolved in commit `514ea36`: stale `input_dim=122` in `model.py`, the port-5000 docstring in `app.py`, four tracked `__pycache__/*.pyc` files, and 632 pre-fix alert records in `logs/alerts_2026-03-0{8,9}.jsonl` (500 of them U2R, almost all false positives from §7a and §7b).

| Issue | Location | Severity |
|---|---|---|
| ~~`http_443s` matches no model vocabulary~~ | `app.py` | **Fixed** — abstention gate, §7f. Was 89.9% of all alerts |
| Rule thresholds calibrated on 1998-scale traffic | `heuristics.py` | Medium — §17; needs recalibration against a modern benign capture |
| Training base rate (46.5%) vs deployment (~0%) drives false positives | `train.py` / decision rule | **High** — §16; threshold calibration is the untested next step |
| **Zero-payload flows are still classified** | `feature_extractor.py` | **High** — 39 of 52 flagged; see §7e |
| Modern protocols (mDNS, FCM, Apple push) map to `service='other'` | `feature_extractor.py:28` | **High** — now the largest remaining source: 126 of the predicted 153 residual alerts (§7f). In-vocabulary, so the §7f gate does not apply |
| Alert log records only attacks, and omits count/rate features | `app.py` | Medium — only **6 of 28** live features are recoverable from an alert record (`duration`, `protocol_type`, `service`, `flag`, `src_bytes`, `dst_bytes`); the 22 missing are `land`, `wrong_fragment`, `urgent` and every `count`/rate/`dst_host_*` field. Combined with 0 Normal rows, this blocks offline re-analysis. Worked around with `IDS_FEATURE_DUMP` |
| ~~`/ingest` accepted an unauthenticated verdict~~ | `app.py` | **Fixed** — §14. Senders now post observations only; there is no verdict field to forge |
| `/__ids/config` changes the proxy target with no auth | `gateway.py:209` | **High** — binds 0.0.0.0; a caller can point the proxy at an arbitrary destination |
| **`S0`/`REJ` unreachable; 4 rerror features pinned at 0.0** | `feature_extractor.py:190` | **High** — §12. Needs a strict mask *plus* a named mid-session fallback |
| Dashboard aggregates use hardcoded class/severity lists | `templates/dashboard.html` | Low — §15 fixed the symptom; a new class would recur |
| Checkpoint records no epoch/seed provenance | `train.py:313` | Medium — §11 could only be diagnosed by an mtime match against a PNG |
| `saved_model/feature_profile.json` untracked | `saved_model/` | Low — `saved_model/` is gitignored; the other artifacts predate that rule and stayed tracked. Nothing reads the JSON (`require_live_compatible()` validates `feature_columns` directly), so a clone still runs |

### Repository state

All work described above is committed on branch
`live-feature-profile-and-gateway`, which is **pushed** to
`github.com/jateen321/Security` and public. **Not merged** — `main` remains
the default branch at the pre-gateway state containing the unservable 122-dim
model, and no pull request has been opened.

`saved_model/ids_model.pth` predates §11 and holds epoch-45 weights. Every
number in this file describes that checkpoint.

---

## Summary

Fourteen findings, all measured. The project's defensible claim is not its
accuracy score — it is that the score was interrogated until it gave up what
it was hiding.

### The through-line

1. Trained a model to 78.43% accuracy / 0.59 macro-F1 on NSL-KDD (§2).
2. Found it **could not be served**: 13 of its 41 inputs are unobservable at
   runtime (§1). Rebuilt the feature contract to 28 live features, made
   mismatch fail closed, and showed the cut was free (§2, §3).
3. Found a class-weighting path that had **never done anything** — the weights
   were computed after SMOTE had already equalised the classes, so every one
   came out 1.0. Verified bit-identical loss before deleting (§4).
4. Found the in-repo test harness was **validating its own authorship** rather
   than the model, and deleted it (§6).
5. Deployed against real traffic: **52.6% false positive rate**, later 33.6%.
   Attributed it to reversed connection direction (§7a), transport-header byte
   inflation (§7c), and a service label matching nothing in the vocabulary
   (§7b) — the last worth 89.9% of all alerts.
6. Answered §7b with **abstention** rather than a relabel: an all-zero service
   block occurs in 0 of 125,973 training rows, so it is detectable, and the
   check must precede `StandardScaler` because scaling destroys the signature
   (§7f). Measured that the obvious alternative — relabelling 443 to http —
   would not have helped: real port-80 traffic was already flagged at 38.0%
   with identical median bytes and duration (§7g).
7. Tested four class-balance strategies: **macro-F1 could not tell them apart
   (0.59–0.60) while their false-positive rates differed 3.8x** (§9).

### What the numbers are actually worth

- 78.43% is **one seed's draw**. Three seeds span 1.72 pp (§2). Any comparison
  smaller than that is noise.
- The majority-class baseline is **43.08%**, so the headline is ~35 pp of real
  signal, not 78 pp.
- One-hot vs ordinal encoding of `service` is a **statistical tie**
  (p=0.46/0.65) — the tie is broken by detectability, not accuracy (§10).
- An MPS timing artifact nearly caused a wrong design decision; only an
  ordering control caught it (§9c).
- **The published checkpoint is the epoch-45 model, not the best-val-loss
  model.** A shallow `.copy()` of `state_dict()` aliases the model's live
  tensors, so "restore best weights" was a no-op (§11). The scores are real;
  the provenance claim was not. Fixed, not retrained.

### Where the sensor still lies to the model

- **`S0` and `REJ` are unreachable.** `flags & 0x12` tests SYN *or* ACK, so the
  client's own SYN marks the handshake complete. Confirmed at 0 of 12,109 live
  alerts. Four `rerror` features are pinned at 0.0 live while carrying real
  values in training (§12). **Open.**
- **`service='other'`** swallows mDNS, FCM, ICMP and Apple push — the largest
  remaining false-positive source, and in-vocabulary, so the gate does not
  apply. **Open.**
- **NSL-KDD is from 1998–99.** A 2025 survey recommends against using it for
  benchmarking at all. No amount of tuning fixes that.

### Defects found in the serving path, not the model

- **The live feed went permanently silent after 200 connections.** A sliding
  window read by an absolute list index: on first eviction the cursor parks
  past the end forever. 200 of 600 events delivered (§13). Fixed and verified
  end to end — 1,200 events, 0 gaps, 0 duplicates.
- **Windowed features fragment across sensors.** 19 of 28 live features are
  properties of the stream, not of a connection. Private per-sensor trackers
  halve the counts and *double* the rates (§14). Fixed by moving the model and
  the window into the collector, which also removed a forgeable verdict from
  the wire.

### The honest framing

Benchmark numbers are common. What is not common is a measured deployment gap
with an attributed root cause, a demonstration that the headline metric is
blind to the property that decides usability, and a record of the hypotheses
that were tested and turned out to be wrong — the SMOTE timing explanation
(§9c), the 443-relabel (§7g), and the export-replay reconstruction (§7h) among
them.

**Current state.** §7a, §7c, §7f, §11, §13 and §14 are fixed and covered by
regression tests (40 tests). §7b's gate suppresses genuine HTTPS attacks by an
unmeasured amount. §12 and the `service='other'` problem are open. The 33.6%
figure predates the gate; the post-gate rate of 153 alerts (3.4%) is
**predicted, not measured** — confirming it needs a sensor restart.

This inversion was later confirmed under a real `ab` flood: see §21, where
the DoS-flagged connections had mean `count` 3.97 against Normal's 23.0.

---

## 18. RAG gateway verification (2026-08-27)

**Routing.** Browser → gateway `:8081` → RAG/Vite `:3000` → FastAPI `:8000`.
The frontend now uses `/api`; Vite strips that prefix before forwarding.
Adding CORS origins alone did not route API traffic through the gateway.
Port 8081 serves its own `/__ids/config` page and proxies the RAG page at `/`.

**Verified locally:**

- Three direct requests to port 3000 added **0 IDS records**; three through
  port 8081 added **3**, all classified Normal.
- After the routing fix, the browser loaded **45 sources**. Selecting a saved
  conversation returned HTTP 200 and increased IDS records **336 → 337**.
- An ordinary page load increased records **313 → 336** and DoS alerts
  **12 → 15**. These are suspected false positives; their cause and the general
  false-positive rate remain unverified.

**Limits.** This records HTTP observations, not individual packets:
`SNIFFER_ENABLED=0`. Direct access to ports 3000/8000 and outbound Gemini calls
bypass the gateway. Servers were localhost-only; Kali access, attack detection,
question submission, and uploads were not tested. The gateway does not block
attacks. Verification covered development mode only, with a 15-second timeout.

**Metadata bug.** The gateway displayed `localhost:3000:80`. Host/port parsing
was corrected in source; **54 tests passed**, but the running gateway was not
restarted and still used the old code.

---

## 19. The DoS false positives are edge-of-burst artifacts (2026-08-27)

Section 18 left 15 DoS alerts on an ordinary page load unexplained. They are
explained now, and the mechanism is the opposite of what it looks like.

**Setup.** The dashboard was restarted with `IDS_FEATURE_DUMP` so every
connection's complete 28-feature vector was written to disk, then the RAG app
was loaded through the gateway. 148 connections, 2 classified DoS.

**What separates them.** Averaged over the dump:

| feature | DoS mean | Normal mean |
|---|---|---|
| `count` / `srv_count` | 3.5 | 53.1 |
| `dst_host_count` | 29.5 | 67.1 |
| `srv_diff_host_rate` | 0.29 | 0.06 |
| `dst_bytes` | 105,280 | 28,727 |

`count` is the number of connections to the same host in the trailing two
seconds. **The DoS-flagged connections are the ones with almost no company.**

**Sweep, holding one real DoS vector fixed and varying `count`:**

```
count      class     conf          count      class     conf
1          DoS       0.8537        5          Normal    0.5787
2          DoS       0.7920        10         Normal    0.9470
3          DoS       0.6766        25         Normal    0.9982
4          DoS       0.5415        100        Normal    1.0000
```

The boundary is between 4 and 5, and it runs backwards: a lone connection is a
denial-of-service attack, and one hundred connections in two seconds is normal
with 100.0% confidence. Sweeping `dst_bytes` from 0 to 800 KB over the same
window state never changes the verdict (0.51 → 0.57, DoS throughout), so the
byte counts that look damning in the dashboard are not what drives it.

**Why the model is right about NSL-KDD and wrong here.** Measured in
KDDTrain+, restricted to `service=http`, `flag=SF`:

* Exactly one DoS attack uses HTTP at all: `back`, 859 of 859 rows.
* `back` has `count` **median 3, mean 3.5, max 19** (n=956).
* Normal HTTP has `count` **median 7, mean 9.5, max 90** (n=34,812).
* The DoS share peaks at 7.3% in the `count`=3–4 bucket and is 0.0% above
  `count`=21.

`back` is a 1998 Apache denial of service — a request with a very long URL of
repeated slashes. One request stalls a worker, so the capture shows it as *few*
connections, not many. The model learned that faithfully. A modern page load
then produces a 122-request burst whose first and last requests sit at
`count`=3–4, and those land exactly on the `back` signature.

**Why it was invisible.** The alerts arrive with plausible-looking evidence
attached: 205 KB inbound, a HIGH severity chip, and a real MITRE technique
(T1499). Every instinct says "large transfer, denial of service". The feature
that actually decided it is not displayed anywhere in the dashboard, and
`/api/alert/<id>` does not expose the derived features either — which is why
the earlier guess in §18 could not be settled by inspection.

**Two hypotheses were tested first and both failed**, which is worth recording
because both are the obvious ones:

* *Burst rate causes it.* 60 identical observations posted in 0.49 s: 60
  Normal, 0 DoS, confidence rising to 0.9997. Falsified.
* *Something in the byte profile causes it.* Replaying all 527 stored records
  back-to-back through a fresh assembler reproduced the Normal verdicts on 502
  and reproduced **none** of the 25 DoS — because a back-to-back replay puts
  every connection in one window, driving `count` up and out of the DoS region.
  The replay disagreeing on exactly the DoS rows was itself the clue.

**What this does not license.** The rate is not a measured false-positive rate:
2 in 148 here, 25 in 527 before the restart, and that earlier buffer spans two
gateway versions that keyed the same host two different ways
(`localhost:3000` and `localhost`), which fragments `dst_host_*` in the way
§14 describes. Treat the mechanism as established and the rate as not yet
measured.

**Not fixed.** A `count`-based suppression would be a threshold tuned to make
one symptom go away on one workload, and §17's rules were only accepted
because they were calibrated against 67,343 benign rows first. Recorded, and
left open.

---

## 20. What a public IP would have opened: the proxy target, and `/ingest` (2026-08-27)

Found while planning a GCP deployment, not by a scanner. The gateway binds
`0.0.0.0` and `POST /__ids/config` set the proxy target with no credentials.

**Demonstrated on the running gateway before the fix:**

```
current target: {"protected_url":"http://localhost:3000"}
anonymous POST /__ids/config  ->  HTTP 200
new target:     {"protected_url":"http://localhost:8080"}
GET :8081/      ->  <title>IDS - Intrusion Detection System</title>
```

One unauthenticated request and the gateway served a different application.

**Why a public IP makes that much worse.** The proxy forwards every client
header except ten hop-by-hop names:

```
connection, content-length, host, keep-alive, proxy-authenticate,
proxy-authorization, te, trailers, transfer-encoding, upgrade
```

`metadata-flavor` is not among them. Cloud instance metadata services are
guarded by requiring exactly that header, on the assumption that a confused
proxy will not send it. This one would. An anonymous client could therefore
retarget the gateway at the metadata service, supply the header itself, and
read the instance's service-account token — and the same path reaches anything
else private the instance can route to.

**Two controls, because either alone fails.** `IDS_GATEWAY_TOKEN` decides who
may change the target; `IDS_ALLOWED_TARGETS` decides what it may be changed
to. A token is the part most likely to leak — an env dump, a log line, a
screenshot — and the allowlist is what keeps a leaked token away from the
metadata service. Both default closed: with no token set, retargeting is
disabled entirely and the target stays at the startup `PROTECTED_URL`, because
the state that must be safe is the one nobody remembered to configure.

`hmac.compare_digest` rather than `==`, since a string comparison returns at
the first differing byte and leaks the correct prefix through timing. The
token is accepted from a header or a form field and never from the query
string, because URLs reach access logs, browser history, and `Referer`.

**Rejected: bind to `127.0.0.1` instead.** Cheaper and strictly safer, and it
makes the gateway useless — its entire function is to sit inline in front of
an application other machines reach. It also gives nothing against anything
already inside the network.

**Verified against the running gateway after the fix:**

| request | before | after |
|---|---|---|
| anonymous `POST /__ids/config` | 200, target changed | **403** |
| anonymous `GET /__ids/target` | 200, disclosed | **403** |
| valid token → `metadata.google.internal` | n/a | **403** |
| valid token → `169.254.169.254` | n/a | **403** |
| valid token → allowed origin | n/a | 200 |
| anonymous `GET /__ids/config` | showed the URL | 200, `(hidden — supply the token)`, 0 occurrences of the internal URL |

Proxying is unaffected: `/api/health` still returns the upstream body.
13 tests in `tests/test_gateway_auth.py`; 75 in the suite.

### The second endpoint: `/ingest`

Recorded here as open when the gateway was fixed, and closed the same day.

`/ingest` cannot be *retargeted*, so it is injection rather than proxying —
but whatever reaches it becomes rows, counts, and the windowed features every
later classification derives from. The dashboard binds `0.0.0.0`, so on a
public address anyone could push observations into the shared window that
§14 exists to keep single-owned. Forging a verdict is already impossible
(there is no verdict field on the wire), but forging *traffic* was not.

**The default had to be different from the gateway's.** Retargeting is an
administrative action, so defaulting it closed cost nothing. `/ingest` is the
primary data path: default it closed and a working local setup breaks on the
next restart. So the default is narrower rather than shut — **loopback only**,
which is exactly the local gateway — and `IDS_INGEST_TOKEN` is what opens it
to sensors on other hosts. Once a token is set it is the only rule; being on
loopback is not a second key.

`request.remote_addr` only, never `X-Forwarded-For` or `X-Real-IP`: the client
writes those headers, so consulting them would let any sender claim to be
loopback. Refusal happens before the payload is parsed, so an unauthorised
sender cannot probe the observation contract through validation errors either.

**Verified against the running dashboard:**

| request | result |
|---|---|
| `POST /ingest` from `127.0.0.1`, no token configured | 200 |
| same request to `192.168.0.113:8080` (off-host) | **403** |
| gateway page load through `:8081` | records 1 → 3, unaffected |

7 tests in `tests/test_ingest_auth.py`; 101 in the suite.

**What this does not fix.** The allowlist compares origins, so it does not
defend against DNS rebinding — an allowed hostname that later resolves to a
link-local address would still be reached. Blocking that needs resolution-time
IP checks, which is not implemented, and it is the one item from this pass
still open. The loopback default is also only as good as the network: anything
able to spoof a loopback source address, or any other process on the same
host, is trusted. Setting `IDS_INGEST_TOKEN` removes that assumption, and any
deployment with a public address should set it.

---

## 21. Behaviour under active attack: what the sensor sees, and what it cannot (2026-08-28)

Five attack classes were run against the live gateway on `:8081` (forwarding
to the RAG app), with the full 28-feature vector dumped per connection. This
validates §17 and §19 against real tools rather than swept inputs, and adds
three findings about what this sensor is structurally blind to. After all of
it the dashboard read **THREAT LEVEL: NOMINAL** — 38 alerts in 532 connections.

| # | attack | tool | verdict | what actually happened |
|---|---|---|---|---|
| 1 | HTTP flood, 500 req @ c=50 | `ab` | 34 DoS / 489 Normal | edges flagged, core passed |
| 2 | `back`-style long URL ×3 | `curl` | 1 DoS / 2 Normal | count-driven, not URL-driven |
| 3 | 9 MB upload | `urllib` | Normal 0.995 + **rule** | model blind, rule caught it |
| 4 | SQLi/XSS/log4shell in URL | `curl` | 3 DoS / 2 Normal | payload invisible; label is noise |
| 5 | port scan, 40 ports | sockets | **nothing recorded** | never reached the HTTP path |

**1 — Volumetric DoS is classified backwards, at scale.** The flood produced
523 records; the DoS ones had mean `count` **3.97** against the Normal ones'
**23.0**. The IDS flagged the quiet first-and-last edges of the flood — which
match the `back` signature — and called the 490-request middle of a
denial-of-service attack Normal. §19 measured this on one page load; a real
flood confirms it. The classifier's "DoS" detections during a flood are the
connections least characteristic of the flood.

**1b — The proxy itself degrades under the flood.** 500 requests at
concurrency 50 left the gateway unresponsive to a health check for ~57 seconds
while it drained. The single Python reverse proxy in front of a dev server is
the capacity limit, and a modest flood is an effective DoS against the *sensor*
regardless of what the model concludes. Not a model finding; a deployment one.

**3 — The model is blind to bulk exfil; the rule layer is not.** A 9 MB upload
classified `Normal` at **0.995** confidence — `src_bytes=9,000,174`,
`dst_bytes=0`. The model has no threshold that contradicts this (§17). The
`bulk_outbound` rule fired: *"9,000,174 B out vs 0 B in (>5,000,000 B and
>20:1)"*. This is the §17 design working end to end under a real transfer: the
classifier and the rule layer are complementary, and here only the rule saw it.

**4 — Payload attacks are invisible, and any label on them is coincidental.**
The SQLi, XSS, path-traversal and log4shell payloads all produced
`src_bytes=59` — identical to a benign request — because this sensor observes
flow shape, never URL or body content. Three of the five were labelled `DoS`,
but at `count=3` with the exact confidence (0.689) that benign count=3 traffic
gets: the label is the §19 artifact, not detection. A WAF's core job — seeing
malicious content — is outside this sensor's inputs by construction. It would
classify `' OR 1=1--` and `q=hello` identically.

**5 — A port scan is not seen at all.** A connect scan across 40 ports found 6
open services (3000, 5000, 7000, 8000, 8080, 8081) and added **zero** records.
The gateway only observes HTTP requests it proxies; a TCP scan of other ports
never becomes a proxied request, so it never reaches the sensor. This is the
sharpest limit of the whole design: NSL-KDD has an entire `Probe` class, the
model can output `Probe`, and the most classic probe — an nmap-style scan — is
structurally undetectable through an HTTP reverse proxy. A packet sniffer
(`SNIFFER_ENABLED=1`, root) would see it; the gateway path cannot.

### Second wave: five more attack types

| # | attack | verdict | finding |
|---|---|---|---|
| 6 | path brute-force, 25 paths | 3 DoS / 24 Normal | visible but **not detected** |
| 7 | method fuzzing (PUT/DELETE/TRACE) | 2 DoS / 2 Normal | method invisible (flag always SF) |
| 8 | HEAD flood, 15 req | 3 DoS / 12 Normal | count artifact again |
| 9 | non-HTTP garbage to `:8081` | no crash, 200 after | robust, but proxies anything |
| 10 | slowloris, 8 slow conns | **nothing recorded** | invisible **and** a sensor DoS |

**6 — HTTP recon is visible but not detected, which sharpens §5.** A
gobuster-style scan of 25 attacker paths (`.env`, `.git`, `.aws/credentials`,
`actuator/env`, `phpmyadmin`) produced 27 records — so unlike the port scan
(§21 attack 5) this recon *does* reach the sensor. But 24 of 27 were `Normal`
and the 3 `DoS` were the usual low-`count` artifact. The model has a `Probe`
class and still did not fire it: path enumeration and port scanning are both
probes, one is invisible and the other is visible-but-unrecognised. Neither is
caught.

**7, 8 — Method and flag carry no signal, as designed.** `TRACE`, `DELETE`,
`PUT` and `HEAD` classified exactly like `GET`, because the gateway sets
`flag="SF"` unconditionally (§12) and never observes the method. Confirmed, not
a regression.

**9 — The proxy is robust but indiscriminate.** Raw non-HTTP bytes to `:8081`
did not crash it — it stayed `200` — but it forwarded the garbage upstream as a
path rather than rejecting it. No safety issue here; worth knowing the proxy
will relay anything shaped vaguely like a request.

**10 — Slowloris is invisible and is simultaneously a DoS on the sensor.** Eight
connections that dripped headers and never completed produced **zero** records:
the gateway observes a connection only after the upstream request finishes, and
an incomplete request never forwards, so nothing is ever seen. Meanwhile those
connections occupy gateway threads — the same exhaustion that made a 500-request
flood stall the proxy for ~57s (§21 attack 1b). The one attack that most
directly threatens an inline proxy is the one it cannot record at all.

### What this establishes

The sensor detects one thing well and by rule, not by model: **bulk outbound
volume**. Everything the model claims to detect during these attacks is either
inverted (volumetric DoS) or coincidental to `count` (injection). Two entire
attack categories — content-based (injection) and non-HTTP (scanning) — are
outside its inputs and cannot be detected at any threshold. "THREAT LEVEL:
NOMINAL" during a live flood is an honest reflection of that, not a bug.

This is not a repair; it is a boundary. The resume-honest statement is that the
project is an HTTP *flow-shape* classifier with a rule layer for exfil, not a
WAF and not a network IDS, and it demonstrates — with measurements — exactly
where a flow-only model stops being able to help.
