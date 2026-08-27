# Network Intrusion Detection System — NSL-KDD, PyTorch, and what happened when it met real traffic

A five-class intrusion detector (DoS / Probe / R2L / U2R / Normal) trained on
**NSL-KDD**, served through a live packet sniffer and an inline reverse-proxy
gateway with a real-time dashboard.

It scores **78.43% accuracy, macro-F1 0.59** on the held-out benchmark.

Then it was pointed at real network traffic and flagged **33.6% of ordinary
browsing as an attack.**

Most of the engineering in this repo is about that second number: finding out
why, fixing what was fixable, and being precise about what wasn't. The full
record — including three hypotheses of mine that measurement destroyed — is in
**[findings.md](findings.md)**.

---

## The part worth reading

A model can be correct on its benchmark and still be wrong in deployment, for
reasons the benchmark is structurally unable to show you. Four examples from
this project:

**1. The model could not be served at all.** It was trained on all 41 NSL-KDD
fields, 13 of which describe authenticated session content — failed logins,
file creation, root-shell access. A packet sniffer cannot observe those,
especially under TLS, so serving code filled them with zeros. Training and
serving silently disagreed. Fixed by making the feature contract explicit
(`feature_schema.py`) and having the app **refuse to load** a model it cannot
feed. Dropping those 13 fields cost nothing: 77.80% → 78.43%.

**2. Connections were recorded backwards.** Direction was decided by whichever
packet arrived first, so if the sensor attached mid-session and saw a server
response first, a download was recorded as a large upload. This alone accounted
for **189 of 211 R2L alerts** in one live capture. Direction is now derived
from the ports themselves.

**3. Every HTTPS connection reached the model with no service value.**
`service` is one-hot encoded across 70 columns, so a known service sets exactly
one. Port 443 was mapped to the label `http_443s`, which matches **no** column
— pandas' `reindex` drops unknown columns silently — so all 70 arrived as zero.
That pattern occurs in **0 of 125,973** training rows. Softmax has no "I don't
know" output, so the model answered confidently anyway: **89.9% of every alert
this sensor raised was HTTPS traffic.**

**4. The headline metric was blind to the thing that mattered.** Comparing four
class-balancing strategies gave macro-F1 of 0.59 / 0.60 / 0.60 — indistinguishable.
The same models differed by **3.8×** in how often they flagged benign traffic.
Reporting macro-F1 alone would have made that decision look like it didn't matter.

## Abstention: the design decision I'd defend in an interview

For (3), the tempting fix is mapping port 443 to a real label. It loses. NSL-KDD's
actual `http_443` is **523 of 530 rows `neptune`** — mapping browsing onto it
labels your web traffic a SYN flood. Mapping to `http` asserts TLS traffic is
1999 cleartext HTTP.

So instead the classifier **refuses to answer**:

```python
# app.py — before scaling, because StandardScaler subtracts each column's
# training mean and turns the all-zero block all-nonzero (0.0 -> -5.77)
if df[service_cols].values.sum() == 0:
    return "Unknown", 0.0, {c: 0.0 for c in label_encoder.classes_}
```

`Unknown` is deliberately a **third state**, not `Normal` — calling it normal
asserts the traffic is benign, which the model equally cannot support.

A separate experiment ([findings.md §10](findings.md)) found that encoding
`service` as a single integer instead of 70 one-hot columns **ties on accuracy**
(0.7763 ± 0.0059 vs 0.7713 ± 0.0086 over three seeds) while using 40 input
dimensions instead of 109. The tie is broken here: ordinal encoding has no
"no value" state, so this gate could not be written against it. *When two
options tie on accuracy, the decision goes to the one that preserves your
ability to detect the failure.*

---

## Quick Start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python download_dataset.py
python train.py --feature-profile live
python evaluate.py
```

```bash
sudo venv/bin/python app.py      # dashboard + live sniffer, port 8080
```

Open **http://localhost:8080**. Run the tests with:

```bash
python -m unittest discover -s tests -v
```

## Deployment Modes

### Mode A — Local packet sniffer

The dashboard captures and classifies traffic on its own network interface.

```bash
sudo venv/bin/python app.py
```

### Mode B — Reverse-proxy gateway

Passive sniffing only sees traffic crossing its own NIC, so it **cannot**
observe attacks against a remote app you don't host. To protect an application
addressed by a URL, the IDS must sit *inline*.

```
client ─▶ GATEWAY (gateway.py, :8081) ─▶ PROTECTED APP (target URL)
              │
              ▼  POST /ingest  — observations, not verdicts
         DASHBOARD (app.py, :8080) — owns the model, classifies,
                                     derives the 19 windowed features
```

The sensor sends only the 9 per-connection facts it actually observed. The
other 19 live features are properties of the *stream*, so the dashboard — the
only component that sees every sensor — derives them from one shared window.
Private per-sensor windows fragment the counts and invert the rates
(findings 14). It also means no verdict travels on the wire, so a sensor
cannot manufacture an alert.

```bash
SNIFFER_ENABLED=0 python app.py                              # console only
PROTECTED_URL="https://your-app.example.com" python gateway.py
```

Retarget live at `http://localhost:8081/__ids/config`. Retargeting is off
unless `IDS_GATEWAY_TOKEN` is set, and a target is refused unless its origin
is in `IDS_ALLOWED_TARGETS` — the gateway binds `0.0.0.0`, and an
unauthenticated target change is an open proxy into whatever network the
gateway can reach. See findings.md section 20.

## Live feature contract

NSL-KDD fields 10–22 describe authenticated sessions and host activity. Packet
headers and a generic HTTP proxy cannot observe them reliably. The production
model uses the **live** profile: 28 observable network-flow fields, expanded to
109 columns. Those 13 content fields are excluded from training *and* inference
rather than filled with misleading zeros, and `require_live_compatible()` makes
loading a full-profile model in live mode a hard error.

## Model

| Layer | Config |
|-------|--------|
| Dense + BatchNorm | 256, ReLU, Dropout 0.3 |
| Dense + BatchNorm | 128, ReLU, Dropout 0.3 |
| Dense + BatchNorm | 64, ReLU, Dropout 0.2 |
| Dense | 32, ReLU |
| Output | 5 classes |

109 → 5, **72,453 parameters**. SMOTE, cosine LR, early stopping with
best-weight restore. `--class-balance {smote,inverse,sqrt,none}` selects exactly
one strategy; an earlier version applied SMOTE *and* class weighting together,
which computed every weight as 1.0 and silently did nothing.

## Results

Held-out `KDDTest+` (22,544 connections), live profile.

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| DoS | 0.96 | 0.81 | 0.88 | 7,460 |
| Normal | 0.70 | 0.95 | 0.81 | 9,711 |
| Probe | 0.78 | 0.73 | 0.75 | 2,421 |
| R2L | 0.85 | 0.22 | 0.35 | 2,885 |
| U2R | 0.17 | 0.19 | 0.18 | 67 |

**Accuracy 78.43% · Macro-F1 0.59 · Weighted-F1 0.76**

Three caveats that belong next to those numbers:

- **Accuracy is weak here.** Always predicting `Normal` scores **43%** on this
  split. Macro-F1 weights all five classes equally and cannot be inflated by
  ignoring the rare ones.
- **78.43% is one seed's draw.** Three runs differing only in random seed span
  **1.72 pp** (0.7623–0.7795). Any comparison inside ~2 pp is noise.
- **Low R2L/U2R recall is the benchmark behaving as designed.** `KDDTest+`
  deliberately contains attack variants absent from training — R2L is 0.79% of
  the training split but 12.80% of test, and U2R has 52 training examples. R2L
  precision 0.85 against recall 0.22 is the shape of it: when it fires it is
  usually right, it just misses what it never saw.

### Cost of the live profile

Same seed, architecture and schedule — only the feature list differs:

| | Full (41 fields) | Live (28 fields) |
|---|---|---|
| Accuracy | 77.80% | **78.43%** |
| Probe F1 | 0.72 | **0.75** |
| R2L F1 | 0.23 | **0.35** |
| U2R F1 | 0.24 | 0.18 |

The excluded fields are near-constant zeros for most rows, so they carried
little signal while adding 13 dimensions of noise.

## Honest limitations

- **The abstention gate suppresses genuine HTTPS attacks along with the false
  ones.** The capture used to develop it has no ground truth, so that cost is
  **unmeasured, not zero**.
- **HTTPS is classified as `http` by policy, not by the model's own
  vocabulary.** NSL-KDD has no TLS entry, so `IDS_HTTPS_POLICY=relabel`
  (default) treats port 443 as `http` and tags every such row in the dashboard.
  §7g measured that this buys verdicts, not correctness. Set
  `IDS_HTTPS_POLICY=abstain` to restore the gate.
- **Switching to a modern dataset does not fix this.** UNSW-NB15's `ssl`
  category is 56 rows of 175,341 and is **100% attack** — training on it would
  flag all HTTPS. Its base rate is 68.1% attack against ~0% in real traffic,
  versus NSL-KDD's 46.5%; the false-positive problem is a base-rate mismatch,
  not a vocabulary gap. See findings 16.
- **Roughly 74% of live traffic returned `Unknown` before the relabel policy.** That is the accurate
  statement of what a 1999-vintage dataset can do against modern encrypted
  traffic — NSL-KDD contains no concept of benign HTTPS.
- **The post-gate false-positive rate is predicted, not yet measured.** The
  prediction is 153 alerts (3.4%), down from 1,514 (33.6%); confirming it needs
  a sensor restart.
- **The largest remaining source is `service='other'`** — mDNS, FCM, ICMP and
  Apple push have no NSL-KDD equivalent. They are *in*-vocabulary, so the gate
  correctly does not apply, and they need a separate fix.
- **The checkpoint on disk is the epoch-45 model, not the best-val-loss
  model.** Early stopping snapshotted weights with a shallow `.copy()` of
  `state_dict()`, which aliases the model's live tensors, so "restore best
  weights" was a no-op and the run shipped 12 epochs past its best. The bug is
  fixed and tested; the model has **not** been retrained, so every number below
  and above describes the epoch-45 checkpoint. See findings 11.
- **`S0` and `REJ` are unreachable in live capture**, which also pins the four
  `rerror` features at 0.0 — they carry real values in training. Measured: 0 of
  12,109 live alerts. Unfixed. See findings 12.
- **A rule layer covers two shapes the model structurally cannot see**
  (`heuristics.py`): bulk outbound transfer and low-and-slow sessions. It never
  merges into the model's verdict. On `KDDTest+` the model finds 69.3% of
  attacks that the rules miss, the rules find 3.5% the model misses, and their
  overlap is **0.2%** — complementary, not redundant. Rules are ~100x more
  precise (0.04% vs 4.82% FP) and find ~20x fewer attacks. **27.0% of attacks
  are caught by neither**, which is this system's honest ceiling. See findings 17.
- **Classifying is not detecting.** With the relabel on, benign HTTPS scores
  80/80 `Normal` and a zero-payload burst on 443 is caught as `DoS` at 100%,
  but a 900 KB upload with no response and a 900-second 20-byte beacon both
  read `Normal` above 99%. NSL-KDD has no label for exfiltration or C2
  beaconing, and no threshold recovers what the label set never contained.
- **NSL-KDD is from 1998–99.** No amount of tuning makes it represent modern
  traffic. The honest fix for deployment is a modern dataset.

## Tests

```
tests/test_feature_extractor.py     direction rules, byte attribution, handshakes
tests/test_feature_schema.py        profile contracts, fail-closed model loading
tests/test_unknown_service_gate.py  abstention, incl. that the check precedes scaling
tests/test_observation.py           intake contract, one shared window vs fragmented
tests/test_heuristics.py            rule layer: fires, discriminates, ignores the model
tests/test_best_weight_restore.py   early-stopping snapshot independence
tests/test_sse_stream.py            live-feed cursor survives queue eviction
tests/test_gateway.py               proxy forwards the upstream body byte-for-byte
tests/test_gateway_auth.py          the runtime target is not anonymously changeable
tests/test_findings_hook.py         the findings.md hooks fire, and stay quiet, correctly
tests/test_ingest_auth.py           only loopback, or a token holder, may post observations
```

101 tests, `python -m unittest discover -s tests`.

## Project layout

```
feature_schema.py       offline/live feature contracts + fail-closed validation
preprocess.py           loading, one-hot encoding, scaling, artifact persistence
model.py                architecture
train.py                training, class-balance strategies, early stopping
evaluate.py             metrics, ROC/PR curves, confusion matrix
feature_extractor.py    live packet capture → NSL-KDD feature vectors
app.py                  Flask dashboard, classification worker, abstention gate
gateway.py              inline reverse-proxy sensor (no model — reports only)
observation.py          intake validation + collector-side feature derivation
heuristics.py           rule layer for the model's measured blind spots
findings.md             measured findings, failed hypotheses, open issues
```

**Stack**: PyTorch · scikit-learn · imbalanced-learn · scapy · Flask · pandas
**Dataset**: NSL-KDD (125,973 train / 22,544 test)
