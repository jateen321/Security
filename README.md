# Neural Network-based Intrusion Detection System

A deep learning approach to real-time network intrusion detection using **PyTorch** and the **NSL-KDD** dataset. Features a live dashboard with packet capture, MITRE ATT&CK mapping, and threat severity classification.

## Project Structure

```
Security/
├── ids/                       # The package — all application code
│   ├── paths.py               # Filesystem layout, resolved once
│   ├── dataset.py             # NSL-KDD download
│   ├── preprocess.py          # Preprocessing pipeline + label mapping
│   ├── model.py               # Network architecture (BatchNorm)
│   ├── train.py               # Training: SMOTE + early stopping
│   ├── evaluate.py            # Evaluation + ROC/PR curves
│   ├── inference.py           # Classifier: model loading + prediction
│   ├── predict.py             # CLI for classifying one sample
│   ├── threat_intel.py        # Severity tiers + MITRE ATT&CK mapping
│   ├── capture.py             # Live packet capture + feature extraction
│   ├── replay.py              # Offline traffic source for demos (no root)
│   ├── simulate.py            # Attack scenario suite + detection report
│   └── app.py                 # Flask web app with live dashboard
├── tests/                     # pytest suite
├── templates/dashboard.html   # Live monitoring dashboard
├── static/style.css           # Dark cybersecurity theme
├── data/                      # Dataset (auto-downloaded, not in git)
├── saved_model/               # Trained model and preprocessing artifacts
├── results/                   # Evaluation plots (ROC, PR curves, etc.)
├── logs/                      # Alert logs (JSONL, auto-generated)
├── requirements.txt           # Pinned runtime dependencies
└── requirements-dev.txt       # Tests and linting
```

Every path that loads the model routes through `ids.inference.Classifier`, so
the dashboard, `ids.predict`, and `ids.simulate` cannot drift apart from the
numbers `ids.evaluate` reports.

## Quick Start

### 1. Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Dependency versions are capped — see the comments in `requirements.txt`,
including how to install the much smaller CPU-only build of PyTorch.

### 2. Download dataset and train

```bash
python -m ids.dataset
python -m ids.train
python -m ids.evaluate
```

### 3. Launch the dashboard

**Offline replay** — recommended for demos. Replays recorded NSL-KDD
connections through the live classification path. No root, no packet capture,
deterministic:

```bash
python -m ids.app --replay              # ~3 connections/sec
python -m ids.app --replay --rate 10 --seed 42
```

The dashboard header shows an amber **REPLAY (DEMO)** badge in this mode, so a
replay can never be mistaken for real captured traffic.

**Live capture** — classifies real traffic off the wire. Requires root:

```bash
sudo venv/bin/python -m ids.app
```

Open **http://localhost:8080** in your browser (override with `--port`).

### 4. Run the attack simulation suite

Classifies 15 hand-built attack scenarios (three per class) and reports
per-class detection rates to `results/simulation_report.json`. Runs in
seconds and needs no dataset or capture:

```bash
python -m ids.simulate
```

## Live Dashboard Features

- **Real-time packet capture** — Captures and classifies network traffic using scapy
- **Threat severity levels** — CRITICAL / HIGH / MEDIUM / INFO per connection
- **MITRE ATT&CK mapping** — Each attack class mapped to ATT&CK techniques
- **Threat level meter** — Dynamic threat assessment based on alert rate
- **Alert logging** — Persistent JSONL audit trail in `logs/`
- **CSV export** — Download all captured connections via `/api/export`
- **Top communicator tracking** — Most active source and destination IPs

## MITRE ATT&CK Mapping

| Attack Class | Tactic | Technique |
|-------------|--------|-----------|
| DoS | Impact | T1499 - Endpoint Denial of Service |
| Probe | Reconnaissance | T1046 - Network Service Discovery |
| R2L | Initial Access | T1078 - Valid Accounts / T1110 - Brute Force |
| U2R | Privilege Escalation | T1068 - Exploitation for Privilege Escalation |

## Model Architecture

| Layer | Config |
|-------|--------|
| Dense + BatchNorm | 256 units, ReLU, Dropout 0.3 |
| Dense + BatchNorm | 128 units, ReLU, Dropout 0.3 |
| Dense + BatchNorm | 64 units, ReLU, Dropout 0.2 |
| Dense | 32 units, ReLU |
| Output | 5 classes (Softmax via CrossEntropy) |

**Parameters**: 75,781 | **Training**: SMOTE + class-weighted loss + cosine LR + early stopping

## API Endpoints

All endpoints are served on port **8080** by default.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Live monitoring dashboard |
| `/stream` | GET | SSE stream of classified connections |
| `/api/stats` | GET | Current IDS statistics (JSON) |
| `/api/mitre/<class>` | GET | MITRE ATT&CK details for attack class |
| `/api/alert/<id>` | GET | Detailed alert information |
| `/api/export` | GET | Export all connections as CSV |

## Evaluation Results

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| DoS | 0.95 | 0.83 | 0.89 |
| Normal | 0.69 | 0.97 | 0.81 |
| Probe | 0.85 | 0.62 | 0.72 |
| R2L | 0.70 | 0.14 | 0.23 |
| U2R | 0.17 | 0.39 | 0.24 |

**Overall Accuracy**: 77.80% | **Dataset**: NSL-KDD (125,973 train / 22,544 test)

The weak R2L recall and U2R precision are expected on this benchmark: the
NSL-KDD test set deliberately contains attack types absent from the training
set, and those two classes are the rarest. They are reported here rather than
hidden behind the headline accuracy figure.

## Notes

- `data/` and `logs/` are not tracked in git — run `python -m ids.dataset` to
  fetch the dataset; alert logs are generated at runtime.
- The trained model in `saved_model/` is committed (315 KB) so the dashboard
  and prediction scripts run without retraining first.
- Tests that need the dataset skip cleanly on a fresh clone; the committed
  model means the inference tests still run.

## Development

```bash
pip install -r requirements-dev.txt
pytest -q          # 28 tests
ruff check .
```

CI runs both on every push, against Python 3.10 and 3.12.

## License

MIT — see [LICENSE](LICENSE).

## Verified end-to-end

The full flow below was run from a clean clone into a fresh virtualenv on
Linux (CPU only, Python 3.11):

| Step | Time | Result |
|------|------|--------|
| `pip install -r requirements.txt` | ~1m45s | resolves scikit-learn 1.8, matching the saved artifacts |
| `python -m ids.dataset` | ~2s | 125,973 train / 22,544 test rows |
| `python -m ids.evaluate` | ~10s | 77.80% accuracy — reproduces the table above |
| `python -m ids.train` | ~7 min | early-stops around epoch 33; retrain scored 78.49% |
| `python -m ids.simulate` | ~5s | 10/15 scenarios detected |
| `python -m ids.app --replay` | instant | dashboard populated, all five classes |
| `sudo python -m ids.app` | instant | classifies real traffic off the wire |
| `pytest -q` | ~5s | 28 tests pass (2 skip without the dataset) |
| `ruff check .` | <1s | clean |

Retraining is not required to run anything — the committed model covers the
dashboard, `ids.predict`, and `ids.simulate`.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Packet capture failed to start ... Operation not permitted` | live capture needs root | run with `sudo`, or use `python -m ids.app --replay` |
| Dashboard loads but stays at 0 connections | live mode with no traffic on the interface | browse a site to generate traffic, or use `--replay` |
| `Address already in use` | port 8080 taken | `python -m ids.app --replay --port 8099` |
| `Dataset not found` | dataset never downloaded | `python -m ids.dataset` (or just use `--replay`, which falls back to the built-in scenarios) |
| `Trained model not found in saved_model/` | artifacts missing | `python -m ids.train` |
| `InconsistentVersionWarning` on startup | scikit-learn newer than the pinned 1.8 | reinstall from `requirements.txt` |

Replay mode is deterministic with `--seed`, so `python -m ids.app --replay
--rate 10 --seed 42` produces the same sequence of connections every time.
