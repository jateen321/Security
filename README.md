# Neural Network-based Intrusion Detection System

A deep learning approach to real-time network intrusion detection using **PyTorch** and the **NSL-KDD** dataset. Features a live dashboard with packet capture, MITRE ATT&CK mapping, and threat severity classification.

## Project Structure

```
Security/
├── data/                      # Dataset (auto-downloaded, not in git)
├── saved_model/               # Trained model and preprocessing artifacts
├── results/                   # Evaluation plots (ROC, PR curves, etc.)
├── logs/                      # Alert logs (JSONL, auto-generated)
├── templates/
│   └── dashboard.html         # Live monitoring dashboard
├── static/
│   └── style.css              # Dark cybersecurity theme
├── download_dataset.py        # Download NSL-KDD dataset
├── preprocess.py              # Data preprocessing pipeline
├── model.py                   # Neural network architecture (BatchNorm)
├── train.py                   # Training with SMOTE + early stopping
├── evaluate.py                # Evaluation + ROC/PR curves
├── predict.py                 # Classify single samples
├── feature_extractor.py       # Live packet capture + feature extraction
├── replay_source.py           # Offline traffic source for demos (no root)
├── simulate_attacks.py        # Attack scenario suite + detection report
├── app.py                     # Flask web app with live dashboard
├── requirements.txt           # Python dependencies
└── README.md
```

## Quick Start

### 1. Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download dataset and train

```bash
python download_dataset.py
python train.py
python evaluate.py
```

### 3. Launch the dashboard

**Offline replay** — recommended for demos. Replays recorded NSL-KDD
connections through the live classification path. No root, no packet capture,
deterministic:

```bash
python app.py --replay              # ~3 connections/sec
python app.py --replay --rate 10 --seed 42
```

**Live capture** — classifies real traffic off the wire. Requires root:

```bash
sudo venv/bin/python app.py
```

Open **http://localhost:8080** in your browser (override with `--port`).

### 4. Run the attack simulation suite

Classifies 15 hand-built attack scenarios (three per class) and reports
per-class detection rates to `results/simulation_report.json`. Runs in
seconds and needs no dataset or capture:

```bash
python simulate_attacks.py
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

- `data/` and `logs/` are not tracked in git — run `download_dataset.py` to
  fetch the dataset; alert logs are generated at runtime.
- The trained model in `saved_model/` is committed (315 KB) so the dashboard
  and prediction scripts run without retraining first.

## Verified end-to-end

The full flow below was run from a clean clone into a fresh virtualenv on
Linux (CPU only, Python 3.11):

| Step | Time | Result |
|------|------|--------|
| `pip install -r requirements.txt` | ~1m45s | resolves scikit-learn 1.8, matching the saved artifacts |
| `python download_dataset.py` | ~2s | 125,973 train / 22,544 test rows |
| `python evaluate.py` | ~10s | 77.80% accuracy — reproduces the table above |
| `python train.py` | ~7 min | early-stops around epoch 33; retrain scored 78.49% |
| `python simulate_attacks.py` | ~5s | 10/15 scenarios detected |
| `python app.py --replay` | instant | dashboard populated, all five classes |
| `sudo python app.py` | instant | classifies real traffic off the wire |

Retraining is not required to run anything — the committed model covers the
dashboard, `predict.py`, and `simulate_attacks.py`.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Packet capture failed to start ... Operation not permitted` | live capture needs root | run with `sudo`, or use `python app.py --replay` |
| Dashboard loads but stays at 0 connections | live mode with no traffic on the interface | browse a site to generate traffic, or use `--replay` |
| `Address already in use` | port 8080 taken | `python app.py --replay --port 8099` |
| `Dataset not found` | dataset never downloaded | `python download_dataset.py` (or just use `--replay`, which falls back to the built-in scenarios) |
| `Trained model not found in saved_model/` | artifacts missing | `python train.py` |
| `InconsistentVersionWarning` on startup | scikit-learn newer than the pinned 1.8 | reinstall from `requirements.txt` |

Replay mode is deterministic with `--seed`, so `python app.py --replay --rate
10 --seed 42` produces the same sequence of connections every time.
