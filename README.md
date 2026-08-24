# Neural Network-based Intrusion Detection System

A deep learning approach to real-time network intrusion detection using **PyTorch** and the **NSL-KDD** dataset. Features a live dashboard with packet capture, MITRE ATT&CK mapping, and threat severity classification.

## Project Structure

```
Security/
├── data/                      # Dataset (auto-downloaded)
├── saved_model/               # Trained model and preprocessing artifacts
├── results/                   # Evaluation plots (ROC, PR curves, etc.)
├── logs/                      # Alert logs (JSONL, auto-generated)
├── templates/
│   └── dashboard.html         # Live monitoring dashboard
├── static/
│   └── style.css              # Dark cybersecurity theme
├── download_dataset.py        # Download NSL-KDD dataset
├── preprocess.py              # Data preprocessing pipeline
├── feature_schema.py          # Offline/live feature contracts
├── model.py                   # Neural network architecture (BatchNorm)
├── train.py                   # Training with SMOTE + early stopping
├── evaluate.py                # Evaluation + ROC/PR curves
├── predict.py                 # Classify single samples
├── feature_extractor.py       # Live packet capture + feature extraction
├── app.py                     # Flask web app with live dashboard
├── gateway.py                 # Inline reverse-proxy sensor
├── requirements.txt           # Python dependencies
└── README.md
```

## Deployment Modes

The IDS runs in two independent tiers so the **monitoring console** and the
**protected application** are cleanly separated.

### Mode A — Local packet sniffer (single machine)

The dashboard captures and classifies traffic on its own network interface.
Good for monitoring the host it runs on.

```bash
sudo venv/bin/python app.py        # dashboard + live sniffer, port 8080
```

### Mode B — Reverse-proxy gateway (protect an app by URL)

Passive sniffing can only see traffic that crosses its own NIC, so it **cannot**
observe attacks against a remote app you don't host. To protect an application
addressed by a URL, the IDS must sit *inline*. `gateway.py` is a WAF-style
reverse proxy: traffic flows through it to the target, it derives NSL-KDD
traffic features per connection, classifies them, and streams alerts to the
dashboard console running as a separate service.

```
attacker/client ─▶ GATEWAY (gateway.py, :8081) ─▶ PROTECTED APP (target URL)
                        │
                        ▼  POST /ingest
                   DASHBOARD CONSOLE (app.py, :8080)
```

```bash
# 1. Dashboard as a pure console (no local sniffer):
SNIFFER_ENABLED=0 python app.py

# 2. Gateway pointing at the app to protect:
PROTECTED_URL="https://your-app.example.com" python gateway.py

# 3. Send traffic through the gateway instead of directly to the app:
#    http://localhost:8081/  ->  forwarded to PROTECTED_URL
#    Set/change the target live at  http://localhost:8081/__ids/config
```

### Live feature contract

NSL-KDD fields 10-22 describe authenticated sessions and host activity, such
as failed logins, file creation, and root-shell access. Packet headers and a
generic HTTP proxy cannot observe those values reliably, particularly under
TLS. The production model therefore uses the **live** profile: 28 observable
network-flow fields. Those 13 content fields are excluded during training and
inference instead of being filled with misleading zero values.

The application rejects a legacy full-feature model in live mode. Retrain with
the live profile before starting either sensor. The **full** profile remains
available only for comparable offline NSL-KDD experiments.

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
python train.py --feature-profile live
python evaluate.py
```

For an offline 41-feature baseline:

```bash
python train.py --feature-profile full
```

### 3. Launch live dashboard

```bash
sudo venv/bin/python app.py
```

Open **http://localhost:8080** in your browser.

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

**Training**: SMOTE + cosine LR + early stopping (best-weight restore)

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Live monitoring dashboard |
| `/ingest` | POST | Receive classified events from a remote gateway |
| `/stream` | GET | SSE stream of classified connections |
| `/api/stats` | GET | Current IDS statistics (JSON) |
| `/api/mitre/<class>` | GET | MITRE ATT&CK details for attack class |
| `/api/alert/<id>` | GET | Detailed alert information |
| `/api/export` | GET | Export all connections as CSV |

## Results

Evaluated on the held-out `KDDTest+` split (22,544 connections). These are the
deployment-relevant numbers: the **live** profile is what both sensors run.

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| DoS | 0.96 | 0.81 | 0.88 | 7,460 |
| Normal | 0.70 | 0.95 | 0.81 | 9,711 |
| Probe | 0.78 | 0.73 | 0.75 | 2,421 |
| R2L | 0.85 | 0.22 | 0.35 | 2,885 |
| U2R | 0.17 | 0.19 | 0.18 | 67 |

**Accuracy**: 78.43% | **Macro-F1**: 0.59 | **Weighted-F1**: 0.76
**Dataset**: NSL-KDD (125,973 train / 22,544 test) | 72,453 parameters,
early-stopped at epoch 45

Accuracy alone is a weak measure on this dataset — always predicting `Normal`
scores 43% on the test split. Macro-F1 weights all five classes equally, so it
cannot be inflated by ignoring the rare ones.

### Cost of the live profile

Dropping the 13 unobservable content fields did not cost offline accuracy,
measured against the 41-feature baseline under identical hyperparameters
(same seed, architecture, schedule — only the feature list differs):

| | Full (41 fields) | Live (28 fields) |
|---|---|---|
| Accuracy | 77.80% | **78.43%** |
| DoS F1 | 0.89 | 0.88 |
| Normal F1 | 0.81 | 0.81 |
| Probe F1 | 0.72 | **0.75** |
| R2L F1 | 0.23 | **0.35** |
| U2R F1 | 0.24 | 0.18 |

The excluded fields are near-constant zeros for most rows, so they carried
little signal while adding 13 dimensions of noise. Removing them closes the
train/serve gap at no measurable accuracy cost.

### Why R2L and U2R recall are low

This is the benchmark behaving as designed, not a pipeline defect. `KDDTest+`
deliberately contains attack variants absent from training: R2L is 0.79% of
the training split but 12.80% of the test split, and U2R has just 52 training
examples. The detector is being scored on novel-attack generalisation.

The gap is visible in the training logs — validation loss 0.035 (98.9%
accuracy) against test loss 2.85 (78.4%). Validation is a random slice of the
training distribution; the test set is not. R2L precision of 0.85 against
recall of 0.22 shows the shape of it: when the model does flag R2L it is
usually right, it simply misses attack types it never saw.
