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

**Training**: SMOTE + class-weighted loss + cosine LR + early stopping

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

## Legacy Full-Feature Baseline

These results belong to the earlier 41-feature offline model. They must not be
reported as live-sensor performance. Run `python evaluate.py` after retraining
with the live profile to produce deployment-relevant metrics.

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| DoS | 0.95 | 0.83 | 0.89 |
| Normal | 0.69 | 0.97 | 0.81 |
| Probe | 0.85 | 0.62 | 0.72 |
| R2L | 0.70 | 0.14 | 0.23 |
| U2R | 0.17 | 0.39 | 0.24 |

**Overall Accuracy**: 77.80% | **Dataset**: NSL-KDD (125,973 train / 22,544 test)
