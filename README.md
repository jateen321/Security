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
├── model.py                   # Neural network architecture (BatchNorm)
├── train.py                   # Training with SMOTE + early stopping
├── evaluate.py                # Evaluation + ROC/PR curves
├── predict.py                 # Classify single samples
├── feature_extractor.py       # Live packet capture + feature extraction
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

### 3. Launch live dashboard

```bash
sudo venv/bin/python app.py
```

Open **http://localhost:5000** in your browser.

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
