"""
Attack Simulation and Detection Evaluation

Simulates realistic network traffic patterns for each attack class
and evaluates whether the IDS correctly detects them.

Attack scenarios:
  1. DoS  — SYN flood, Smurf, Neptune
  2. Probe — Port scan (nmap), host sweep
  3. R2L   — Brute force login, FTP write, phishing
  4. U2R   — Buffer overflow, rootkit, privilege escalation
  5. Normal — HTTP browsing, DNS lookup, SSH session

Usage:
    python simulate_attacks.py
"""

import os
import json
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from model import build_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def load_artifacts():
    checkpoint = torch.load(
        os.path.join(MODEL_DIR, "ids_model.pth"),
        map_location=torch.device("cpu"),
        weights_only=False,
    )
    model = build_model(checkpoint["input_dim"], checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "rb") as f:
        fc = pickle.load(f)

    return model, scaler, le, fc, checkpoint.get("feature_profile", "full")


def classify(features, model, scaler, le, fc):
    df = pd.DataFrame([features])
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS)
    for col in fc:
        if col not in df.columns:
            df[col] = 0
    df = df[fc]
    X = scaler.transform(df.values.astype(np.float32))
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        proba = torch.softmax(logits, dim=1).numpy()[0]
    idx = int(np.argmax(proba))
    return le.inverse_transform([idx])[0], float(proba[idx]), {
        le.inverse_transform([i])[0]: round(float(proba[i]), 4)
        for i in range(len(proba))
    }


# ── Attack Scenarios ─────────────────────────────────────────────────

def get_all_scenarios():
    """Return list of (name, expected_class, description, features) tuples."""
    scenarios = []

    # ══════════════════════════════════════════════════════════════════
    # DoS ATTACKS
    # ══════════════════════════════════════════════════════════════════

    # DoS 1: SYN Flood (neptune)
    # Rapid SYN packets, no handshake completion, all to same service
    scenarios.append((
        "SYN Flood (Neptune)",
        "DoS",
        "Massive SYN packets to port 80 without completing handshake. "
        "High count, 100% SYN error rate, flag=S0.",
        {
            "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "S0",
            "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 511, "srv_count": 511,
            "serror_rate": 1.0, "srv_serror_rate": 1.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 255, "dst_host_srv_count": 255,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 1.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 1.0, "dst_host_srv_serror_rate": 1.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # DoS 2: Smurf Attack
    # ICMP broadcast flood — massive src_bytes, very high count
    scenarios.append((
        "Smurf (ICMP Flood)",
        "DoS",
        "ICMP echo flood using broadcast amplification. "
        "Huge byte counts and connection counts, protocol=icmp.",
        {
            "duration": 0, "protocol_type": "icmp", "service": "ecr_i", "flag": "SF",
            "src_bytes": 1032, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 511, "srv_count": 511,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 255, "dst_host_srv_count": 255,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 1.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # DoS 3: Land Attack
    # Source IP = Dest IP (land=1)
    scenarios.append((
        "Land Attack",
        "DoS",
        "Source IP equals destination IP, causing a loop. land=1, flag=S0.",
        {
            "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "S0",
            "src_bytes": 0, "dst_bytes": 0, "land": 1, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 1, "srv_count": 1,
            "serror_rate": 1.0, "srv_serror_rate": 1.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 1, "dst_host_srv_count": 1,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 1.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 1.0, "dst_host_srv_serror_rate": 1.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # ══════════════════════════════════════════════════════════════════
    # PROBE ATTACKS
    # ══════════════════════════════════════════════════════════════════

    # Probe 1: Port Scan (nmap SYN scan)
    # Many connections to different services on same host, most rejected
    scenarios.append((
        "Port Scan (nmap SYN)",
        "Probe",
        "SYN scan hitting many ports rapidly. High count, low same_srv_rate, "
        "high diff_srv_rate, flag=REJ for closed ports.",
        {
            "duration": 0, "protocol_type": "tcp", "service": "other", "flag": "REJ",
            "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 300, "srv_count": 1,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.9, "srv_rerror_rate": 1.0,
            "same_srv_rate": 0.01, "diff_srv_rate": 0.99, "srv_diff_host_rate": 0.0,
            "dst_host_count": 255, "dst_host_srv_count": 1,
            "dst_host_same_srv_rate": 0.01, "dst_host_diff_srv_rate": 0.99,
            "dst_host_same_src_port_rate": 0.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.9, "dst_host_srv_rerror_rate": 1.0,
        }
    ))

    # Probe 2: Host Sweep (ipsweep)
    # Ping multiple hosts on the network
    scenarios.append((
        "Host Sweep (ipsweep)",
        "Probe",
        "ICMP pings to many different hosts on the subnet. "
        "Protocol=icmp, high srv_diff_host_rate.",
        {
            "duration": 0, "protocol_type": "icmp", "service": "eco_i", "flag": "SF",
            "src_bytes": 8, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 1, "srv_count": 50,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 1.0,
            "dst_host_count": 1, "dst_host_srv_count": 1,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 1.0, "dst_host_srv_diff_host_rate": 1.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # Probe 3: Service Version Detection
    # Connects to many services, short duration, reads banners
    scenarios.append((
        "Service Enumeration (satan)",
        "Probe",
        "Connects to multiple services briefly to read banners. "
        "Short durations, varied services, some rejected.",
        {
            "duration": 0, "protocol_type": "tcp", "service": "private", "flag": "S0",
            "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 200, "srv_count": 10,
            "serror_rate": 0.8, "srv_serror_rate": 1.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 0.05, "diff_srv_rate": 0.95, "srv_diff_host_rate": 0.0,
            "dst_host_count": 255, "dst_host_srv_count": 10,
            "dst_host_same_srv_rate": 0.04, "dst_host_diff_srv_rate": 0.96,
            "dst_host_same_src_port_rate": 0.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.7, "dst_host_srv_serror_rate": 0.9,
            "dst_host_rerror_rate": 0.05, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # ══════════════════════════════════════════════════════════════════
    # R2L ATTACKS
    # ══════════════════════════════════════════════════════════════════

    # R2L 1: FTP Brute Force (guess_passwd)
    # Many failed login attempts to FTP
    scenarios.append((
        "FTP Brute Force (guess_passwd)",
        "R2L",
        "Repeated failed login attempts on FTP service. "
        "num_failed_logins > 0, logged_in=0, many connections to ftp.",
        {
            "duration": 1, "protocol_type": "tcp", "service": "ftp", "flag": "SF",
            "src_bytes": 120, "dst_bytes": 300, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 4, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 50, "srv_count": 50,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 50, "dst_host_srv_count": 50,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.06, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # R2L 2: Unauthorized FTP Write (ftp_write)
    # Successful login followed by file creation on FTP
    scenarios.append((
        "FTP Unauthorized Write (ftp_write)",
        "R2L",
        "Logged in via FTP and created files. "
        "logged_in=1, num_file_creations > 0, is_guest_login=1.",
        {
            "duration": 30, "protocol_type": "tcp", "service": "ftp", "flag": "SF",
            "src_bytes": 4500, "dst_bytes": 300, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 2, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 3,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 1,
            "count": 2, "srv_count": 2,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 5, "dst_host_srv_count": 5,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.2, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # R2L 3: PHF web exploit
    # HTTP CGI attack with suspicious byte patterns
    scenarios.append((
        "PHF Web Exploit",
        "R2L",
        "Exploiting PHF CGI vulnerability via HTTP. "
        "Short HTTP connection with hot indicators.",
        {
            "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
            "src_bytes": 250, "dst_bytes": 1000, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 3, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 1,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 2, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 3, "srv_count": 3,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 10, "dst_host_srv_count": 10,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.1, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # ══════════════════════════════════════════════════════════════════
    # U2R ATTACKS
    # ══════════════════════════════════════════════════════════════════

    # U2R 1: Buffer Overflow
    # Long telnet session, root shell obtained
    scenarios.append((
        "Buffer Overflow (telnet)",
        "U2R",
        "Telnet session with buffer overflow leading to root shell. "
        "root_shell=1, logged_in=1, long-ish duration.",
        {
            "duration": 60, "protocol_type": "tcp", "service": "telnet", "flag": "SF",
            "src_bytes": 2000, "dst_bytes": 5000, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 3, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 1,
            "root_shell": 1, "su_attempted": 0, "num_root": 5, "num_file_creations": 0,
            "num_shells": 1, "num_access_files": 2, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 1, "srv_count": 1,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 3, "dst_host_srv_count": 3,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.33, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # U2R 2: Rootkit via su
    # su_attempted on a local session, gaining root
    scenarios.append((
        "Rootkit (su privilege escalation)",
        "U2R",
        "Local user attempts su to root. "
        "su_attempted=1, root_shell=1, short session.",
        {
            "duration": 10, "protocol_type": "tcp", "service": "telnet", "flag": "SF",
            "src_bytes": 400, "dst_bytes": 800, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 1, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
            "root_shell": 1, "su_attempted": 1, "num_root": 10, "num_file_creations": 2,
            "num_shells": 1, "num_access_files": 5, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 1, "srv_count": 1,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 2, "dst_host_srv_count": 2,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.5, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # U2R 3: Perl exploit
    # Using perl to escalate from nobody to root
    scenarios.append((
        "Perl Privilege Escalation",
        "U2R",
        "Exploiting perl scripts to escalate privileges. "
        "num_shells=1, num_access_files high.",
        {
            "duration": 5, "protocol_type": "tcp", "service": "ftp", "flag": "SF",
            "src_bytes": 300, "dst_bytes": 600, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 2, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 1,
            "root_shell": 0, "su_attempted": 0, "num_root": 3, "num_file_creations": 1,
            "num_shells": 1, "num_access_files": 4, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 1, "srv_count": 1,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 2, "dst_host_srv_count": 2,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.5, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # ══════════════════════════════════════════════════════════════════
    # NORMAL TRAFFIC
    # ══════════════════════════════════════════════════════════════════

    # Normal 1: HTTP Browsing
    scenarios.append((
        "Normal HTTP Browsing",
        "Normal",
        "Standard HTTP GET request. "
        "Short duration, moderate bytes, flag=SF, logged_in=1.",
        {
            "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
            "src_bytes": 181, "dst_bytes": 5450, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 8, "srv_count": 8,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 9, "dst_host_srv_count": 9,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.11, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # Normal 2: DNS Query
    scenarios.append((
        "Normal DNS Query",
        "Normal",
        "Standard DNS lookup. UDP, very short, small bytes.",
        {
            "duration": 0, "protocol_type": "udp", "service": "domain_u", "flag": "SF",
            "src_bytes": 46, "dst_bytes": 90, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 3, "srv_count": 3,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 20, "dst_host_srv_count": 20,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.05, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    # Normal 3: SSH Login
    scenarios.append((
        "Normal SSH Session",
        "Normal",
        "SSH login session. TCP, longer duration, encrypted traffic.",
        {
            "duration": 120, "protocol_type": "tcp", "service": "ssh", "flag": "SF",
            "src_bytes": 3000, "dst_bytes": 8000, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0,
            "count": 1, "srv_count": 1,
            "serror_rate": 0.0, "srv_serror_rate": 0.0,
            "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 5, "dst_host_srv_count": 5,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.2, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        }
    ))

    return scenarios


def main():
    print("=" * 70)
    print("  ATTACK SIMULATION & DETECTION EVALUATION")
    print("=" * 70)

    model, scaler, le, fc, feature_profile = load_artifacts()
    scenarios = get_all_scenarios()

    print(f"  Feature profile: {feature_profile}")
    if feature_profile == "live":
        print("  Content/session values in scenarios are intentionally ignored.")

    results_by_class = {"DoS": [], "Probe": [], "R2L": [], "U2R": [], "Normal": []}
    total_correct = 0
    total_tests = len(scenarios)

    print()
    for name, expected, desc, features in scenarios:
        predicted, confidence, probs = classify(features, model, scaler, le, fc)
        correct = predicted == expected
        total_correct += int(correct)

        status = "DETECTED" if correct else "MISSED"
        icon = "+" if correct else "X"

        results_by_class[expected].append({
            "name": name, "predicted": predicted,
            "confidence": confidence, "correct": correct,
        })

        print(f"  [{icon}] {name}")
        print(f"      Expected: {expected:>8s}  |  Predicted: {predicted:>8s}  "
              f"|  Conf: {confidence:.1%}  |  {status}")
        if not correct:
            # Show what it was classified as
            top2 = sorted(probs.items(), key=lambda x: -x[1])[:2]
            print(f"      Top predictions: {top2[0][0]}={top2[0][1]:.2%}, "
                  f"{top2[1][0]}={top2[1][1]:.2%}")
        print()

    # ── Summary ──────────────────────────────────────────────────────
    print("=" * 70)
    print("  DETECTION SUMMARY")
    print("=" * 70)
    print()
    print(f"  Overall: {total_correct}/{total_tests} scenarios detected correctly "
          f"({total_correct/total_tests:.0%})")
    print()
    print(f"  {'Class':>8s}  {'Tests':>6s}  {'Detected':>9s}  {'Rate':>6s}  {'Avg Conf':>9s}")
    print("  " + "-" * 50)

    for cls in ["DoS", "Probe", "R2L", "U2R", "Normal"]:
        r = results_by_class[cls]
        n = len(r)
        detected = sum(1 for x in r if x["correct"])
        avg_conf = np.mean([x["confidence"] for x in r]) if r else 0
        rate = detected / n if n > 0 else 0
        icon = "OK" if rate == 1.0 else "!!"
        print(f"  {cls:>8s}  {n:>6d}  {detected:>9d}  {rate:>5.0%}  {avg_conf:>8.1%}  {icon}")

    print()

    # Show misses
    misses = [(name, exp, r["predicted"], r["confidence"])
              for name, exp, _, _ in scenarios
              for r in results_by_class[exp]
              if r["name"] == name and not r["correct"]]

    if misses:
        print("  MISSED DETECTIONS:")
        for name, expected, predicted, conf in misses:
            print(f"    - {name}: expected {expected}, got {predicted} ({conf:.1%})")
    else:
        print("  All attack scenarios correctly detected!")

    print()
    print("=" * 70)

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report = {
        "timestamp": datetime.now().isoformat(),
        "feature_profile": feature_profile,
        "total_tests": total_tests,
        "total_correct": total_correct,
        "accuracy": round(total_correct / total_tests, 4),
        "per_class": {
            cls: {
                "tests": len(r),
                "detected": sum(1 for x in r if x["correct"]),
                "rate": round(sum(1 for x in r if x["correct"]) / max(len(r), 1), 4),
                "details": r,
            }
            for cls, r in results_by_class.items()
        },
    }
    report_path = os.path.join(RESULTS_DIR, "simulation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved to {report_path}")


if __name__ == "__main__":
    main()
