"""
Flask Web Application for the Live Intrusion Detection System.

Professional-grade features:
  - Live packet capture with real-time classification
  - Threat severity levels (Critical/High/Medium/Low/Info)
  - MITRE ATT&CK technique mapping per attack class
  - Alert logging to JSON-Lines file for audit trail
  - SSE streaming to live dashboard
  - Detailed stats and threat intelligence API
  - CSV export of captured connections

Usage:
    sudo venv/bin/python app.py

Then open http://localhost:8080 in your browser.
"""

import os
import hmac
import json
import time
import pickle
import threading
import csv
import io
from datetime import datetime
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import torch
from flask import Flask, render_template, Response, jsonify, request

from model import build_model
from feature_extractor import LiveFeatureExtractor
import heuristics
from feature_schema import OBSERVED_FEATURES, require_live_compatible
from observation import (
    FeatureAssembler, ObservationError, apply_service_policy, parse_observation,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Optional: path to append every connection's full feature vector as JSONL.
# Used to compare preprocessing choices offline against identical real traffic
# (see findings.md 7b). Off unless set.
FEATURE_DUMP = os.environ.get("IDS_FEATURE_DUMP", "")

# ── Who may post observations ────────────────────────────────────────
#
# /ingest is the dashboard's data path: whatever reaches it becomes rows,
# counts, and the windowed features every later classification is derived
# from. It cannot be retargeted the way the gateway could (findings 20), so
# this is injection rather than proxying — but the process binds 0.0.0.0, so
# on a public address anyone can push observations into the window.
#
# The gateway's admin endpoint could default closed at no cost. This cannot:
# it is the primary path, and refusing everything by default would break a
# working local setup on the next restart. So the default is narrower rather
# than shut — loopback only, which is exactly the local gateway — and a shared
# secret is what opens it to sensors on other hosts.
INGEST_TOKEN = os.environ.get("IDS_INGEST_TOKEN", "")
_LOOPBACK = frozenset(("127.0.0.1", "::1", "localhost"))


def _ingest_allowed(req):
    """(allowed, reason). Reason is for the 403 body, not for logs."""
    if INGEST_TOKEN:
        presented = req.headers.get("X-IDS-Ingest-Token", "")
        if hmac.compare_digest(presented, INGEST_TOKEN):
            return True, ""
        return False, "invalid or missing X-IDS-Ingest-Token"

    # No token configured. request.remote_addr only — never X-Forwarded-For,
    # which the client controls and can therefore claim to be loopback.
    if (req.remote_addr or "") in _LOOPBACK:
        return True, ""
    return False, ("remote observations require IDS_INGEST_TOKEN; "
                   "without it only loopback senders are accepted")

app = Flask(__name__)

# ── Threat Intelligence Mapping ──────────────────────────────────────

SEVERITY_MAP = {
    "Normal": {"level": "INFO", "score": 0, "color": "#22c55e"},
    "DoS":    {"level": "HIGH", "score": 8, "color": "#ef4444"},
    "Probe":  {"level": "MEDIUM", "score": 5, "color": "#f97316"},
    "R2L":    {"level": "CRITICAL", "score": 9, "color": "#dc2626"},
    "U2R":    {"level": "CRITICAL", "score": 10, "color": "#7c2d12"},
    "Unknown": {"level": "UNKNOWN", "score": 0, "color": "#64748b"},
}

MITRE_MAPPING = {
    "DoS": {
        "tactic": "Impact",
        "technique": "T1499 - Endpoint Denial of Service",
        "sub_techniques": [
            "T1499.001 - OS Exhaustion Flood",
            "T1499.002 - Service Exhaustion Flood",
        ],
        "description": "Adversary attempts to deny availability of a service by exhausting resources.",
        "mitigation": "Rate limiting, traffic filtering, CDN/DDoS protection",
    },
    "Probe": {
        "tactic": "Reconnaissance",
        "technique": "T1046 - Network Service Discovery",
        "sub_techniques": [
            "T1595.001 - Scanning IP Blocks",
            "T1595.002 - Vulnerability Scanning",
        ],
        "description": "Adversary probes network to discover services and vulnerabilities.",
        "mitigation": "Network segmentation, IDS/IPS rules, honeypots",
    },
    "R2L": {
        "tactic": "Initial Access",
        "technique": "T1078 - Valid Accounts / T1110 - Brute Force",
        "sub_techniques": [
            "T1110.001 - Password Guessing",
            "T1110.003 - Password Spraying",
            "T1078.003 - Local Accounts",
        ],
        "description": "Adversary gains unauthorized remote access via credential attacks.",
        "mitigation": "MFA, account lockout policies, credential monitoring",
    },
    "U2R": {
        "tactic": "Privilege Escalation",
        "technique": "T1068 - Exploitation for Privilege Escalation",
        "sub_techniques": [
            "T1068 - Buffer Overflow",
            "T1548.001 - Setuid and Setgid",
        ],
        "description": "Adversary escalates from user to root/admin privileges.",
        "mitigation": "Patch management, least privilege, application whitelisting",
    },
    "Normal": {
        "tactic": "N/A",
        "technique": "N/A",
        "sub_techniques": [],
        "description": "Legitimate network activity.",
        "mitigation": "N/A",
    },
    "Unknown": {
        "tactic": "N/A",
        "technique": "N/A",
        "sub_techniques": [],
        "description": (
            "Not classified. The service on this connection is absent from the "
            "model's training vocabulary, so no prediction is defensible. This "
            "is an abstention, not a verdict of benign."
        ),
        "mitigation": "Evaluate with a detector trained on modern traffic.",
    },
}

# ── Shared state ─────────────────────────────────────────────────────
stats = {
    "total_connections": 0,
    "attacks_detected": 0,
    "class_counts": defaultdict(int),
    "severity_counts": defaultdict(int),
    "heuristic_hits": 0,
    "recent_alerts": [],
    "start_time": None,
    "connections_per_minute": [],
    "top_sources": defaultdict(int),
    "top_destinations": defaultdict(int),
}
stats_lock = threading.Lock()

# Bounded by the container, not by a trim at the call site: a plain list plus
# `del queue[:-200]` shifts every surviving index down on eviction, which is
# what silently broke /stream (see findings.md section 13). SSE readers now seek by
# entry["id"] — monotonic, assigned once, never reused — so eviction cannot
# move an event out from under a client's cursor.
# The collector's single view of the connection stream. Nineteen of the 28
# live features are windowed statistics, not properties of any one connection,
# so they must be derived where every sender is visible. Per-sender trackers
# fragment them: 60 connections to one host split across two senders gives each
# dst_host_count=30 while dst_host_same_src_port_rate doubles on the halved
# denominator. See findings.md section 14.
feature_assembler = FeatureAssembler(window_sec=2.0, buffer_size=100)

# Model artifacts, loaded once at startup. The dashboard owns the model: remote
# sensors ship observations and the classification happens here, so a sensor
# has no verdict to forge and no model to distribute.
MODEL = {}

SSE_BACKLOG = 200
classified_queue = deque(maxlen=SSE_BACKLOG)
queue_lock = threading.Lock()

all_connections = []
all_conn_lock = threading.Lock()


# ── Alert logging ────────────────────────────────────────────────────

def log_alert(entry):
    """Append an alert to the JSON-Lines log file."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    log_file = os.path.join(LOGS_DIR, f"alerts_{date_str}.jsonl")
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ── Load model and preprocessing artifacts ───────────────────────────

def load_model_artifacts(require_live=False):
    """Load the trained PyTorch model and preprocessing artifacts."""
    checkpoint = torch.load(
        os.path.join(MODEL_DIR, "ids_model.pth"),
        map_location=torch.device("cpu"),
        weights_only=False,
    )
    nn_model = build_model(checkpoint["input_dim"], checkpoint["num_classes"])
    nn_model.load_state_dict(checkpoint["model_state_dict"])
    nn_model.eval()

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "rb") as f:
        feature_columns = pickle.load(f)

    if require_live:
        require_live_compatible(feature_columns)

    return nn_model, scaler, label_encoder, feature_columns


CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def classify_connection(features, nn_model, scaler, label_encoder, feature_columns):
    """Classify a single connection using extracted features."""
    df = pd.DataFrame([features])
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS)

    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    # Refuse to classify a service the model has never seen.
    #
    # `service` is one-hot encoded across 70 columns, so a known service sets
    # exactly one of them. A service absent from the training vocabulary sets
    # none — the reindex above silently drops its column. That all-zero block
    # occurs in 0 of 125,973 training rows, so the model is not interpolating
    # between known cases but extrapolating into empty space, and softmax has
    # no output meaning "I don't know". It answers confidently anyway: 89.9%
    # of this sensor's alerts were HTTPS, whose label `http_443s` matches no
    # column. See findings.md section 7b.
    #
    # This must run BEFORE scaler.transform(): StandardScaler subtracts each
    # column's training mean, which turns the all-zero block into all-nonzero
    # (measured: sum 0.0 -> -5.77, with 0 of 70 still zero) and destroys the
    # signature being tested for.
    service_cols = [c for c in feature_columns if c.startswith("service_")]
    if df[service_cols].values.sum() == 0:
        abstain = {c: 0.0 for c in label_encoder.classes_}
        return "Unknown", 0.0, abstain

    X = scaler.transform(df.values.astype(np.float32))
    X_tensor = torch.tensor(X, dtype=torch.float32)

    with torch.no_grad():
        logits = nn_model(X_tensor)
        proba = torch.softmax(logits, dim=1).numpy()[0]

    pred_idx = int(np.argmax(proba))
    predicted_class = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(proba[pred_idx])

    all_proba = {
        label_encoder.inverse_transform([i])[0]: round(float(proba[i]), 4)
        for i in range(len(proba))
    }

    return predicted_class, confidence, all_proba


def record_entry(entry):
    """
    Central bookkeeping for one classified connection, regardless of source
    (local packet sniffer or the reverse-proxy gateway). Assigns an id,
    updates stats, logs attacks, stores for export, and queues for SSE.
    """
    severity_level = entry.get("severity_level", "INFO")

    with stats_lock:
        stats["total_connections"] += 1
        entry["id"] = stats["total_connections"]
        entry.setdefault("datetime", datetime.now().isoformat())
        stats["class_counts"][entry["predicted_class"]] += 1
        stats["severity_counts"][severity_level] += 1
        if entry.get("heuristic_flags"):
            stats["heuristic_hits"] += 1
        stats["top_sources"][entry["src_ip"]] += 1
        stats["top_destinations"][entry["dst_ip"]] += 1

        if entry.get("is_attack"):
            stats["attacks_detected"] += 1
            stats["recent_alerts"].append(entry)
            if len(stats["recent_alerts"]) > 100:
                stats["recent_alerts"] = stats["recent_alerts"][-100:]
            log_alert(entry)

    with all_conn_lock:
        all_connections.append(entry)
        if len(all_connections) > 5000:
            del all_connections[:1000]

    with queue_lock:
        classified_queue.append(entry)  # maxlen evicts the oldest for us

    return entry


def _dump_features(features, meta, predicted_class, confidence):
    """
    Append the complete feature vector for one connection to a JSONL file.

    Enabled only when IDS_FEATURE_DUMP is set to a path. The regular alert log
    records just the basic fields and only for attacks, which is not enough to
    re-evaluate a classification offline: the count/rate features depend on the
    whole connection stream, benign flows included. This dump captures every
    connection with its full vector, so alternative preprocessing choices can
    be compared against identical real traffic without recapturing.
    """
    if not FEATURE_DUMP:
        return
    try:
        with open(FEATURE_DUMP, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "features": features,
                "src_port": meta.get("src_port"),
                "dst_port": meta.get("dst_port"),
                "dst_ip": meta.get("dst_ip"),
                "predicted_class": predicted_class,
                "confidence": round(confidence, 4),
            }) + "\n")
    except (OSError, TypeError, ValueError):
        pass  # instrumentation must never break the sensor


def build_entry(features, meta, predicted_class, confidence, all_proba, source):
    """
    Assemble one dashboard record from a classified connection.

    Shared by the local sniffer and by remote observations so that a record
    means the same thing regardless of where the connection was seen. It used
    to be duplicated here and in gateway.py, which is how the two paths drifted
    apart on `is_attack` once already.
    """
    severity = SEVERITY_MAP.get(predicted_class, SEVERITY_MAP["Normal"])
    mitre = MITRE_MAPPING.get(predicted_class, MITRE_MAPPING["Normal"])

    return {
        "src_ip": meta["src_ip"],
        "dst_ip": meta["dst_ip"],
        "src_port": meta["src_port"],
        "dst_port": meta["dst_port"],
        "protocol": features["protocol_type"],
        "service": features["service"],
        "flag": features["flag"],
        "duration": features["duration"],
        "src_bytes": features["src_bytes"],
        "dst_bytes": features["dst_bytes"],
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "probabilities": all_proba,
        "timestamp": meta.get("timestamp") or time.strftime("%H:%M:%S"),
        "is_attack": predicted_class not in ("Normal", "Unknown"),
        # Threat intelligence
        "severity_level": severity["level"],
        "severity_score": severity["score"],
        "severity_color": severity["color"],
        "mitre_tactic": mitre["tactic"],
        "mitre_technique": mitre["technique"],
        "mitre_description": mitre["description"],
        "mitre_mitigation": mitre["mitigation"],
        "source": source,
        "sensor": meta.get("sensor", "local"),
        # Non-null when the classified service is not the one observed. The
        # dashboard shows it so an `http` verdict on a TLS flow is never
        # mistaken for one the model earned on its own vocabulary.
        "service_relabelled_from": meta.get("service_relabelled_from"),
        # Rule hits for flow shapes the model is measurably blind to
        # (findings.md section 17). Deliberately a separate field: a hand-written
        # rule and a classifier output are different kinds of evidence, and
        # merging them would make both unreadable. predicted_class and
        # is_attack are untouched by this.
        "heuristic_flags": meta.get("heuristic_flags") or [],
    }


def classify_and_record(features, meta, source):
    """Classify one assembled feature vector and record it. Returns the entry."""
    predicted_class, confidence, all_proba = classify_connection(
        features, MODEL["nn"], MODEL["scaler"], MODEL["le"], MODEL["cols"]
    )
    _dump_features(features, meta, predicted_class, confidence)
    meta["heuristic_flags"] = heuristics.evaluate(features)
    entry = build_entry(features, meta, predicted_class, confidence, all_proba, source)
    return record_entry(entry)


def classification_worker(extractor):
    """
    Background thread: poll the local packet sniffer, classify, and record.

    The sniffer's own trackers are bypassed deliberately. Its windowed features
    are computed from only the traffic it saw, which is correct while it is the
    only sensor and wrong the moment a second one reports. Routing it through
    the shared assembler means local and remote connections land in the same
    window. See findings.md section 14.
    """
    while True:
        for result in extractor.get_pending_results():
            observed = {f: result["features"][f] for f in OBSERVED_FEATURES}
            meta = result["meta"]
            observed, relabelled_from = apply_service_policy(observed)
            meta["service_relabelled_from"] = relabelled_from
            features = feature_assembler.assemble(observed, meta)
            classify_and_record(features, meta, source="sniffer")

        time.sleep(0.5)


# ── Routes ───────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    """Serve the main dashboard page."""
    return render_template("dashboard.html")


@app.route("/ingest", methods=["POST"])
def ingest():
    """
    Receive one connection *observation* from a remote sensor and classify it.

    The sensor sends only what it actually watched — the nine per-connection
    facts. It does not send a verdict, and it does not send the nineteen
    windowed features, for two separate reasons:

      * It cannot know them. They are properties of the whole stream, and a
        sensor sees only its own slice. Private per-sensor windows fragment
        the counts (findings.md section 14).
      * A verdict on the wire is a verdict that can be forged. The previous
        version of this endpoint accepted `predicted_class` from anyone who
        could reach it, so any caller could manufacture alerts and skew every
        statistic on the dashboard.

    Moving the model here removes both. There is no verdict field to trust,
    and there is one window for every sender.
    """
    allowed, reason = _ingest_allowed(request)
    if not allowed:
        # Refused before parsing: an unauthorised sender should not be able to
        # probe the observation contract through error messages either.
        return jsonify({"error": reason}), 403

    payload = request.get_json(silent=True)
    try:
        observed, meta = parse_observation(payload)
    except ObservationError as exc:
        # Say which field and why. A sensor that is silently wrong about the
        # contract keeps being wrong; the whole live-profile effort exists to
        # stop unobservable fields turning into confident zeroes.
        return jsonify({"error": str(exc)}), 400

    if not MODEL:
        return jsonify({"error": "model not loaded"}), 503

    observed, relabelled_from = apply_service_policy(observed)
    meta["service_relabelled_from"] = relabelled_from
    features = feature_assembler.assemble(observed, meta)
    recorded = classify_and_record(features, meta, source="sensor")
    return jsonify({
        "status": "ok",
        "id": recorded["id"],
        "predicted_class": recorded["predicted_class"],
        "confidence": recorded["confidence"],
    })


@app.route("/stream")
def stream():
    """
    SSE endpoint for real-time classified connections.

    Seeks by entry id rather than by list position. The queue is a sliding
    window, so a positional cursor breaks the moment the window evicts
    anything: the surviving entries shift down, len() stops growing, and the
    client's index parks permanently past the end. Measured before the fix:
    the stream went silent at exactly event 200 and stayed silent, delivering
    200 of 600 events.

    A browser reconnecting sends Last-Event-ID, so it resumes where it left
    off instead of replaying the backlog as duplicates. It must be read out
    here — inside the generator the request context is already gone.
    """
    try:
        last_id = int(request.headers.get("Last-Event-ID", 0))
    except (TypeError, ValueError):
        last_id = 0

    def generate():
        cursor = last_id
        while True:
            with queue_lock:
                # Ids are assigned in append order, so the deque is sorted;
                # 200 comparisons once a second is not worth a bisect.
                fresh = [e for e in classified_queue if e.get("id", 0) > cursor]
            if fresh:
                cursor = fresh[-1]["id"]
            for entry in fresh:
                yield f"id: {entry['id']}\ndata: {json.dumps(entry)}\n\n"
            time.sleep(1.0)

    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/stats")
def api_stats():
    """Return current IDS statistics."""
    with stats_lock:
        uptime = 0
        if stats["start_time"]:
            uptime = int(time.time() - stats["start_time"])

        top_src = sorted(stats["top_sources"].items(), key=lambda x: -x[1])[:5]
        top_dst = sorted(stats["top_destinations"].items(), key=lambda x: -x[1])[:5]

        return jsonify({
            "total_connections": stats["total_connections"],
            "attacks_detected": stats["attacks_detected"],
            "class_counts": dict(stats["class_counts"]),
            "severity_counts": dict(stats["severity_counts"]),
            "heuristic_hits": stats["heuristic_hits"],
            "alert_rate": round(
                stats["attacks_detected"] / max(stats["total_connections"], 1) * 100, 1
            ),
            "uptime_seconds": uptime,
            "recent_alerts": stats["recent_alerts"][-10:],
            "top_sources": top_src,
            "top_destinations": top_dst,
        })


@app.route("/api/alert/<int:alert_id>")
def api_alert_detail(alert_id):
    """Get detailed threat intelligence for a specific alert."""
    with all_conn_lock:
        for conn in all_connections:
            if conn.get("id") == alert_id:
                return jsonify(conn)
    return jsonify({"error": "Alert not found"}), 404


@app.route("/api/mitre/<attack_class>")
def api_mitre(attack_class):
    """Get MITRE ATT&CK mapping for an attack class."""
    mitre = MITRE_MAPPING.get(attack_class)
    if mitre:
        return jsonify(mitre)
    return jsonify({"error": "Unknown class"}), 404


@app.route("/api/export")
def api_export():
    """Export all captured connections as CSV."""
    with all_conn_lock:
        if not all_connections:
            return "No data", 204

        output = io.StringIO()
        fields = [
            "id", "datetime", "src_ip", "src_port", "dst_ip", "dst_port",
            "protocol", "service", "flag", "duration", "src_bytes", "dst_bytes",
            "predicted_class", "confidence", "severity_level", "severity_score",
            "mitre_tactic", "mitre_technique",
        ]
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_connections)

        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=ids_export.csv"},
        )


# ── Main ─────────────────────────────────────────────────────────────

def sniffer_enabled():
    """SNIFFER_ENABLED=0 makes this a pure collector for remote sensors."""
    return os.environ.get("SNIFFER_ENABLED", "1") != "0"


def initialise(capture=None, log=print):
    """
    Load the model and start the capture worker. Returns the label encoder.

    Deliberately not inside main(). A WSGI server never calls main() — gunicorn
    imports `app:app` and serves it — and without this the dashboard boots,
    renders the UI, answers /api/stats with 200, and then rejects every
    observation with 503 "model not loaded". It looks alive and records
    nothing. Measured before wsgi.py existed. Both entrypoints call this so
    the two can never drift apart on what startup means.

    The model loads unconditionally: remote sensors post observations and the
    classification happens here, so it is needed even with the sniffer off.
    """
    capture = sniffer_enabled() if capture is None else capture

    stats["start_time"] = time.time()
    os.makedirs(LOGS_DIR, exist_ok=True)

    log("Loading trained model ...")
    nn, scaler, label_encoder, feature_columns = load_model_artifacts(require_live=True)
    MODEL.update({"nn": nn, "scaler": scaler, "le": label_encoder,
                  "cols": feature_columns})
    log(f"  Model loaded. Classes: {list(label_encoder.classes_)}")

    if capture:
        log("Starting live packet capture ...")
        extractor = LiveFeatureExtractor(interface=None, connection_timeout=5.0)
        extractor.start()
        worker = threading.Thread(
            target=classification_worker, args=(extractor,), daemon=True,
        )
        worker.start()
        log("Classification worker started.")
    else:
        log("Collector mode: local sniffer off — classifying remote observations.")

    log(f"Alert logs: {LOGS_DIR}/")
    return label_encoder


def main():
    print("=" * 60)
    print("  Intrusion Detection System — Live Dashboard")
    print("  Professional Edition")
    print("=" * 60)

    port = int(os.environ.get("DASHBOARD_PORT", "8080"))
    initialise()

    print(f"\n  Dashboard: http://localhost:{port}")
    print(f"  Export:    http://localhost:{port}/api/export")
    print(f"  Ingest:    http://localhost:{port}/ingest  (POST observations, from sensors)")

    # The process binds 0.0.0.0, so say who may post rather than leaving the
    # operator to infer it from the absence of a warning.
    if INGEST_TOKEN:
        print("  Ingest auth: token required (IDS_INGEST_TOKEN)")
    else:
        print("  Ingest auth: loopback senders only — set IDS_INGEST_TOKEN to "
              "accept sensors on other hosts")
    print("  Press Ctrl+C to stop.\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
