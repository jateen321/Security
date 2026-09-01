"""
Flask web application for the live intrusion detection dashboard.

Features:
  - Live packet capture, or offline replay, with real-time classification
  - Threat severity levels (Critical/High/Medium/Info)
  - MITRE ATT&CK technique mapping per attack class
  - Alert logging to a JSON-Lines file for an audit trail
  - SSE streaming to the dashboard
  - Stats, threat-intelligence, and CSV export APIs

Usage:
    python -m ids.app --replay          # offline replay, no root needed
    sudo venv/bin/python -m ids.app     # live packet capture (needs root)

Then open http://localhost:8080 in your browser.
"""

import argparse
import csv
import io
import json
import os
import threading
import time
from collections import defaultdict
from datetime import datetime

from flask import Flask, Response, jsonify, render_template

from ids import paths
from ids.inference import Classifier
from ids.threat_intel import MITRE_MAPPING, mitre_for, severity_for

DEFAULT_PORT = 8080

app = Flask(
    __name__,
    template_folder=paths.TEMPLATES_DIR,
    static_folder=paths.STATIC_DIR,
)

# Traffic source description, surfaced via /api/stats so the dashboard can
# state plainly whether it is showing live capture or a replay.
source_info = {"mode": "live", "description": "live packet capture"}


# ── Shared state ─────────────────────────────────────────────────────
stats = {
    "total_connections": 0,
    "attacks_detected": 0,
    "class_counts": defaultdict(int),
    "severity_counts": defaultdict(int),
    "recent_alerts": [],
    "start_time": None,
    "connections_per_minute": [],
    "top_sources": defaultdict(int),
    "top_destinations": defaultdict(int),
}
stats_lock = threading.Lock()

classified_queue = []
queue_lock = threading.Lock()

all_connections = []
all_conn_lock = threading.Lock()


# ── Alert logging ────────────────────────────────────────────────────

def log_alert(entry):
    """Append an alert to the JSON-Lines log file."""
    paths.ensure_dir(paths.LOGS_DIR)
    date_str = datetime.now().strftime("%Y-%m-%d")
    log_file = os.path.join(paths.LOGS_DIR, f"alerts_{date_str}.jsonl")
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def classification_worker(extractor, classifier):
    """Background thread: poll extractor for results, classify, and queue."""
    while True:
        results = extractor.get_pending_results()
        for result in results:
            features = result["features"]
            meta = result["meta"]

            predicted_class, confidence, all_proba = classifier.predict(features)

            severity = severity_for(predicted_class)
            mitre = mitre_for(predicted_class) or MITRE_MAPPING["Normal"]

            entry = {
                "id": stats["total_connections"] + 1,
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
                "timestamp": meta["timestamp"],
                "datetime": datetime.now().isoformat(),
                "is_attack": predicted_class != "Normal",
                # Present only in replay mode, where ground truth is known.
                "true_label": meta.get("true_label"),
                # Threat intelligence
                "severity_level": severity["level"],
                "severity_score": severity["score"],
                "severity_color": severity["color"],
                "mitre_tactic": mitre["tactic"],
                "mitre_technique": mitre["technique"],
                "mitre_description": mitre["description"],
                "mitre_mitigation": mitre["mitigation"],
            }

            # Update stats
            with stats_lock:
                stats["total_connections"] += 1
                stats["class_counts"][predicted_class] += 1
                stats["severity_counts"][severity["level"]] += 1
                stats["top_sources"][meta["src_ip"]] += 1
                stats["top_destinations"][meta["dst_ip"]] += 1

                if entry["is_attack"]:
                    stats["attacks_detected"] += 1
                    stats["recent_alerts"].append(entry)
                    if len(stats["recent_alerts"]) > 100:
                        stats["recent_alerts"] = stats["recent_alerts"][-100:]
                    # Log attack to file
                    log_alert(entry)

            # Store for export
            with all_conn_lock:
                all_connections.append(entry)
                if len(all_connections) > 5000:
                    del all_connections[:1000]

            # Queue for SSE
            with queue_lock:
                classified_queue.append(entry)
                if len(classified_queue) > 200:
                    del classified_queue[:-200]

        time.sleep(0.5)


# ── Routes ───────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    """Serve the main dashboard page."""
    return render_template("dashboard.html")


@app.route("/stream")
def stream():
    """SSE endpoint for real-time classified connections."""
    def generate():
        last_idx = 0
        while True:
            with queue_lock:
                new_entries = classified_queue[last_idx:]
                last_idx = len(classified_queue)
            for entry in new_entries:
                yield f"data: {json.dumps(entry)}\n\n"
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
            "alert_rate": round(
                stats["attacks_detected"] / max(stats["total_connections"], 1) * 100, 1
            ),
            "uptime_seconds": uptime,
            "recent_alerts": stats["recent_alerts"][-10:],
            "top_sources": top_src,
            "top_destinations": top_dst,
            "source_mode": source_info["mode"],
            "source_description": source_info["description"],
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
    mitre = mitre_for(attack_class)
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

def parse_args():
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Live intrusion detection dashboard.",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Replay recorded NSL-KDD connections instead of capturing live "
             "packets. Needs no root and no scapy — use this for demos.",
    )
    parser.add_argument(
        "--rate", type=float, default=3.0,
        help="Replay speed in connections per second (default: 3.0).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Seed for a reproducible replay.",
    )
    parser.add_argument(
        "--interface", default=None,
        help="Network interface to capture on (default: scapy's default).",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT,
        help=f"Port to serve the dashboard on (default: {DEFAULT_PORT}).",
    )
    return parser.parse_args()


def build_source(args):
    """Create the traffic source — replay or live capture — and start it."""
    if args.replay:
        from ids.replay import ReplayFeatureExtractor

        print("Starting offline replay (no packet capture) ...")
        extractor = ReplayFeatureExtractor(rate=args.rate, seed=args.seed)
        extractor.start()
        source_info["mode"] = "replay"
        source_info["description"] = f"replay of {extractor.source_name}"
        return extractor

    from ids.capture import LiveFeatureExtractor

    print("Starting live packet capture ...")
    extractor = LiveFeatureExtractor(
        interface=args.interface, connection_timeout=5.0
    )
    extractor.start()
    source_info["mode"] = "live"
    source_info["description"] = (
        f"live capture on {args.interface or 'default interface'}"
    )
    return extractor


def main():
    args = parse_args()

    print("=" * 60)
    print("  Intrusion Detection System — Live Dashboard")
    print("  Professional Edition")
    print("=" * 60)

    print("Loading trained model ...")
    try:
        classifier = Classifier.load()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"  Model loaded. Classes: {classifier.class_names}")

    try:
        extractor = build_source(args)
    except RuntimeError as exc:
        raise SystemExit(f"\nERROR: {exc}") from exc

    stats["start_time"] = time.time()
    paths.ensure_dir(paths.LOGS_DIR)

    worker = threading.Thread(
        target=classification_worker,
        args=(extractor, classifier),
        daemon=True,
    )
    worker.start()
    print("Classification worker started.")
    print(f"Alert logs: {paths.LOGS_DIR}/")

    print(f"\n  Source:    {source_info['description']}")
    print(f"  Dashboard: http://localhost:{args.port}")
    print(f"  Export:    http://localhost:{args.port}/api/export")
    print("  Press Ctrl+C to stop.\n")
    try:
        app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
    finally:
        extractor.stop()


if __name__ == "__main__":
    main()
