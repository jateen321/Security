"""
Reverse-Proxy IDS Gateway (WAF-style sensor) for the Intrusion Detection System.

This is the "protected side" of a two-tier deployment:

    attacker/client  ─▶  GATEWAY (this file)  ─▶  PROTECTED APP (target URL)
                              │
                              ▼  classified alerts (HTTP POST /ingest)
                         DASHBOARD CONSOLE (app.py, separate port)

Why a proxy instead of packet sniffing?
    A passive sniffer only sees traffic that physically crosses its own NIC.
    To protect an application addressed by a URL — especially a remote one —
    the IDS must sit *inline*, so all traffic flows through it. This gateway
    forwards every request to the protected app, derives NSL-KDD-compatible
    traffic features for the connection, classifies it with the trained model,
    and streams alerts to the separate dashboard console.

Feature coverage:
    The production model is trained with the ``live`` profile: 28 fields that
    can be derived from network flows (duration, bytes, flag, service, and
    count/error rates). NSL-KDD content/session fields are excluded from both
    training and inference because a generic HTTP proxy cannot observe them
    reliably, especially under TLS.

Usage:
    # 1. Start the dashboard console (pure console mode, no packet sniffer):
    SNIFFER_ENABLED=0 python app.py

    # 2. Start the gateway pointing at the app you want to protect:
    PROTECTED_URL="https://example.com" python gateway.py

    # 3. Send traffic through the gateway (attackers hit the gateway, not the app):
    #    http://localhost:8081/  ->  forwarded to PROTECTED_URL
    #    Change the target live at  http://localhost:8081/__ids/config
"""

import os
import time
import threading

import requests
from flask import Flask, request, Response, jsonify, render_template_string

from app import (
    load_model_artifacts,
    classify_connection,
    SEVERITY_MAP,
    MITRE_MAPPING,
)
from feature_extractor import TimeWindowTracker, HostTracker

# ── Configuration (env-overridable, changeable at runtime via /__ids/config) ──
PROTECTED_URL = os.environ.get("PROTECTED_URL", "").rstrip("/")
DASHBOARD_URL = os.environ.get("DASHBOARD_URL", "http://localhost:8080").rstrip("/")
GATEWAY_PORT = int(os.environ.get("GATEWAY_PORT", "8081"))
FORWARD_TIMEOUT = float(os.environ.get("FORWARD_TIMEOUT", "15"))

app = Flask(__name__)

# Runtime-mutable target (so it can be set from the config page without restart)
_config = {"protected_url": PROTECTED_URL}
_config_lock = threading.Lock()

# Feature aggregators, shared across requests (thread-safe internally)
time_tracker = TimeWindowTracker(window_sec=2.0)
host_tracker = HostTracker(buffer_size=100)

# Model artifacts loaded once at startup
_MODEL = {"nn": None, "scaler": None, "le": None, "cols": None}

# Hop-by-hop headers that must not be forwarded (RFC 7230 §6.1)
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}


# ── Service / flag derivation ────────────────────────────────────────
def _service_for(target_url):
    """Map the target scheme/port to an NSL-KDD service label."""
    if target_url.startswith("https"):
        return "http_443s"
    return "http"


def _target_host(target_url):
    """Extract host[:port] from a URL for connection grouping."""
    without_scheme = target_url.split("://", 1)[-1]
    return without_scheme.split("/", 1)[0]


# ── Feature vector construction from a proxied request/response ───────
def _build_features(target_url, req, resp, elapsed, upstream_ok):
    """
    Build an NSL-KDD-compatible feature dict from one proxied connection.

    Content fields are emitted as compatibility placeholders for old utilities,
    but the live model profile never consumes them.
    """
    service = _service_for(target_url)
    host = _target_host(target_url)
    src_port = req.environ.get("REMOTE_PORT", 0) or 0

    # Bytes: request payload+headers out, response payload back
    req_hdr_bytes = sum(len(k) + len(v) + 4 for k, v in req.headers.items())
    src_bytes = len(req.get_data() or b"") + req_hdr_bytes
    dst_bytes = len(resp.content) if resp is not None else 0

    # Flag: SF = completed round-trip; REJ = upstream refused/unreachable;
    # S0 = no meaningful response (e.g. server error with empty body)
    if not upstream_ok:
        flag = "REJ"
    elif resp is not None and resp.status_code >= 500:
        flag = "S0"
    else:
        flag = "SF"

    features = {
        # Basic (1-9)
        "duration": int(elapsed),
        "protocol_type": "tcp",
        "service": service,
        "flag": flag,
        "src_bytes": int(src_bytes),
        "dst_bytes": int(dst_bytes),
        "land": 0,
        "wrong_fragment": 0,
        "urgent": 0,
        # Legacy placeholders; excluded from the production live profile
        "hot": 0, "num_failed_logins": 0, "logged_in": 1 if upstream_ok else 0,
        "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
        "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
        "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
    }

    # Time-based (23-31): request rate / error rate to the protected app
    now = time.time()
    time_tracker.add(now, host, service, flag)
    features.update(time_tracker.get_features(host, service))

    # Host-based (32-41): rolling window over recent connections to the app
    host_tracker.add(host, service, flag, src_port)
    features.update(host_tracker.get_features(host, service, src_port))

    meta = {
        "src_ip": req.remote_addr or "unknown",   # the client/attacker
        "dst_ip": host,                            # the protected app
        "src_port": src_port,
        "dst_port": 443 if service == "http_443s" else 80,
        "timestamp": time.strftime("%H:%M:%S"),
    }
    return features, meta


def _emit_alert(features, meta):
    """Classify the connection and POST the alert to the dashboard console."""
    predicted_class, confidence, all_proba = classify_connection(
        features, _MODEL["nn"], _MODEL["scaler"], _MODEL["le"], _MODEL["cols"]
    )
    severity = SEVERITY_MAP.get(predicted_class, SEVERITY_MAP["Normal"])
    mitre = MITRE_MAPPING.get(predicted_class, MITRE_MAPPING["Normal"])

    entry = {
        "src_ip": meta["src_ip"], "dst_ip": meta["dst_ip"],
        "src_port": meta["src_port"], "dst_port": meta["dst_port"],
        "protocol": features["protocol_type"], "service": features["service"],
        "flag": features["flag"], "duration": features["duration"],
        "src_bytes": features["src_bytes"], "dst_bytes": features["dst_bytes"],
        "predicted_class": predicted_class, "confidence": round(confidence, 4),
        "probabilities": all_proba, "timestamp": meta["timestamp"],
        "is_attack": predicted_class not in ("Normal", "Unknown"),
        "severity_level": severity["level"], "severity_score": severity["score"],
        "severity_color": severity["color"], "mitre_tactic": mitre["tactic"],
        "mitre_technique": mitre["technique"], "mitre_description": mitre["description"],
        "mitre_mitigation": mitre["mitigation"], "source": "gateway",
    }
    try:
        requests.post(f"{DASHBOARD_URL}/ingest", json=entry, timeout=2)
    except requests.RequestException:
        pass  # dashboard offline — don't break the proxied request
    return entry


# ── Config page: feed / change the protected application URL ─────────
_CONFIG_PAGE = """
<!doctype html><meta charset=utf-8>
<title>IDS Gateway — Protected Target</title>
<style>
 body{font-family:system-ui;background:#0b1120;color:#e2e8f0;max-width:640px;margin:60px auto;padding:0 20px}
 h1{font-size:20px} input{width:100%;padding:10px;border-radius:8px;border:1px solid #334155;
 background:#111827;color:#e2e8f0;font-size:15px} button{margin-top:12px;padding:10px 18px;
 border:0;border-radius:8px;background:#2563eb;color:#fff;font-size:15px;cursor:pointer}
 .cur{margin:14px 0;padding:12px;background:#111827;border-radius:8px;border:1px solid #1e293b}
 code{color:#38bdf8} a{color:#38bdf8}
</style>
<h1>&#x1F6E1; IDS Gateway — Protected Application</h1>
<div class=cur>Currently protecting: <code>{{ current or "(not set)" }}</code></div>
<form method=post>
 <label>Protected application URL</label>
 <input name=protected_url placeholder="https://your-app.example.com" value="{{ current }}">
 <button type=submit>Protect this URL</button>
</form>
<p>All traffic sent to this gateway (port {{ port }}) is forwarded to the target and analyzed.
Alerts stream to the dashboard console at <a href="{{ dash }}">{{ dash }}</a>.</p>
"""


@app.route("/__ids/config", methods=["GET", "POST"])
def config_page():
    if request.method == "POST":
        url = (request.form.get("protected_url") or "").strip().rstrip("/")
        with _config_lock:
            _config["protected_url"] = url
    with _config_lock:
        current = _config["protected_url"]
    return render_template_string(
        _CONFIG_PAGE, current=current, port=GATEWAY_PORT, dash=DASHBOARD_URL
    )


@app.route("/__ids/target", methods=["GET"])
def get_target():
    with _config_lock:
        return jsonify({"protected_url": _config["protected_url"]})


# ── Reverse proxy: catch-all ─────────────────────────────────────────
@app.route("/", defaults={"path": ""},
           methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
@app.route("/<path:path>",
           methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
def proxy(path):
    with _config_lock:
        target = _config["protected_url"]

    if not target:
        return (
            "IDS gateway has no protected URL set. "
            "Visit /__ids/config to configure a target.", 503,
        )

    url = f"{target}/{path}"
    fwd_headers = {k: v for k, v in request.headers if k.lower() not in _HOP_BY_HOP}

    start = time.time()
    upstream_ok = True
    resp = None
    try:
        resp = requests.request(
            method=request.method,
            url=url,
            headers=fwd_headers,
            params=request.args,
            data=request.get_data(),
            cookies=request.cookies,
            allow_redirects=False,
            timeout=FORWARD_TIMEOUT,
        )
    except requests.RequestException:
        upstream_ok = False
    elapsed = time.time() - start

    # Analyze the connection (never let analysis break the proxy path)
    try:
        features, meta = _build_features(target, request, resp, elapsed, upstream_ok)
        _emit_alert(features, meta)
    except Exception as exc:  # noqa: BLE001 — analysis must be non-fatal
        app.logger.warning("IDS analysis failed: %s", exc)

    if not upstream_ok:
        return (f"Bad gateway: could not reach protected app at {target}", 502)

    excluded = _HOP_BY_HOP | {"content-encoding"}
    out_headers = [(k, v) for k, v in resp.headers.items()
                   if k.lower() not in excluded]
    return Response(resp.content, status=resp.status_code, headers=out_headers)


def main():
    print("=" * 60)
    print("  IDS Reverse-Proxy Gateway (WAF-style sensor)")
    print("=" * 60)
    print("Loading trained model ...")
    nn, scaler, le, cols = load_model_artifacts(require_live=True)
    _MODEL.update(nn=nn, scaler=scaler, le=le, cols=cols)
    print(f"  Model loaded. Classes: {list(le.classes_)}")

    with _config_lock:
        target = _config["protected_url"]
    print(f"  Protected URL : {target or '(unset — configure at /__ids/config)'}")
    print(f"  Dashboard     : {DASHBOARD_URL}")
    print(f"\n  Gateway      : http://localhost:{GATEWAY_PORT}")
    print(f"  Configure    : http://localhost:{GATEWAY_PORT}/__ids/config")
    print("  Press Ctrl+C to stop.\n")
    app.run(host="0.0.0.0", port=GATEWAY_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
