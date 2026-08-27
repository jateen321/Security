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

import hmac
import os
import time
import threading
from urllib.parse import urlsplit

import requests
from flask import Flask, request, Response, jsonify, render_template_string
from urllib3.exceptions import HTTPError as UpstreamReadError


# ── Configuration (env-overridable, changeable at runtime via /__ids/config) ──
PROTECTED_URL = os.environ.get("PROTECTED_URL", "").rstrip("/")
DASHBOARD_URL = os.environ.get("DASHBOARD_URL", "http://localhost:8080").rstrip("/")
GATEWAY_PORT = int(os.environ.get("GATEWAY_PORT", "8081"))
FORWARD_TIMEOUT = float(os.environ.get("FORWARD_TIMEOUT", "15"))

# Presented to the dashboard's /ingest. Separate secret from the config token
# below: they guard different things (who may post observations vs who may
# retarget the proxy), and one leaking should not surrender the other.
INGEST_TOKEN = os.environ.get("IDS_INGEST_TOKEN", "")

# ── Access control for the runtime target ────────────────────────────
#
# The target is the only thing deciding where proxied traffic goes, and
# /__ids/config used to change it on an unauthenticated POST. On a laptop
# bound to loopback that is a convenience. On a cloud VM with a public address
# it is an open proxy: an anonymous client points the gateway at the
# provider's metadata service and — because the proxy forwards every header
# outside _HOP_BY_HOP, `Metadata-Flavor` included — reads the instance's
# service-account token. Measured before the fix: an anonymous POST changed
# the target and the gateway served a different application on the next
# request.
#
# Two independent controls, because either alone fails:
#
#   IDS_GATEWAY_TOKEN    who may change the target
#   IDS_ALLOWED_TARGETS  what it may be changed to (comma-separated origins)
#
# The token stops strangers; the allowlist means a leaked token still cannot
# reach the metadata service. Both default closed. With no token set the
# target is fixed at whatever PROTECTED_URL was at startup, because the state
# that must be safe is the one nobody remembered to configure.
CONFIG_TOKEN = os.environ.get("IDS_GATEWAY_TOKEN", "")

app = Flask(__name__)

# Runtime-mutable target (so it can be set from the config page without restart)
_config = {"protected_url": PROTECTED_URL}
_config_lock = threading.Lock()

# No model and no feature trackers here. The gateway reports what it observed
# about one proxied request; the dashboard owns the model and derives the
# windowed features from every sensor's traffic at once. Keeping private
# trackers here fragmented those counts — 60 connections to one host split
# across two sensors gave each dst_host_count=30 while the same_src_port rate
# doubled on the halved denominator (findings.md section 14). Classifying here
# also meant posting a verdict the dashboard had to take on trust.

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
    """Keep the hostname separate from the port in observation metadata."""
    return urlsplit(target_url).hostname


# ── Feature vector construction from a proxied request/response ───────
def _build_observation(target_url, req, resp, elapsed, upstream_ok, response_body=None):
    """
    Report what this proxy actually observed about one request.

    Only the nine per-connection facts. The nineteen windowed features are the
    dashboard's job — it is the only component that sees every sensor, and
    private trackers here fragmented the counts (findings.md section 14).
    """
    service = _service_for(target_url)
    host = _target_host(target_url)
    dst_port = urlsplit(target_url).port or (443 if service == "http_443s" else 80)
    src_port = req.environ.get("REMOTE_PORT", 0) or 0

    # Bytes: request payload+headers out, response payload back.
    req_hdr_bytes = sum(len(k) + len(v) + 4 for k, v in req.headers.items())
    src_bytes = len(req.get_data() or b"") + req_hdr_bytes
    # The proxy supplies the encoded body it actually forwards. Falling back
    # to .content supports callers that already hold a buffered response.
    dst_bytes = (len(response_body) if response_body is not None
                 else len(resp.content) if resp is not None else 0)

    # `flag` is a TCP connection state, and the connection this proxy can
    # observe is the client's connection to the proxy — which, by the time we
    # are running this code, has completed. So it is SF, always.
    #
    # The previous version mapped HTTP 500 to S0 and an upstream failure to
    # REJ. Both are category errors: S0 means a SYN drew no reply, and REJ
    # means the connection was refused, whereas a 500 is a *successful* round
    # trip carrying an error, and an upstream failure still leaves the client's
    # own connection established. Inventing TCP states from application status
    # codes feeds fabricated serror/rerror rates into the model.
    #
    # The honest consequence is that `flag` from a reverse proxy is a constant
    # and therefore carries no information. Upstream health is real, but it is
    # not a TCP flag; it travels in the metadata instead.
    flag = "SF"

    observed = {
        "duration": int(elapsed),
        "protocol_type": "tcp",
        "service": service,
        "src_bytes": int(src_bytes),
        "dst_bytes": int(dst_bytes),
        "flag": flag,
        # `land` means source and destination are the same socket — genuinely
        # observable here, and genuinely 0 for a proxied request.
        "land": 0,
        # These two are IP/TCP header properties that a reverse proxy cannot
        # see at all. 0 is an assumption, not an observation. It is the correct
        # value for almost all traffic, which is exactly why it is dangerous:
        # a sensor that cannot detect fragmentation attacks will always report
        # that there are none.
        "wrong_fragment": 0,
        "urgent": 0,
    }

    meta = {
        "src_ip": req.remote_addr or "unknown",   # the client
        "dst_ip": host,                            # the protected app
        "src_port": src_port,
        "dst_port": dst_port,
        "sensor": f"gateway:{host}:{dst_port}",
        "upstream_ok": bool(upstream_ok),
        "http_status": resp.status_code if resp is not None else None,
    }
    return observed, meta


def _post_observation(observed, meta):
    """
    Ship the observation to the dashboard, which classifies it.

    No verdict is sent. The dashboard used to accept `predicted_class` from
    whatever posted it, so anything that could reach it could manufacture
    alerts; there is now no verdict field on the wire to forge.
    """
    payload = {
        "src_ip": meta["src_ip"], "dst_ip": meta["dst_ip"],
        "src_port": meta["src_port"], "dst_port": meta["dst_port"],
        "sensor": meta["sensor"],
        "observed": observed,
    }
    headers = {"X-IDS-Ingest-Token": INGEST_TOKEN} if INGEST_TOKEN else {}
    try:
        resp = requests.post(f"{DASHBOARD_URL}/ingest", json=payload,
                             headers=headers, timeout=2)
        return resp.json() if resp.ok else None
    except (requests.RequestException, ValueError):
        return None  # dashboard offline — never break the proxied request


# ── Access-control helpers ───────────────────────────────────────────
def _origin(url):
    """`scheme://host[:port]` for `url`, lowercased, or None if unusable."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    origin = f"{parts.scheme}://{parts.hostname.lower()}"
    if parts.port:
        origin += f":{parts.port}"
    return origin


def _allowed_origins():
    """
    The origins the target is permitted to be set to.

    IDS_ALLOWED_TARGETS if it is set, otherwise just the origin the process
    started with. Deliberately not "empty means anything": an unconfigured
    deployment must not be the more permissive one.
    """
    raw = os.environ.get("IDS_ALLOWED_TARGETS", "")
    entries = [e.strip() for e in raw.split(",") if e.strip()] or [PROTECTED_URL]
    return {o for o in (_origin(e) for e in entries) if o}


def _token_ok(req):
    """
    True when the request carries the configured token.

    hmac.compare_digest rather than ==, because a string comparison returns as
    soon as two bytes differ. How long it takes therefore leaks how much of the
    guess was right, and the token can be recovered a character at a time.
    Constant-time comparison removes the signal.

    Read from a header or a form field and never from the query string: URLs
    are written to access logs, browser history, and Referer headers.
    """
    if not CONFIG_TOKEN:
        return False
    presented = req.headers.get("X-IDS-Token") or req.form.get("token") or ""
    return hmac.compare_digest(presented, CONFIG_TOKEN)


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
 code{color:#38bdf8} a{color:#38bdf8} .note{border-color:#334155;color:#fbbf24}
</style>
<h1>&#x1F6E1; IDS Gateway — Protected Application</h1>
<div class=cur>Currently protecting:
 <code>{% if hidden %}(hidden — supply the token){% else %}{{ current or "(not set)" }}{% endif %}</code></div>
{% if notice %}<div class="cur note">{{ notice }}</div>{% endif %}
<form method=post>
 <label>Protected application URL</label>
 <input name=protected_url placeholder="https://your-app.example.com" value="{{ current }}">
 <label>Gateway token</label>
 <input name=token type=password autocomplete=off placeholder="IDS_GATEWAY_TOKEN">
 <button type=submit>Protect this URL</button>
</form>
<p>All traffic sent to this gateway (port {{ port }}) is forwarded to the target and analyzed.
Alerts stream to the dashboard console at <a href="{{ dash }}">{{ dash }}</a>.</p>
"""


@app.route("/__ids/config", methods=["GET", "POST"])
def config_page():
    """
    Show the current target, and change it for a caller holding the token.

    GET stays browsable without the token so the page is reachable, but it
    discloses nothing: an unauthorised viewer is told the target is hidden
    rather than shown the internal URL of the protected application.
    """
    authorised = _token_ok(request)
    status, notice = 200, ""

    if request.method == "POST":
        if not CONFIG_TOKEN:
            status = 403
            notice = ("Runtime changes are disabled: IDS_GATEWAY_TOKEN is not "
                      "set. The target is fixed at the startup PROTECTED_URL.")
        elif not authorised:
            status, notice = 403, "Invalid or missing token."
        else:
            url = (request.form.get("protected_url") or "").strip().rstrip("/")
            origin = _origin(url)
            if origin is None or origin not in _allowed_origins():
                status = 403
                notice = ("Target not permitted. Add its origin to "
                          "IDS_ALLOWED_TARGETS to allow it.")
            else:
                with _config_lock:
                    _config["protected_url"] = url
                notice = "Target updated."

    with _config_lock:
        current = _config["protected_url"]
    page = render_template_string(
        _CONFIG_PAGE,
        current=current if authorised else "",
        hidden=not authorised,
        notice=notice, port=GATEWAY_PORT, dash=DASHBOARD_URL,
    )
    return page, status


@app.route("/__ids/target", methods=["GET"])
def get_target():
    """The target, for callers holding the token. Nothing browses this."""
    if not _token_ok(request):
        return jsonify({"error": "unauthorised"}), 403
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
    response_body = b""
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
            stream=True,
        )
        # Preserve the upstream representation byte-for-byte. .content would
        # decode supported encodings but leave unsupported ones (e.g. br when
        # Brotli is absent) compressed. Keep Content-Encoding with these raw
        # bytes and let the browser decode what it advertised it can accept.
        response_body = resp.raw.read(decode_content=False)
    except (requests.RequestException, UpstreamReadError):
        upstream_ok = False
    finally:
        if resp is not None:
            resp.close()
    elapsed = time.time() - start

    # Analyze the connection (never let analysis break the proxy path)
    try:
        observed, meta = _build_observation(
            target, request, resp, elapsed, upstream_ok, response_body=response_body
        )
        _post_observation(observed, meta)
    except Exception as exc:  # noqa: BLE001 — analysis must be non-fatal
        app.logger.warning("IDS analysis failed: %s", exc)

    if not upstream_ok:
        return (f"Bad gateway: could not reach protected app at {target}", 502)

    out_headers = [(k, v) for k, v in resp.headers.items()
                   if k.lower() not in _HOP_BY_HOP]
    return Response(response_body, status=resp.status_code, headers=out_headers)


def main():
    print("=" * 60)
    print("  IDS Reverse-Proxy Gateway (WAF-style sensor)")
    print("=" * 60)
    print("  Sensor only — the dashboard holds the model and classifies.")

    with _config_lock:
        target = _config["protected_url"]
    print(f"  Protected URL : {target or '(unset — set PROTECTED_URL)'}")
    print(f"  Dashboard     : {DASHBOARD_URL}")

    # The process binds 0.0.0.0, so state the access-control posture plainly
    # rather than making the operator infer it from the absence of a warning.
    if CONFIG_TOKEN:
        allowed = ", ".join(sorted(_allowed_origins())) or "(none)"
        print(f"  Retargeting   : enabled with token; allowed origins: {allowed}")
    else:
        print("  Retargeting   : DISABLED (IDS_GATEWAY_TOKEN unset) — the target "
              "is fixed at the startup PROTECTED_URL")

    print(f"\n  Gateway      : http://localhost:{GATEWAY_PORT}")
    print(f"  Configure    : http://localhost:{GATEWAY_PORT}/__ids/config")
    print("  Press Ctrl+C to stop.\n")
    app.run(host="0.0.0.0", port=GATEWAY_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
