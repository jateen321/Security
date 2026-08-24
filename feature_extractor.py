"""
Live Network Feature Extractor for the Intrusion Detection System.

Captures packets with scapy, tracks TCP/UDP connections, and computes
NSL-KDD-compatible features for each completed connection. The production
model consumes only the 28 observable fields in the ``live`` profile; legacy
content placeholders are retained in extractor output for compatibility.

Feature Groups:
  Basic (1-9)      : From packet headers
  Content (10-22)  : Legacy placeholders, excluded by the live model
  Time-based (23-31): 2-second sliding window per host
  Host-based (32-41): Rolling buffer of last 100 connections per dest host

Requires root/sudo for packet capture.
"""

import time
import threading
from collections import defaultdict, deque

from scapy.all import sniff, IP, TCP, UDP, ICMP, conf

# Suppress scapy warnings
conf.verb = 0

# ── Port-to-service mapping (common services in NSL-KDD) ────────────
PORT_TO_SERVICE = {
    20: "ftp_data", 21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp",
    53: "domain_u", 79: "finger", 80: "http", 110: "pop_3", 111: "sunrpc",
    113: "auth", 119: "nntp", 123: "ntp_u", 139: "netbios_ssn",
    143: "imap4", 443: "http_443s", 512: "exec", 513: "login", 514: "shell",
    515: "printer", 530: "courier", 540: "uucp", 543: "klogin",
    544: "kshell", 993: "imap4", 995: "pop_3",
}

def _client_is_source(src_ip, src_port, dst_ip, dst_port):
    """
    Decide whether a packet's source is the client (connection originator).

    NSL-KDD records run client -> server, so direction must resolve identically
    for every packet of a conversation; otherwise `service` and the byte counts
    depend on which packet happened to arrive first. Resolution order:

      1. A recognised service port marks the server side.
      2. Otherwise the lower port is the server — ephemeral source ports are
         allocated high (IANA: 49152-65535).
      3. Ports equal (ICMP has none; mDNS is 5353 -> 5353) — order by IP so
         that A->B and B->A still collapse to one key.
    """
    src_known = src_port in PORT_TO_SERVICE
    dst_known = dst_port in PORT_TO_SERVICE

    if dst_known != src_known:
        return dst_known
    if src_port != dst_port:
        return src_port > dst_port
    return (src_ip, src_port) <= (dst_ip, dst_port)


# ── TCP flag-to-connection-status mapping ────────────────────────────
# NSL-KDD flag values:
#   SF   = normal SYN-FIN (complete connection)
#   S0   = SYN sent, no reply
#   REJ  = connection rejected (RST after SYN)
#   RSTO = connection reset by originator
#   RSTR = connection reset by responder
#   S1   = SYN-ACK seen, no final ACK
#   S2   = Connection established, FIN from originator only
#   S3   = Connection established, FIN from responder only
#   OTH  = other


class Connection:
    """Track state of a single network connection."""

    def __init__(self, src_ip, src_port, dst_ip, dst_port, protocol):
        self.src_ip = src_ip
        self.src_port = src_port
        self.dst_ip = dst_ip
        self.dst_port = dst_port
        self.protocol = protocol  # "tcp", "udp", "icmp"

        self.start_time = time.time()
        self.last_seen = self.start_time

        # Byte counters
        self.src_bytes = 0
        self.dst_bytes = 0

        # TCP state tracking
        self.syn_sent = False
        self.syn_ack_received = False
        self.established = False
        self.fin_from_src = False
        self.fin_from_dst = False
        self.rst_from_src = False
        self.rst_from_dst = False
        self.rejected = False

        # Legacy content placeholders (not consumed by the live model)
        self.land = 0
        self.wrong_fragment = 0
        self.urgent = 0
        self.hot = 0
        self.num_failed_logins = 0
        self.logged_in = 0
        self.num_compromised = 0
        self.root_shell = 0
        self.su_attempted = 0
        self.num_root = 0
        self.num_file_creations = 0
        self.num_shells = 0
        self.num_access_files = 0
        self.num_outbound_cmds = 0
        self.is_host_login = 0
        self.is_guest_login = 0

        # Packet count
        self.packet_count = 0

    @property
    def duration(self):
        return int(self.last_seen - self.start_time)

    @property
    def service(self):
        return PORT_TO_SERVICE.get(self.dst_port, "other")

    @property
    def flag(self):
        if self.protocol != "tcp":
            return "SF"  # UDP/ICMP don't have TCP flags
        if self.rejected:
            return "REJ"
        if self.rst_from_src:
            return "RSTO"
        if self.rst_from_dst:
            return "RSTR"
        if not self.syn_ack_received:
            return "S0"
        if self.syn_ack_received and not self.established:
            return "S1"
        if self.established and self.fin_from_src and self.fin_from_dst:
            return "SF"
        if self.established and self.fin_from_src:
            return "S2"
        if self.established and self.fin_from_dst:
            return "S3"
        if self.established:
            return "SF"
        return "OTH"

    def update(self, pkt, is_from_src):
        """Update connection state from a new packet."""
        self.last_seen = time.time()
        self.packet_count += 1

        if IP in pkt:
            # NSL-KDD src_bytes/dst_bytes count application data only.
            # pkt[IP].payload is the whole transport segment — TCP/UDP header
            # included — so measuring it inflates every flow and gives a bare
            # SYN a phantom 20 bytes it never carried.
            if TCP in pkt:
                payload_len = len(pkt[TCP].payload)
            elif UDP in pkt:
                payload_len = len(pkt[UDP].payload)
            else:
                payload_len = len(pkt[IP].payload)

            if is_from_src:
                self.src_bytes += payload_len
            else:
                self.dst_bytes += payload_len

            # Check land attack
            if pkt[IP].src == pkt[IP].dst:
                self.land = 1

            # Check fragment issues
            if pkt[IP].flags.MF or pkt[IP].frag > 0:
                if pkt[IP].frag > 0 and not pkt[IP].flags.MF:
                    self.wrong_fragment += 1

        if TCP in pkt:
            flags = pkt[TCP].flags
            # Track TCP state machine
            if flags & 0x02 and not (flags & 0x10):  # SYN only
                self.syn_sent = True
            if flags & 0x12:  # SYN+ACK
                self.syn_ack_received = True
            if flags & 0x10 and self.syn_ack_received:  # ACK after SYN+ACK
                self.established = True
                self.logged_in = 1  # approximate: established = logged in
            if flags & 0x01:  # FIN
                if is_from_src:
                    self.fin_from_src = True
                else:
                    self.fin_from_dst = True
            if flags & 0x04:  # RST
                if is_from_src:
                    self.rst_from_src = True
                else:
                    self.rst_from_dst = True
                if self.syn_sent and not self.syn_ack_received:
                    self.rejected = True
            if flags & 0x20:  # URG
                self.urgent += 1

    def is_complete(self, timeout=5.0):
        """Check if connection should be finalized."""
        now = time.time()
        elapsed = now - self.last_seen

        if self.protocol == "udp" or self.protocol == "icmp":
            return elapsed > 2.0

        # TCP completion conditions
        if self.fin_from_src and self.fin_from_dst:
            return True
        if self.rst_from_src or self.rst_from_dst or self.rejected:
            return True
        if elapsed > timeout:
            return True

        return False

    def get_basic_features(self):
        """Return basic features (1-9)."""
        return {
            "duration": self.duration,
            "protocol_type": self.protocol,
            "service": self.service,
            "flag": self.flag,
            "src_bytes": self.src_bytes,
            "dst_bytes": self.dst_bytes,
            "land": self.land,
            "wrong_fragment": self.wrong_fragment,
            "urgent": self.urgent,
        }

    def get_content_features(self):
        """Return legacy content placeholders for schema compatibility."""
        return {
            "hot": self.hot,
            "num_failed_logins": self.num_failed_logins,
            "logged_in": self.logged_in,
            "num_compromised": self.num_compromised,
            "root_shell": self.root_shell,
            "su_attempted": self.su_attempted,
            "num_root": self.num_root,
            "num_file_creations": self.num_file_creations,
            "num_shells": self.num_shells,
            "num_access_files": self.num_access_files,
            "num_outbound_cmds": self.num_outbound_cmds,
            "is_host_login": self.is_host_login,
            "is_guest_login": self.is_guest_login,
        }


class TimeWindowTracker:
    """
    Track connections in a 2-second sliding window per destination host.
    Computes time-based traffic features (23-31).
    """

    def __init__(self, window_sec=2.0):
        self.window_sec = window_sec
        # Stores (timestamp, service, flag, is_syn_error, is_rej_error)
        self.recent_connections = deque()
        self.lock = threading.Lock()

    def add(self, timestamp, dst_ip, service, flag):
        is_syn_error = flag in ("S0", "S1", "S2", "S3")
        is_rej_error = flag == "REJ"

        with self.lock:
            self.recent_connections.append(
                (timestamp, dst_ip, service, is_syn_error, is_rej_error)
            )
            self._cleanup(timestamp)

    def _cleanup(self, now):
        cutoff = now - self.window_sec
        while self.recent_connections and self.recent_connections[0][0] < cutoff:
            self.recent_connections.popleft()

    def get_features(self, dst_ip, service):
        """Compute time-based features for a connection to dst_ip/service."""
        now = time.time()
        with self.lock:
            self._cleanup(now)

            same_host = [c for c in self.recent_connections if c[1] == dst_ip]
            same_srv = [c for c in self.recent_connections if c[2] == service]

            count = len(same_host)
            srv_count = len(same_srv)

            if count > 0:
                serror_rate = sum(1 for c in same_host if c[3]) / count
                rerror_rate = sum(1 for c in same_host if c[4]) / count
                same_srv_rate = sum(1 for c in same_host if c[2] == service) / count
                diff_srv_rate = 1.0 - same_srv_rate
            else:
                serror_rate = 0.0
                rerror_rate = 0.0
                same_srv_rate = 0.0
                diff_srv_rate = 0.0

            if srv_count > 0:
                srv_serror_rate = sum(1 for c in same_srv if c[3]) / srv_count
                srv_rerror_rate = sum(1 for c in same_srv if c[4]) / srv_count
                srv_diff_host_rate = len(set(c[1] for c in same_srv)) / srv_count
            else:
                srv_serror_rate = 0.0
                srv_rerror_rate = 0.0
                srv_diff_host_rate = 0.0

        return {
            "count": count,
            "srv_count": srv_count,
            "serror_rate": round(serror_rate, 4),
            "srv_serror_rate": round(srv_serror_rate, 4),
            "rerror_rate": round(rerror_rate, 4),
            "srv_rerror_rate": round(srv_rerror_rate, 4),
            "same_srv_rate": round(same_srv_rate, 4),
            "diff_srv_rate": round(diff_srv_rate, 4),
            "srv_diff_host_rate": round(srv_diff_host_rate, 4),
        }


class HostTracker:
    """
    Track the last 100 connections per destination host.
    Computes host-based traffic features (32-41).
    """

    def __init__(self, buffer_size=100):
        self.buffer_size = buffer_size
        # dst_ip → deque of (service, flag, src_port, is_syn_error, is_rej_error)
        self.host_buffers = defaultdict(lambda: deque(maxlen=buffer_size))
        self.lock = threading.Lock()

    def add(self, dst_ip, service, flag, src_port):
        is_syn_error = flag in ("S0", "S1", "S2", "S3")
        is_rej_error = flag == "REJ"

        with self.lock:
            self.host_buffers[dst_ip].append(
                (service, flag, src_port, is_syn_error, is_rej_error)
            )

    def get_features(self, dst_ip, service, src_port):
        """Compute host-based features from the last 100 connections."""
        with self.lock:
            buf = list(self.host_buffers.get(dst_ip, []))

        n = len(buf)
        if n == 0:
            return {
                "dst_host_count": 0,
                "dst_host_srv_count": 0,
                "dst_host_same_srv_rate": 0.0,
                "dst_host_diff_srv_rate": 0.0,
                "dst_host_same_src_port_rate": 0.0,
                "dst_host_srv_diff_host_rate": 0.0,
                "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0,
                "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0,
            }

        same_srv = [c for c in buf if c[0] == service]
        dst_host_count = n
        dst_host_srv_count = len(same_srv)

        same_srv_rate = dst_host_srv_count / n if n > 0 else 0
        diff_srv_rate = 1.0 - same_srv_rate
        same_src_port_rate = sum(1 for c in buf if c[2] == src_port) / n if n > 0 else 0

        srv_diff_host_rate = 0.0  # Approximation (would need src tracking)

        serror_rate = sum(1 for c in buf if c[3]) / n if n > 0 else 0
        rerror_rate = sum(1 for c in buf if c[4]) / n if n > 0 else 0

        if dst_host_srv_count > 0:
            srv_serror_rate = sum(1 for c in same_srv if c[3]) / dst_host_srv_count
            srv_rerror_rate = sum(1 for c in same_srv if c[4]) / dst_host_srv_count
        else:
            srv_serror_rate = 0.0
            srv_rerror_rate = 0.0

        return {
            "dst_host_count": dst_host_count,
            "dst_host_srv_count": dst_host_srv_count,
            "dst_host_same_srv_rate": round(same_srv_rate, 4),
            "dst_host_diff_srv_rate": round(diff_srv_rate, 4),
            "dst_host_same_src_port_rate": round(same_src_port_rate, 4),
            "dst_host_srv_diff_host_rate": round(srv_diff_host_rate, 4),
            "dst_host_serror_rate": round(serror_rate, 4),
            "dst_host_srv_serror_rate": round(srv_serror_rate, 4),
            "dst_host_rerror_rate": round(rerror_rate, 4),
            "dst_host_srv_rerror_rate": round(srv_rerror_rate, 4),
        }


class LiveFeatureExtractor:
    """
    Main class that captures packets, tracks connections, and produces
    41-feature vectors compatible with the NSL-KDD-trained model.
    """

    def __init__(self, interface=None, connection_timeout=5.0):
        self.interface = interface
        self.connection_timeout = connection_timeout

        # Active connections: key = (src_ip, src_port, dst_ip, dst_port)
        self.connections = {}
        self.conn_lock = threading.Lock()

        # Feature aggregators
        self.time_tracker = TimeWindowTracker(window_sec=2.0)
        self.host_tracker = HostTracker(buffer_size=100)

        # Output queue for completed connections
        self.results = deque(maxlen=1000)
        self.results_lock = threading.Lock()

        # Control
        self.running = False
        self._cleanup_thread = None
        self._capture_thread = None

    def _get_conn_key(self, pkt):
        """Extract connection 4-tuple and direction from a packet."""
        if IP not in pkt:
            return None, None, None

        src_ip = pkt[IP].src
        dst_ip = pkt[IP].dst

        if TCP in pkt:
            protocol = "tcp"
            src_port = pkt[TCP].sport
            dst_port = pkt[TCP].dport
        elif UDP in pkt:
            protocol = "udp"
            src_port = pkt[UDP].sport
            dst_port = pkt[UDP].dport
        elif ICMP in pkt:
            protocol = "icmp"
            src_port = 0
            dst_port = 0
        else:
            return None, None, None

        # Canonicalise direction so both halves of a conversation collapse to a
        # single key with the client as source.
        #
        # NSL-KDD records are strictly client -> server: `service` is derived
        # from the destination port, and src_bytes/dst_bytes mean client bytes
        # and server bytes respectively. Keying on whichever packet happened to
        # be seen first breaks both of those — a server->client packet arriving
        # first (sniffer started mid-conversation, or the client SYN was missed)
        # produces a connection whose destination port is ephemeral, so
        # `service` falls through to "other" and the byte counts are swapped.
        client_first = _client_is_source(src_ip, src_port, dst_ip, dst_port)

        if client_first:
            return (src_ip, src_port, dst_ip, dst_port), True, protocol
        return (dst_ip, dst_port, src_ip, src_port), False, protocol

    def _packet_callback(self, pkt):
        """Process each captured packet."""
        result = self._get_conn_key(pkt)
        if result[0] is None:
            return

        conn_key, is_from_src, protocol = result

        with self.conn_lock:
            if conn_key not in self.connections:
                src_ip, src_port, dst_ip, dst_port = conn_key
                self.connections[conn_key] = Connection(
                    src_ip, src_port, dst_ip, dst_port, protocol
                )
            conn = self.connections[conn_key]

        conn.update(pkt, is_from_src)

    def _finalize_connection(self, conn_key, conn):
        """Extract features from a completed connection and queue the result."""
        features = {}

        # Basic features (1-9)
        features.update(conn.get_basic_features())

        # Content features (10-22)
        features.update(conn.get_content_features())

        # Time-based features (23-31)
        now = time.time()
        self.time_tracker.add(now, conn.dst_ip, conn.service, conn.flag)
        features.update(self.time_tracker.get_features(conn.dst_ip, conn.service))

        # Host-based features (32-41)
        self.host_tracker.add(conn.dst_ip, conn.service, conn.flag, conn.src_port)
        features.update(
            self.host_tracker.get_features(conn.dst_ip, conn.service, conn.src_port)
        )

        # Metadata (not model features, but useful for display)
        meta = {
            "src_ip": conn.src_ip,
            "dst_ip": conn.dst_ip,
            "src_port": conn.src_port,
            "dst_port": conn.dst_port,
            "timestamp": time.strftime("%H:%M:%S"),
        }

        with self.results_lock:
            self.results.append({"features": features, "meta": meta})

    def _cleanup_loop(self):
        """Periodically check for completed connections and finalize them."""
        while self.running:
            time.sleep(1.0)
            completed = []
            with self.conn_lock:
                for key, conn in list(self.connections.items()):
                    if conn.is_complete(self.connection_timeout):
                        completed.append((key, conn))
                for key, _ in completed:
                    del self.connections[key]

            for key, conn in completed:
                self._finalize_connection(key, conn)

    def _capture_loop(self):
        """Sniff packets on the specified interface."""
        sniff(
            iface=self.interface,
            prn=self._packet_callback,
            store=False,
            stop_filter=lambda _: not self.running,
        )

    def start(self):
        """Start live capture in background threads."""
        self.running = True

        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True
        )
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop, daemon=True
        )

        self._capture_thread.start()
        self._cleanup_thread.start()
        print(f"Live capture started on interface: {self.interface or 'default'}")

    def stop(self):
        """Stop live capture."""
        self.running = False
        print("Live capture stopped.")

    def get_pending_results(self):
        """Retrieve and clear all pending classified connections."""
        with self.results_lock:
            results = list(self.results)
            self.results.clear()
        return results
