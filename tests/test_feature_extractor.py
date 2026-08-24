"""
Regression tests for connection direction and byte accounting.

Both bugs these cover were silent — they produced well-formed feature vectors
describing events that never happened, so nothing failed and nothing warned.
The direction bug alone accounted for 189 of 211 R2L alerts in a live capture.
See findings.md sections 7a and 7c.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scapy.all import IP, TCP, Raw  # noqa: E402

from feature_extractor import _client_is_source, LiveFeatureExtractor  # noqa: E402

CLIENT = "192.168.0.106"
SERVER = "203.0.113.10"   # RFC 5737 documentation range
ROUTER = "192.168.0.1"


def conn_key(a_ip, a_port, b_ip, b_port):
    """The canonical key both directions of a conversation must produce."""
    if _client_is_source(a_ip, a_port, b_ip, b_port):
        return (a_ip, a_port, b_ip, b_port)
    return (b_ip, b_port, a_ip, a_port)


class TestDirectionResolution(unittest.TestCase):
    """Direction must depend on the ports, never on arrival order."""

    def test_known_service_port_marks_the_server(self):
        self.assertTrue(_client_is_source(CLIENT, 55410, SERVER, 443))
        self.assertFalse(_client_is_source(SERVER, 443, CLIENT, 55410))
        self.assertTrue(_client_is_source(CLIENT, 44632, ROUTER, 53))
        self.assertFalse(_client_is_source(ROUTER, 53, CLIENT, 44632))

    def test_lower_port_wins_when_neither_is_known(self):
        # Ephemeral source ports are allocated high (IANA 49152-65535).
        self.assertTrue(_client_is_source(CLIENT, 55410, SERVER, 8443))
        self.assertFalse(_client_is_source(SERVER, 8443, CLIENT, 55410))

    def test_equal_ports_still_collapse_to_one_key(self):
        # ICMP has no ports at all — both sides are 0. Without an IP tie-break,
        # echo request and echo reply would become two separate connections.
        self.assertEqual(conn_key(CLIENT, 0, SERVER, 0),
                         conn_key(SERVER, 0, CLIENT, 0))
        # mDNS genuinely runs 5353 -> 5353.
        self.assertEqual(conn_key(CLIENT, 5353, "224.0.0.251", 5353),
                         conn_key("224.0.0.251", 5353, CLIENT, 5353))


class TestServerFirstPacket(unittest.TestCase):
    """The bug: sniffer joins mid-conversation and sees the server first."""

    def setUp(self):
        self.ex = LiveFeatureExtractor(interface=None, connection_timeout=5.0)
        # Server responds first (client SYN was never captured), 100B of data.
        self.ex._packet_callback(
            IP(src=SERVER, dst=CLIENT) / TCP(sport=443, dport=55410, flags="PA") / Raw(b"x" * 100)
        )
        # Client then sends 40B.
        self.ex._packet_callback(
            IP(src=CLIENT, dst=SERVER) / TCP(sport=55410, dport=443, flags="PA") / Raw(b"y" * 40)
        )
        self.conn = next(iter(self.ex.connections.values()))

    def test_both_directions_form_one_connection(self):
        self.assertEqual(len(self.ex.connections), 1)

    def test_service_comes_from_the_server_port(self):
        # Was "other" before the fix: dst_port was the ephemeral 55410.
        self.assertEqual(self.conn.service, "http_443s")

    def test_bytes_are_attributed_to_the_right_end(self):
        self.assertEqual(self.conn.src_bytes, 40)    # client sent 40
        self.assertEqual(self.conn.dst_bytes, 100)   # server sent 100


class TestByteAccounting(unittest.TestCase):
    """NSL-KDD counts application data, not transport headers."""

    def test_bare_handshake_carries_no_payload(self):
        ex = LiveFeatureExtractor(interface=None, connection_timeout=5.0)
        ex._packet_callback(IP(src=CLIENT, dst=SERVER) / TCP(sport=55411, dport=443, flags="S"))
        ex._packet_callback(IP(src=SERVER, dst=CLIENT) / TCP(sport=443, dport=55411, flags="SA"))
        conn = next(iter(ex.connections.values()))
        # Measuring pkt[IP].payload counted the TCP header: 20B / 32B of
        # phantom data on a handshake that carried none. 456 such rows appeared
        # in one live capture, 364 of them flagged as attacks.
        self.assertEqual(conn.src_bytes, 0)
        self.assertEqual(conn.dst_bytes, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
