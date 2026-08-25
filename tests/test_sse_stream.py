"""
Regression tests for the /stream SSE cursor.

The dashboard's live feed is a bounded sliding window: the newest connections
are kept, the oldest are evicted. The original reader tracked its place with a
list index and asked for `classified_queue[last_idx:]`.

That is only correct while the list never forgets anything. Once eviction
starts, every surviving entry shifts down one position, `len()` stops growing,
and the client's index parks permanently past the end — the stream goes silent
and stays silent, with no error anywhere.

It was invisible for the usual reason: it needs the queue to *saturate*. Every
short manual run stayed under the cap, so the feed always worked when anyone
was watching. These tests reproduce saturation directly.
"""

import unittest
from collections import deque

BACKLOG = 200


def _positional_reader(n_events, backlog=BACKLOG):
    """The original implementation: a plain list, trimmed, read by index."""
    queue, last_idx, delivered = [], 0, []
    for i in range(1, n_events + 1):
        queue.append({"id": i})
        if len(queue) > backlog:
            del queue[:-backlog]
        delivered += queue[last_idx:]
        last_idx = len(queue)
    return delivered


def _id_reader(n_events, backlog=BACKLOG, start_after=0):
    """The fix: a bounded deque, read by monotonic entry id."""
    queue, cursor, delivered = deque(maxlen=backlog), start_after, []
    for i in range(1, n_events + 1):
        queue.append({"id": i})
        fresh = [e for e in queue if e.get("id", 0) > cursor]
        if fresh:
            cursor = fresh[-1]["id"]
        delivered += fresh
    return delivered


class SSECursorTests(unittest.TestCase):
    def test_positional_cursor_stalls_at_the_cap(self):
        """Pin the original failure so the rationale stays checkable."""
        delivered = _positional_reader(600)
        self.assertEqual(len(delivered), BACKLOG)
        self.assertEqual(delivered[-1]["id"], BACKLOG)

    def test_id_cursor_delivers_every_event_past_the_cap(self):
        delivered = _id_reader(600)
        self.assertEqual([e["id"] for e in delivered], list(range(1, 601)))

    def test_no_duplicates_when_nothing_is_evicted(self):
        delivered = _id_reader(50)
        self.assertEqual([e["id"] for e in delivered], list(range(1, 51)))

    def test_reconnect_resumes_instead_of_replaying(self):
        """Last-Event-ID: a returning client gets only what it missed."""
        delivered = _id_reader(30, start_after=10)
        self.assertEqual([e["id"] for e in delivered], list(range(11, 31)))

    def test_queue_is_bounded_by_the_container(self):
        """The cap must not depend on a trim someone can forget to write."""
        import app

        self.assertIsInstance(app.classified_queue, deque)
        self.assertEqual(app.classified_queue.maxlen, app.SSE_BACKLOG)

    def test_stream_seeks_by_id_not_by_index(self):
        """Guard the call site against a quiet revert."""
        import inspect

        import app

        source = inspect.getsource(app.stream)
        self.assertIn("Last-Event-ID", source)
        self.assertNotIn("last_idx", source)


if __name__ == "__main__":
    unittest.main()
