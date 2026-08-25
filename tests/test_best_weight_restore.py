"""
Regression tests for early-stopping weight restoration.

train.py keeps the best epoch's weights aside and reloads them before saving.
That only works if the snapshot is independent of the model. `state_dict()`
hands back the model's LIVE tensors, and `optimizer.step()` mutates them in
place, so a shallow `.copy()` of the dict tracks the model instead of
snapshotting it — and the restore becomes a silent no-op that ships whatever
epoch training happened to stop on.

The bug is invisible in every ordinary signal: training runs, the checkpoint
loads, evaluation produces a plausible score, and the run even prints
"Restored best model weights." Only the epoch identity is wrong. These tests
pin the mechanism rather than the message.
"""

import copy
import unittest

import torch
import torch.nn as nn


def _step(model, optimizer):
    """One optimiser update, the way an epoch of training would apply it."""
    model(torch.randn(4, 3)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()


class BestWeightRestoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Linear(3, 2)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1.0)

    def test_shallow_copy_does_not_snapshot(self):
        """The failure mode itself, pinned so the rationale stays legible."""
        snapshot = self.model.state_dict().copy()
        before = snapshot["weight"].clone()
        _step(self.model, self.optimizer)
        self.assertFalse(
            torch.equal(snapshot["weight"], before),
            "shallow copy unexpectedly isolated the weights; if PyTorch ever "
            "changes this, the deepcopy below is no longer load-bearing",
        )

    def test_deepcopy_survives_later_epochs(self):
        snapshot = copy.deepcopy(self.model.state_dict())
        before = snapshot["weight"].clone()
        for _ in range(5):
            _step(self.model, self.optimizer)
        self.assertTrue(torch.equal(snapshot["weight"], before))

    def test_restore_actually_rewinds_the_model(self):
        """End to end: snapshot, train past it, restore, expect the snapshot."""
        snapshot = copy.deepcopy(self.model.state_dict())
        best_weight = snapshot["weight"].clone()

        for _ in range(5):
            _step(self.model, self.optimizer)
        self.assertFalse(torch.equal(self.model.weight.data, best_weight))

        self.model.load_state_dict(snapshot)
        self.assertTrue(torch.equal(self.model.weight.data, best_weight))

    def test_train_module_uses_deepcopy(self):
        """Guard the call site, not just the concept."""
        import inspect

        import train

        source = inspect.getsource(train)
        self.assertIn("copy.deepcopy(model.state_dict())", source)
        self.assertNotIn("model.state_dict().copy()", source)


if __name__ == "__main__":
    unittest.main()
