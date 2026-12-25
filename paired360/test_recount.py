import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
import recount


class RecountTests(unittest.TestCase):
    def test_missing_runs_prevent_totals(self):
        with tempfile.TemporaryDirectory() as empty:
            buf = io.StringIO()
            with patch.object(sys, "argv", ["recount", "--results", empty]), contextlib.redirect_stdout(buf):
                self.assertEqual(recount.main(), 2)
            report = json.loads(buf.getvalue())
            self.assertFalse(report["complete"])
            self.assertNotIn("metrics", report)
            self.assertGreater(report["expected"], 0)
            self.assertEqual(len(report["errors"]), report["expected"])

    def test_measured_outcomes_and_invalid_files(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.npz"
            key = ("unit", "test", 0, 0)
            spec = dict(rounds=14, clients=2)
            scores = np.ones((14, 4, 2), dtype=float)
            scores[-1, 2] = [2, 0]
            prediction = np.zeros(scores.shape, dtype=np.uint8)
            prediction[-1, 2] = [1, 1]
            labels = np.arange(2, dtype=np.uint8)
            np.savez(path, loss=scores, pred=prediction, y=labels, who=labels,
                     ce=np.ones_like(scores), eq=np.ones((14, 2, 2), dtype=bool))
            info = dict(size=key[0], task=key[1], seed=0, panel=0, source="test",
                        wirelp="test", mode="archive_checked", plan=recount.sha(recount.PROTOCOL.read_bytes()),
                        sha=recount.sha(path.read_bytes()))
            receipt = path.with_suffix(".json")
            receipt.write_text(json.dumps(info))
            observed, fingerprints, _ = recount.measure(path, key, spec)
            self.assertEqual(observed["joint_harm"], 1)
            self.assertEqual(observed["joint_gain"], 1)
            self.assertEqual(observed["corrected"], 1)
            self.assertEqual(observed["introduced"], 1)
            self.assertEqual(fingerprints["labels"], recount.sha(labels.tobytes()))
            receipt.write_text(json.dumps(dict(info, seed=1)))
            with self.assertRaisesRegex(ValueError, "identity"):
                recount.measure(path, key, spec)
            receipt.write_text(json.dumps(info))
            with path.open("ab") as out:
                out.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "digest"):
                recount.measure(path, key, spec)


if __name__ == "__main__":
    unittest.main()
