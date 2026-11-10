"""The second verifier (models/verifier_long.json) can only raise a score, and it crosses the main threshold exactly
when it crosses its own threshold."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402

MODELS = ROOT / "models"


@unittest.skipUnless((MODELS / "verifier_long.json").exists(), "no second verifier installed")
class TestLongVerifier(unittest.TestCase):
    def test_or_rule(self):
        from wakeword.detector import WakeWordDetector
        det = WakeWordDetector.load(MODELS)
        self.assertIsNotNone(det.long_verifier)
        shift = det.long_verifier.threshold - det.verifier.threshold
        rng = np.random.default_rng(0)
        n = len(det.verifier.mean)
        for _ in range(200):
            f = rng.standard_normal(n) * det.verifier.std + det.verifier.mean
            s = det._score({"features": f})
            a, b = det.verifier.score(f), det.long_verifier.score(f)
            self.assertAlmostEqual(s, max(a, b - shift), places=6)
            self.assertEqual(s >= det.threshold, a >= det.verifier.threshold or b >= det.long_verifier.threshold - 1e-9)


if __name__ == "__main__":
    unittest.main()
