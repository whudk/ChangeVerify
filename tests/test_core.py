"""CPU checks with generated tensors. No external downloads or model checkpoints."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from changeverify import Evidence, DEFAULT_QUERIES
from changeverify.__main__ import export
from changeverify.pipeline import vocabulary
from changeverify.metrics import metrics, ordered_counts, agreement_counts, bootstrap
from changeverify.verification import proposals, ordered
from changeverify.second import decode, pair_scores, membership_metrics


class TestVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v = np.zeros((2, 2, 6, 256, 256), np.float32)
        v[:, :, 1] = 0.95
        v[:, 1, 1, 32:96, 16:80] = 0.0
        v[:, 1, 4, 32:96, 16:80] = 0.95
        t = np.stack([np.eye(1024, dtype=np.float32)] * 2)
        cls.e = Evidence(v, t, np.ones((256, 256), bool))

    def test_transition(self):
        p = self.e.verify()
        self.assertEqual(int(p.mask().sum()), 4096)
        self.assertEqual(int(p.mask("building").sum()), 4096)
        self.assertEqual(p.describe()["sector"], "upper left")
        np.testing.assert_array_equal(p.labels[:, 40, 22], [2, 5])
        np.testing.assert_array_equal(p.labels, self.e.reversed().verify().labels[::-1])

    def test_veto_and_candidate_gate(self):
        maps = self.e.votes[0]
        mask = self.e.gate
        veto = np.ones((6, 256, 256), bool)
        self.assertEqual(proposals(veto, maps, mask), [[], []])
        self.assertTrue(proposals(veto, maps, mask, cpv=False)[0])
        self.assertEqual(proposals(veto, maps, ~mask, cpv=False), [[], []])

    def test_persistent_scene(self):
        ev = Evidence(np.repeat(self.e.votes[:, :1], 2, axis=1), self.e.tokens, self.e.gate)
        p = ev.verify()
        self.assertFalse(p.mask().any())
        self.assertNotIn("from", p.describe())

    def test_competing_endpoint(self):
        media = np.zeros((2, 2, 20, 20), np.float32)
        media[1, 0] = 0.85
        media[1, 1] = 0.95
        veto = np.zeros_like(media[0], dtype=bool)
        support = np.ones((20, 20), bool)
        self.assertTrue(proposals(veto, media, support, shc=False)[1])
        self.assertFalse(proposals(veto, media, support, shc=True)[1])

    def test_distinct_counterpart(self):
        bits = np.array([[[1]], [[1]]], np.uint16)
        scores = np.array([[[[0.91]], [[0.1]]], [[[0.93]], [[0.04]]]])
        self.assertEqual(ordered(bits, scores)[:, 0, 0].tolist(), [2, 1])

    def test_export(self):
        p = self.e.verify()
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "new"
            export(dest, p, self.e.gate, {"ipr_rounds": 0})
            gt = np.stack([decode(dest / f"{k}_rgb.png") for k in ("from", "to")])
            table = pair_scores(dest / "packed.png", gt)
            self.assertEqual(table[4].tolist(), [16384, 0, 0])
            self.assertEqual(table[1].tolist(), [16384, 0, 0])
            with self.assertRaises(FileExistsError):
                export(dest, p, self.e.gate, {})
            with Image.open(dest / "change.png") as f:
                self.assertEqual(f.size, (512, 512))

    def test_inputs(self):
        for q in [(), ("water",), ("Water", "water"), ("", "car"), tuple(map(str, range(17)))]:
            with self.assertRaises(ValueError):
                vocabulary(q)
        self.assertEqual(len(DEFAULT_QUERIES), 6)

    def test_order_differs_from_agreement(self):
        a = np.array([[[2, 0]], [[5, 0]]], np.uint8)
        self.assertEqual(ordered_counts(a, a[::-1]).tolist(), [0, 1, 1])
        self.assertEqual(agreement_counts(a, a[::-1]).tolist(), [1, 1])
        self.assertEqual(agreement_counts(a, a).tolist(), [0, 1])

    def test_metrics(self):
        np.testing.assert_allclose(metrics([2, 2, 1]), [50, 200 / 3, 40, 400 / 7])
        x = np.array([[10, 2, 3], [8, 1, 0], [6, 0, 2]])
        self.assertLess(membership_metrics(x)[0, -1], metrics(x)[0, -1])
        both = np.stack((x, x), axis=1)
        ci = bootstrap(both, lambda z: metrics(z[:, 0]) - metrics(z[:, 1]), draws=257)
        np.testing.assert_array_equal(ci, np.zeros((4, 3)))


if __name__ == "__main__":
    unittest.main()
