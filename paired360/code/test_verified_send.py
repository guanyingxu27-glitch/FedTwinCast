import unittest
from unittest.mock import patch

import baseline
import dual
from verified_send import prepare


class PackingTests(unittest.TestCase):
    def packets(self, value):
        result = []
        for j, rows in enumerate(baseline.PAID, 1):
            info = baseline.INFO.pack(71, 13, 0.75, rows, 8, baseline.codeid(baseline.CFG))
            data = bytearray(info)
            for i in range(rows):
                row = bytearray(192)
                row[0] = i
                row[1] = value
                data.extend(row)
            result.append(dual.wrap(baseline.HEAD.pack(1, 14, baseline.VER, j, 10), data))
        return tuple(map(bytes, result))

    def setUp(self):
        self.base = self.packets(0)
        self.trial = self.packets(1)

    def test_valid(self):
        result = prepare(self.base, self.trial, [0], [True], 14)
        self.assertFalse(result.fallback)
        for j, frame in enumerate(result.packets, 1):
            group, a, b = dual.unpack(frame, 14, j)
            self.assertEqual((group, a, b), ((0,), self.base[j - 1], self.trial[j - 1]))

    def test_no_selection(self):
        result = prepare(self.base, self.trial, [0], [False], 14)
        self.assertFalse(result.fallback)
        self.assertEqual(result.packets, self.base)

    def test_malformed_trial(self):
        for trial in [self.trial[:-1], self.trial[:-1] + (self.trial[-1][:-1],)]:
            result = prepare(self.base, trial, [0], [True], 14)
            self.assertTrue(result.fallback)
            self.assertEqual(result.packets, self.base)

    def test_bad_baseline_stops(self):
        with self.assertRaises(ValueError):
            prepare(self.base[1:], self.trial, [0], [True], 14)

    def test_corrupt_packet_after_encoding(self):
        pack = dual.dual

        def damaged(*args):
            frames = pack(*args)
            frames[-1] = frames[-1][:-1]
            return frames

        with patch.object(dual, "dual", damaged):
            result = prepare(self.base, self.trial, [0], [True], 14)
            self.assertTrue(result.fallback)
            self.assertEqual(result.packets, self.base)


if __name__ == "__main__":
    unittest.main()
