import unittest

import numpy as np
from numpy.testing import assert_array_equal

from src.hvat.signal.windowing import WindowBuffer


class TestWindowBuffer(unittest.TestCase):
    def setUp(self):
        self.samples = np.arange(2 * 761).reshape(2, 761)
        self.channels = ("C3", "C4")

    def buffer(self):
        return WindowBuffer(320, 40, 160, self.channels)

    def test_alignment_and_end_exclusive(self):
        buffer = self.buffer()
        self.assertEqual(buffer.add(self.samples[:, :319], 80), [])
        windows = buffer.add(self.samples[:, 319:400], 399)
        self.assertEqual([(w.start_sample, w.end_sample) for w in windows],
                         [(80, 400), (120, 440), (160, 480)])
        self.assertEqual((windows[0].start_time, windows[0].end_time), (0.5, 2.5))
        self.assertEqual(windows[0].channels, self.channels)
        assert_array_equal(windows[-1].samples, self.samples[:, 80:400])

    def test_fragment_sizes_and_short_tail(self):
        expected = self.buffer().add(self.samples, 0)
        self.assertEqual(len(expected), 12)
        for size in (1, 40, 64, 320, 511):
            with self.subTest(size=size):
                buffer = self.buffer()
                actual = [window for i in range(0, self.samples.shape[1], size)
                          for window in buffer.add(self.samples[:, i:i + size], i)]
                self.assertEqual([w.start_sample for w in actual], [w.start_sample for w in expected])
                for a, b in zip(actual, expected):
                    assert_array_equal(a.samples, b.samples)

    def test_reset_and_gap_drop_unfinished_window(self):
        buffer = self.buffer()
        self.assertEqual(buffer.add(self.samples[:, :300], 0), [])
        self.assertEqual(buffer.add(self.samples[:, 400:719], 400), [])
        after_gap = buffer.add(self.samples[:, 719:720], 719)
        self.assertEqual([w.start_sample for w in after_gap], [400])
        assert_array_equal(after_gap[0].samples, self.samples[:, 400:720])
        buffer.reset()
        self.assertEqual([w.start_sample for w in buffer.add(self.samples[:, :320], 0)], [0])

    def test_emitted_window_does_not_alias_input(self):
        original = self.samples.copy()
        windows = self.buffer().add(original, 0)
        original[:, :320] = 0
        assert_array_equal(windows[0].samples, self.samples[:, :320])

    def test_step_larger_than_window(self):
        buffer = WindowBuffer(4, 9, 160, self.channels)
        windows = [window for i in range(0, 20, 2)
                   for window in buffer.add(self.samples[:, i:i + 2], i)]
        self.assertEqual([w.start_sample for w in windows], [0, 9])
        assert_array_equal(windows[1].samples, self.samples[:, 9:13])
