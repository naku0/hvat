import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src.hvat.signal.preprocessing import EEGPreprocessor

BANDS = (None, (4, 40), (8, 30))
TOLERANCE = {"rtol": 1e-12, "atol": 1e-15}


class TestEEGPreprocessor(unittest.TestCase):
    def setUp(self):
        self.samples = np.random.default_rng(42).normal(0, 40e-6, (3, 761))

    def test_bypass_preserves_input(self):
        assert_array_equal(EEGPreprocessor(160).process(self.samples), self.samples)

    def test_fragment_sizes(self):
        for band in BANDS:
            expected = EEGPreprocessor(160, band).process(self.samples)
            for size in (1, 40, 64, 320):
                with self.subTest(band=band, size=size):
                    preprocessor = EEGPreprocessor(160, band)
                    chunks = [preprocessor.process(self.samples[:, i:i + size])
                              for i in range(0, self.samples.shape[1], size)]
                    assert_allclose(np.concatenate(chunks, axis=1), expected, **TOLERANCE)

    def test_state_continues_and_reset_restarts(self):
        prefix, suffix = self.samples[:, :128], self.samples[:, 128:]
        for band in BANDS[1:]:
            with self.subTest(band=band):
                preprocessor = EEGPreprocessor(160, band)
                preprocessor.process(prefix)
                continued = preprocessor.process(suffix)
                fresh = EEGPreprocessor(160, band).process(suffix)
                self.assertGreater(np.max(np.abs(continued - fresh)), 1e-9)
                preprocessor.reset()
                assert_array_equal(preprocessor.process(suffix), fresh)

    def test_prefix_is_independent_of_future(self):
        for band in BANDS[1:]:
            with self.subTest(band=band):
                prefix = EEGPreprocessor(160, band).process(self.samples[:, :100])
                full = EEGPreprocessor(160, band).process(self.samples)
                assert_array_equal(full[:, :100], prefix)

    def test_rejects_bad_fragment_without_changing_state(self):
        preprocessor = EEGPreprocessor(160, (4, 40))
        prefix = preprocessor.process(self.samples[:, :40])
        with self.assertRaises(ValueError):
            preprocessor.process(np.full((3, 5), np.nan))
        with self.assertRaises(ValueError):
            preprocessor.process(self.samples[:2, :5])
        suffix = preprocessor.process(self.samples[:, 40:])
        expected = EEGPreprocessor(160, (4, 40)).process(self.samples)
        assert_array_equal(np.concatenate([prefix, suffix], axis=1), expected)
        preprocessor.reset()
        self.assertEqual(preprocessor.process(self.samples[:2]).shape[0], 2)


if __name__ == "__main__":
    unittest.main()
