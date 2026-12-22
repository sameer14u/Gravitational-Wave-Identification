import unittest

import numpy as np

import run


class TestAnalysis(unittest.TestCase):
    def test_envelope(self):
        t = np.linspace(0, 7, 100)
        np.testing.assert_allclose(
            run.waveform(t, 1, 3, 10),
            np.exp(t) * (1 - np.tanh(2 * (t - 3))) * np.sin(10 * t),
        )

    def test_stuck(self):
        self.assertEqual(run.ess(np.ones(12)), 0)

    def test_repeatable(self):
        t, y = np.loadtxt(
            "data/gw_data.csv", delimiter=",", skiprows=1, usecols=(0, 2)
        ).T
        samples, sigma, rate = run.sample(t, y, 300, 42)
        self.assertGreater(sigma, 0)
        np.testing.assert_array_equal(samples, run.sample(t, y, 300, 42)[0])
        self.assertTrue(0.05 < rate < 0.8)
        self.assertAlmostEqual(np.median(samples[:, 2]), 10, places=1)
