import unittest

import numpy as np
from numpy.testing import assert_array_equal

from src.hvat.pilot_control import confirmed, evaluate_commands


class TestPilotControl(unittest.TestCase):
    def test_command_on_boundary_and_undefined_latency(self):
        times = np.arange(1, 7)
        annotations = [(0, 2, "T0"), (2, 5, "T1"), (5, 7, "T0")]
        metrics, attempts, _ = evaluate_commands(
            times, np.array(["T0", "MI", "MI", "MI", "MI", "T0"]),
            annotations, "E1", 1, 7,
        )
        self.assertEqual(attempts[0]["latency_s"], 0)
        self.assertEqual(metrics["false_rest_activations"], 0)
        metrics, attempts, _ = evaluate_commands(
            times, np.array(["T0"] * 6), annotations, "E1", 1, 7,
        )
        self.assertTrue(attempts[0]["missed"])
        self.assertIsNone(metrics["median_delay_s"])
        self.assertIsNone(metrics["p90_delay_s"])

    def test_confirmation_does_not_backdate_and_counts_stop(self):
        labels = ["T1", "T0", "T1", "T1", "T0", "T0"]
        states = confirmed(labels, 2, "T0")
        assert_array_equal(states, ["T0", "T0", "T0", "T1", "T1", "T0"])
        metrics, attempts, stops = evaluate_commands(
            np.arange(1, 7), states, [(0, 3, "T0"), (3, 5, "T1"), (5, 7, "T0")], "E3", 1, 7
        )
        self.assertEqual(attempts[0]["latency_s"], 1)
        self.assertEqual(metrics["false_rest_activations"], 0)
        self.assertEqual(metrics["rest_carryover_count"], 1)
        self.assertEqual(stops[0]["stop_latency_s"], 1)

    def test_rest_activation_before_onset_is_not_a_hit(self):
        times = np.arange(1, 6)
        states = np.array(["T1", "T1", "T1", "T2", "T0"])
        metrics, attempts, _ = evaluate_commands(
            times, states, [(0, 2, "T0"), (2, 5, "T1"), (5, 6, "T0")], "E3", 1, 6
        )
        self.assertEqual(metrics["false_rest_activations"], 1)
        self.assertEqual(metrics["wrong_directions"], 1)
        self.assertTrue(attempts[0]["already_correct_before_onset"])
        self.assertTrue(attempts[0]["missed"])

    def test_overlap_excludes_exposure_and_commands_without_moving_onset(self):
        metrics, attempts, _ = evaluate_commands(
            np.arange(1, 8), np.array(["T0", "T0", "MI", "T0", "MI", "MI", "T0"]),
            [(0, 4, "T0"), (3, 7, "T1")], "E1", 1, 8,
        )
        self.assertEqual(metrics["rest_observed_s"], 2)
        self.assertEqual(metrics["false_rest_activations"], 0)
        self.assertEqual(metrics["rest_active_s"], 0)
        self.assertEqual(attempts[0]["latency_s"], 2)
