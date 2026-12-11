import unittest

import numpy as np
from numpy.testing import assert_array_equal

from experiments.control_research import FS, aggregate_trials, auc_columns, excluded_exposure, trial_ids
from src.hvat.pilot_control import evaluate_commands


class TestControlResearch(unittest.TestCase):
    def test_one_score_per_annotation_after_clean_window_check(self):
        annotations = [(0, 400, "T0"), (400, 900, "T1")]
        data = (None, np.array(["T0", "T0", "", "T1", "T1", "T1"]),
                np.array([320, 360, 480, 720, 760, 800]), annotations, 900)
        labels, values, ids = aggregate_trials(np.array([.1, .3, 10., .6, .7, .9]), trial_ids(data), annotations)
        assert_array_equal(ids, [0, 1])
        assert_array_equal(labels, ["T0", "T1"])
        np.testing.assert_allclose(values, [.2, .7])
        self.assertEqual(auc_columns(labels, values, "T1"), 1)
        self.assertEqual(auc_columns(labels, np.ones(2), "T1"), .5)

    def test_excluded_actions_are_not_misses_or_false_rest_commands(self):
        times = np.arange(1, 7)
        states = np.array(["T0", "T1", "T1", "T0", "T1", "T0"])
        ann = [(0, 2, "T0"), (2, 4, "T1"), (4, 7, "T2")]
        results, attempts, _ = evaluate_commands(times, states, ann, "E3", 1, 7, target_labels=("T1",))
        self.assertEqual(len(attempts), 1)
        self.assertEqual(results["false_rest_activations"], 0)
        third = excluded_exposure(times, states, ann, "T2", ("T0", "T1"), 7)[1]
        self.assertEqual(third["observed_s"], 3 / FS)
        self.assertEqual(third["state_s"], 1 / FS)
        self.assertEqual(third["new_entries"], 1)

    def test_initial_neutral_for_two_command_model(self):
        times = np.arange(1, 5)
        states = np.array(["INIT", "T1", "T1", "T2"])
        ann = [(0, 3, "T0"), (3, 5, "T2")]
        metrics, _, _ = evaluate_commands(times, states, ann, "E3", 1, 5, initial_state="INIT")
        self.assertEqual(metrics["false_rest_activations"], 1)
        self.assertEqual(metrics["rest_active_s"], 1)
