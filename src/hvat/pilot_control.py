"""Подтверждение классов и оценка команд по времени для пилота."""

import numpy as np


class Confirmation:
    """Меняет состояние после нескольких одинаковых меток подряд."""

    def __init__(self, count, initial):
        self.count = count
        self.current = initial
        self.candidate = None
        self.streak = 0

    def update(self, label):
        if label == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak = label, 1
        if self.streak >= self.count:
            self.current = self.candidate
        return self.current


def confirmed(predictions, count, initial):
    confirmation = Confirmation(count, initial)
    return np.array([confirmation.update(label) for label in predictions])


def unique_annotation_parts(annotations):
    """Для каждой аннотации возвращает участки без конкурирующих меток."""
    for i, (start, end, _) in enumerate(annotations):
        cursor = start
        parts = []
        for a, b, j in sorted((a, b, j) for j, (a, b, _) in enumerate(annotations)
                               if i != j and a < end and b > start):
            if a > cursor:
                parts.append((cursor, a))
            cursor = max(cursor, b)
        if cursor < end:
            parts.append((cursor, end))
        yield parts


def evaluate_commands(times, states, annotations, task, fs, end_sample, *,
                      target_labels=("T1", "T2"), initial_state=None):
    initial = initial_state if initial_state is not None else ("INIT" if task == "E2" else "T0")
    previous = np.concatenate(([initial], states[:-1]))
    changed = states != previous
    interval_ends = np.concatenate((times[1:], [end_sample]))
    attempts, stops = [], []
    false_events = raw_active_samples = rest_samples = rest_carry = wrong = switches = 0

    active = (states != "T0") & (states != "INIT")
    for (start, end, label), parts in zip(annotations, unique_annotation_parts(annotations)):
        if not parts:
            continue
        inside = np.zeros(len(times), dtype=bool)
        overlap = np.zeros_like(times)
        for a, b in parts:
            inside |= (times >= a) & (times < b)
            overlap += np.maximum(0, np.minimum(interval_ends, b) - np.maximum(times, a))
        switches += np.count_nonzero(changed & inside & (times > start) & (previous != "INIT")) if label != "T0" else 0
        if label == "T0":
            if task == "E2":
                continue
            rest_samples += overlap.sum()
            raw_active_samples += overlap[active].sum()
            false_events += np.count_nonzero(changed & inside & active)
            before = np.searchsorted(times, start) - 1
            if before >= 0 and active[before] and start > 0:
                rest_carry += 1
                stop = times[inside & changed & (states == "T0")]
                stops.append({
                    "rest_start_s": start / fs, "rest_end_s": end / fs,
                    "stop_latency_s": (stop[0] - start) / fs if stop.size else None,
                    "stop_missed": not stop.size,
                })
            continue
        if label not in target_labels:
            continue
        target = "MI" if task == "E1" else label
        correct = times[inside & changed & (states == target)]
        wrong_commands = np.count_nonzero(inside & changed & active & (states != target))
        wrong += wrong_commands
        before = np.searchsorted(times, start) - 1
        attempts.append({
            "label": label, "onset_s": start / fs, "end_s": end / fs,
            "latency_s": (correct[0] - start) / fs if correct.size else None,
            "missed": not correct.size, "wrong_directions": wrong_commands if task != "E1" else None,
            "already_correct_before_onset": before >= 0 and states[before] == target,
        })

    delays = [row["latency_s"] for row in attempts if not row["missed"]]
    stop_delays = [row["stop_latency_s"] for row in stops if not row["stop_missed"]]
    metrics = {
        "attempts": len(attempts), "hits": len(delays), "missed": len(attempts) - len(delays),
        "miss_fraction": 1 - len(delays) / len(attempts) if attempts else None,
        "median_delay_s": np.median(delays) if delays else None,
        "p90_delay_s": np.quantile(delays, 0.90) if delays else None,
        "early_correct_state_count": sum(row["already_correct_before_onset"] for row in attempts),
        "wrong_directions": wrong if task != "E1" else None,
        "switches_inside_mi": switches,
        "rest_observed_s": rest_samples / fs if task != "E2" else None,
        "false_rest_activations": false_events if task != "E2" else None,
        "false_rest_activations_per_min": false_events * 60 * fs / rest_samples if rest_samples else None,
        "rest_active_s": raw_active_samples / fs if task != "E2" else None,
        "rest_carryover_count": rest_carry if task != "E2" else None,
        "missed_stops": len(stops) - len(stop_delays) if task != "E2" else None,
        "stop_median_s": np.median(stop_delays) if stop_delays else None,
        "stop_p90_s": np.quantile(stop_delays, 0.90) if stop_delays else None,
    }
    return metrics, attempts, stops
