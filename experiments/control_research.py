"""Различимость состояний и команды HVAT на двух группах запусков."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import mne
import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from src.hvat.project_io import ROOT, write_csv
from experiments.e1_cohort import LIMITS, criteria
from src.hvat.pilot_control import confirmed, evaluate_commands, unique_annotation_parts
from experiments.pilot_s005 import CHANNELS, FS, STEP, VARIANTS, WINDOW, fit_and_score, load_windows
from src.hvat.dataset import read_recording, recording_path
from src.hvat.signal.features import FeatureExtractor

FAMILIES = {"unilateral": (4, 12), "bilateral": (6, 14)}
TASKS = {
    "rest_left": ("unilateral", ("T0", "T1"), .70),
    "rest_right": ("unilateral", ("T0", "T2"), .70),
    "left_right": ("unilateral", ("T1", "T2"), .65),
    "rest_left_right": ("unilateral", ("T0", "T1", "T2"), .60),
    "rest_hands": ("bilateral", ("T0", "T1"), .70),
    "rest_feet": ("bilateral", ("T0", "T2"), .70),
    "hands_feet": ("bilateral", ("T1", "T2"), .65),
    "rest_hands_feet": ("bilateral", ("T0", "T1", "T2"), .60),
}
CONFIG = ("task", "filter", "features", "model")
AUC_MIN = .70
PREDEFINED = ("B", "csp", "LDA", 3)


def preflight():
    raw_root = ROOT / "data/eegmmidb-1.0.0"
    cohort = defaultdict(list)
    audit = []
    mne.set_log_level("ERROR")
    for subject in range(1, 110):
        for family, runs in FAMILIES.items():
            row = {"subject": f"S{subject:03d}", "family": family}
            reasons = []
            for run in runs:
                path = recording_path(raw_root, subject, run)
                row[f"R{run:02d}_edf"] = path.relative_to(raw_root).as_posix()
                try:
                    raw = read_recording(path)
                    row[f"R{run:02d}_hz"] = raw.info["sfreq"]
                    if raw.info["sfreq"] != FS:
                        reasons.append(f"R{run:02d}: {raw.info['sfreq']:g} Гц")
                except Exception as error:
                    reasons.append(f"R{run:02d}: {type(error).__name__}: {error}")
            audit.append(row | {"eligible": not reasons, "reason": " | ".join(reasons)})
            if not reasons:
                cohort[family].append(subject)
    return cohort, audit


def trial_ids(data):
    _, labels, ends, annotations, _ = data
    ids = np.full(len(ends), -1)
    for i, (start, end, label) in enumerate(annotations):
        keep = (ends - WINDOW >= start) & (ends <= end) & (labels == label) & (labels != "")
        ids[keep] = i
    return ids


def aggregate_trials(values, ids, annotations):
    unique = np.unique(ids[ids >= 0])
    return np.array([annotations[i][2] for i in unique]), np.stack([
        np.median(values[ids == i], axis=0) for i in unique
    ]), unique


def auc_columns(labels, values, positive):
    yes, no = values[labels == positive], values[labels != positive]
    if not len(yes) or not len(no):
        return None
    diff = np.sign(yes[:, None] - no[None, :])
    return (diff.mean(axis=(0, 1)) + 1) / 2


def excluded_exposure(times, states, annotations, code, classes, end_sample):
    end_times = np.r_[times[1:], end_sample]
    initial = "T0" if "T0" in classes else "INIT"
    changed = states != np.concatenate(([initial], states[:-1]))
    exposure = np.zeros(len(times), dtype=int)
    entries = dict.fromkeys(classes, 0)
    for (_, _, label), parts in zip(annotations, unique_annotation_parts(annotations)):
        if label != code:
            continue
        for start, end in parts:
            exposure += np.maximum(0, np.minimum(end_times, end) - np.maximum(times, start))
            inside = (times >= start) & (times < end) & changed
            for state in classes:
                entries[state] += np.count_nonzero(inside & (states == state))
    observed = exposure.sum()
    return [
        {"excluded_label": code, "predicted_state": state, "observed_s": observed / FS,
         "state_s": exposure[states == state].sum() / FS,
         "state_fraction": exposure[states == state].sum() / observed if observed else None,
         "new_entries": entries[state]}
        for state in classes
    ]


def assess_policy(key, score, pred, annotations, times, end_sample, classes, n):
    # Для T1/T2 без T0 начальное состояние нейтральное, затем остановка недоступна.
    initial = "T0" if "T0" in classes else "INIT"
    states = confirmed(pred, n, initial)
    metrics, attempts, _ = evaluate_commands(
        times, states, annotations, "E3", FS, end_sample,
        target_labels=tuple(c for c in classes if c != "T0"), initial_state=initial,
    )
    if len(classes) == 2 and "T0" in classes:
        metrics["wrong_directions"] = None
    metrics["rest_active_fraction"] = (
        metrics["rest_active_s"] / metrics["rest_observed_s"] if metrics["rest_observed_s"] else None
    )
    row = key | {"confirmation": n, "balanced_accuracy": score["balanced_accuracy"],
                 "scope": "E3" if key["task"] == "rest_left_right" else
                          "E2_subset_no_stop" if key["task"] == "left_right" else "descriptive"} | metrics
    if row["scope"] == "E3":
        row.update(criteria(row, LIMITS | {"balanced_accuracy": (.60, True)}))
    if row["scope"] == "E2_subset_no_stop":
        required = ("balanced_accuracy", "miss_fraction", "median_delay_s", "p90_delay_s")
        row["missing_criteria"] = "|".join(k for k in required if row[k] is None)
        row["passed"] = not row["missing_criteria"] and row["balanced_accuracy"] >= .65 and (
            row["miss_fraction"] <= .30 and row["median_delay_s"] <= 2 and row["p90_delay_s"] <= 3
        )
    for state in classes:
        selected = [a for a in attempts if a["label"] == state]
        if selected:
            row[f"hits_{state}"] = sum(not a["missed"] for a in selected)
    other = [k for k in ("T0", "T1", "T2") if k not in classes]
    outside = [key | {"confirmation": n} | item for code in other
               for item in excluded_exposure(times, states, annotations, code, classes, end_sample)]
    return row, outside


def run_subject(job):
    family, subject = job
    runs = FAMILIES[family]
    mne.set_log_level("ERROR")
    tables = defaultdict(list)
    data, extracted, ids, load_errors = {}, {}, {}, {}
    who = f"S{subject:03d}"
    with threadpool_limits(limits=1):
        for run, band in product(runs, ("B", "C")):
            try:
                data[run, band] = load_windows(run, band, subject, allowed_runs=runs)
                ids[run, band] = trial_ids(data[run, band])
                extracted[run, band] = FeatureExtractor(FS, CHANNELS).transform(data[run, band][0])
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                data.pop((run, band), None)
                load_errors[run, band] = message
                tables["errors"].append({"subject": who, "family": family, "run": run, "filter": band,
                                         "stage": "load_features", "error": message})
        for train, test in (runs, runs[::-1]):
            direction = f"R{train:02d}_R{test:02d}"
            for task, (task_family, classes, ba_min) in TASKS.items():
                if task_family != family:
                    continue
                metadata = {"subject": who, "task": task, "family": family, "direction": direction}
                for band in ("B", "C"):
                    if (train, band) not in data or (test, band) not in data:
                        continue
                    if len(classes) != 2:
                        continue
                    trial_data = []
                    for run in (train, test):
                        keep = np.isin(data[run, band][1], classes)
                        trial_data.append(aggregate_trials(extracted[run, band][keep], ids[run, band][keep],
                                                           data[run, band][3])[:2])
                    a, b = [auc_columns(*group, classes[1]) for group in trial_data]
                    if a is not None and b is not None:
                        for i, (channel, rhythm) in enumerate(product(CHANNELS, ("mu", "beta"))):
                            tables["channels"].append(metadata | {"filter": band, "channel": channel, "band": rhythm,
                                                                  "train_auc_signed": a[i], "test_auc": b[i] if a[i] >= .5 else 1-b[i]})
                for band, feat, model in VARIANTS:
                    key = metadata | {"filter": "-" if model == "Dummy" else band, "features": feat, "model": model}
                    if (train, band) not in data or (test, band) not in data:
                        tables["scores"].append(key | {"status": "load_failed"})
                        continue
                    train_data, test_data = data[train, band], data[test, band]
                    try:
                        score, pred, actual, scored, _, keep, estimator = fit_and_score(
                            train_data, test_data, "E3", feat, model, classes=classes, return_classifier=True,
                        )
                        if model == "LDA" and len(classes) == 2:
                            values = estimator.decision_function(test_data[0][keep])
                            if estimator.classes_[1] != classes[1]:
                                values = -values
                            source = "decision_function"
                        else:
                            values = estimator.predict_proba(test_data[0][keep])
                            if len(classes) == 2:
                                values = values[:, list(estimator.classes_).index(classes[1])]
                            source = "predict_proba"
                        truth, med, trial_index = aggregate_trials(values, ids[test, band][keep], test_data[3])
                        auc = auc_columns(truth, med, classes[1]) if len(classes) == 2 else None
                        window_matrix = confusion_matrix(actual, scored, labels=classes)
                        row = key | score | {"status": "ok", "ba_threshold": ba_min, "trial_auc": auc,
                                              "score_source": source, "positive_label": classes[1] if len(classes)==2 else None}
                        for i, label in enumerate(classes):
                            support = window_matrix[i].sum()
                            row[f"recall_{label}"] = window_matrix[i,i]/support if support else None
                            row[f"attempts_{label}"] = np.count_nonzero(truth == label)
                        tables["scores"].append(row)
                        if len(classes) == 3:
                            trial_pred = estimator.classes_[med.argmax(axis=1)]
                            trial_matrix = confusion_matrix(truth, trial_pred, labels=classes)
                            tables["confusions"].extend(
                                key | {"true": a, "predicted": b, "windows": window_matrix[i,j], "attempts": trial_matrix[i,j]}
                                for i, a in enumerate(classes) for j, b in enumerate(classes)
                            )
                    except Exception as error:
                        tables["errors"].append(key | {"stage": "fit_score", "error": f"{type(error).__name__}: {error}"})
                        tables["scores"].append(key | {"status": "fit_score_failed"})
                        continue
                    for n in (1,2,3,4):
                        try:
                            policy, outside = assess_policy(key, score, pred, test_data[3], test_data[2], test_data[4], classes, n)
                            tables["replay"].append(policy)
                            tables["excluded"].extend(outside)
                        except Exception as error:
                            tables["errors"].append(key | {"confirmation": n, "stage": "replay",
                                                           "error": f"{type(error).__name__}: {error}"})
    return dict(tables)


def group_rows(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def distribution(rows, metrics):
    result = {}
    for metric in metrics:
        values = [r[metric] for r in rows if r.get(metric) is not None and np.isfinite(r[metric])]
        result[metric + "_defined"] = len(values)
        if values:
            for name, value in zip(("q25", "median", "q75"), np.quantile(values, [.25,.5,.75])):
                result[metric + "_" + name] = value
    return result


def summarize(tables, cohort):
    summary, direction, replay, excluded, channels = [], [], [], [], []
    for key, rows in group_rows(tables["scores"], CONFIG).items():
        fields = dict(zip(CONFIG, key))
        task = fields["task"]
        family, classes, ba_min = TASKS[task]
        n = len(cohort[family])
        fields["eligible"] = n
        subjects = group_rows([r for r in rows if r["status"] == "ok"], ("subject",))
        pairs = [rr for rr in subjects.values() if len(rr) == 2]
        row = fields | {"complete_pairs": len(pairs)}
        for metric, threshold in (("balanced_accuracy", ba_min), ("trial_auc", AUC_MIN)):
            if metric == "trial_auc" and len(classes) != 2:
                continue
            worst = [min(r[metric] for r in rr) for rr in pairs if all(r.get(metric) is not None for r in rr)]
            count = sum(x >= threshold for x in worst)
            row.update({f"{metric}_both": count, f"{metric}_both_share": count/n,
                        f"{metric}_both_defined": len(worst),
                        f"{metric}_worst_median": median(worst) if worst else None, f"{metric}_threshold": threshold})
        summary.append(row)
        for (d,), group in group_rows(rows, ("direction",)).items():
            direction.append(fields | {"direction": d, "fit_ok": sum(r["status"]=="ok" for r in group)} |
                             distribution(group, ("balanced_accuracy", "macro_f1", "trial_auc", "recall_T0", "recall_T1", "recall_T2")))
    metrics = ("false_rest_activations_per_min", "rest_observed_s", "rest_active_s", "rest_active_fraction",
               "holdover_rest_s", "hits", "attempts", "miss_fraction", "median_delay_s", "p90_delay_s",
               "wrong_directions", "stop_median_s", "stop_p90_s", "missed_stops", "rest_carryover_count")
    for key, rows in group_rows(tables["replay"], (*CONFIG, "confirmation")).items():
        fields = dict(zip((*CONFIG, "confirmation"), key))
        n = len(cohort[TASKS[fields["task"]][0]])
        by_subject = group_rows(rows, ("subject",))
        both = sum(len(rr)==2 and all(r.get("passed") for r in rr) for rr in by_subject.values())
        scope = rows[0]["scope"]
        for group_name, group in [(d, group) for (d,), group in group_rows(rows, ("direction",)).items()] + [("pooled_directions", rows)]:
            replay.append(fields | {"scope": scope, "eligible": n, "direction": group_name,
                                    "both_passed": both if scope != "descriptive" else None,
                                    "direction_passed": sum(bool(r.get("passed")) for r in group) if scope != "descriptive" else None}
                          | distribution(group, metrics))
    for key, rows in group_rows(tables["excluded"], (*CONFIG, "confirmation", "excluded_label", "predicted_state", "direction")).items():
        fields = dict(zip((*CONFIG, "confirmation", "excluded_label", "predicted_state", "direction"), key))
        excluded.append(fields | distribution(rows, ("observed_s", "state_s", "state_fraction", "new_entries")))
    for key, rows in group_rows(tables["channels"], ("task", "filter", "channel", "band")).items():
        fields = dict(zip(("task", "filter", "channel", "band"), key))
        pairs = [rr for rr in group_rows(rows, ("subject",)).values() if len(rr)==2]
        worst = [min(r["test_auc"] for r in rr) for rr in pairs]
        channels.append(fields | {"complete_pairs":len(pairs), "median_worst_auc": median(worst) if worst else None,
                                  "both_auc_ge_070":sum(x>=.70 for x in worst)})
    return summary, direction, replay, excluded, channels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог результатов")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    score_dir = args.output / "feature-comparison"
    replay_dir = args.output / "game-replay"
    score_dir.mkdir()
    replay_dir.mkdir()
    cohort, audit = preflight()
    write_csv(args.output / "participants.csv", audit)
    print({name: len(subjects) for name, subjects in cohort.items()}, flush=True)
    jobs = [(family, subject) for family, ids in cohort.items() for subject in ids]
    tables = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, result in enumerate(pool.map(run_subject, jobs, chunksize=1), 1):
            for name, rows in result.items():
                tables[name].extend(rows)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} пар", flush=True)
    for name in ("scores", "confusions", "channels", "replay", "excluded", "errors"):
        out_dir = replay_dir if name in ("replay","excluded") else score_dir if name != "errors" else args.output
        if tables[name]:
            write_csv(out_dir / f"{name}.csv", tables[name])
        else:
            (out_dir / f"{name}.csv").write_text("subject,family,stage,error\n", encoding="utf-8")
    summary, direction, replay, excluded, channels = summarize(tables, cohort)
    for directory, name, rows in (
        (score_dir,"summary",summary), (score_dir,"by-direction",direction),
        (score_dir,"channel-summary",channels), (replay_dir,"summary",replay),
        (replay_dir,"excluded-summary",excluded),
    ):
        write_csv(directory / f"{name}.csv", rows)
    # Обе матрицы суммируются только как описательные счётчики.
    pooled = []
    for key, rows in group_rows(tables["confusions"], (*CONFIG,"direction","true","predicted")).items():
        pooled.append(dict(zip((*CONFIG,"direction","true","predicted"),key)) |
                      {column:sum(r[column] for r in rows) for column in ("windows","attempts")})
    write_csv(score_dir / "confusion-matrices.csv", pooled)
    print({key:len(rows) for key, rows in tables.items()}, flush=True)


if __name__ == "__main__":
    main()
