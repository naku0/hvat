"""E1–E3 на S005 с проверкой на отдельной записи."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.patches import Patch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.hvat.project_io import ROOT, write_csv
from src.hvat.signal.presets import CHANNELS, FS, PAIRS, processor
from src.hvat.pilot_control import confirmed, evaluate_commands
from src.hvat.dataset import read_recording, recording_path
from src.hvat.ml.classifiers import build_classifier
from src.hvat.signal.windowing import WindowBuffer

TASKS = {"E1": ("T0", "MI"), "E2": ("T1", "T2"), "E3": ("T0", "T1", "T2")}
DIRECTIONS = ((4, 12), (12, 4))
WINDOW, STEP = 320, 40
GUARD = 120
REFERENCE = ("B", "power", "LDA")
VARIANTS = [
    (band, feat, model) for band in ("B", "C")
    for feat in ("power", "asymmetry", "csp") for model in ("LDA", "RF")
] + [("B", "none", "Dummy")]


def load_windows(run, variant, subject=5, *, allowed_runs=(4, 12)):
    if run not in allowed_runs or run not in (4, 6, 12, 14):
        raise ValueError(f"Запуск R{run:02d} вне протокола.")
    raw = read_recording(recording_path(ROOT / "data/eegmmidb-1.0.0", subject, run))
    if raw.info["sfreq"] != FS:
        raise ValueError("Пилот рассчитан на 160 Гц.")
    by_name = {name.rstrip(".").casefold(): name for name in raw.ch_names}
    samples = raw.get_data(picks=[by_name[name.casefold()] for name in CHANNELS])
    annotations = [
        (round(start * FS), round((start + duration) * FS), label)
        for start, duration, label in zip(
            raw.annotations.onset, raw.annotations.duration, raw.annotations.description
        )
    ]
    pre = processor(variant)
    buffer = WindowBuffer(WINDOW, STEP, FS, CHANNELS)
    windows = [
        window for i in range(0, raw.n_times, 64)
        for window in buffer.add(pre.process(samples[:, i:i + 64]), i)
    ]
    labels = []
    for window in windows:
        start, end = window.start_sample, window.end_sample
        overlaps = [(a, b, label) for a, b, label in annotations if a < end and b > start]
        label = ""
        if len(overlaps) == 1 and start >= GUARD:
            a, b, name = overlaps[0]
            if a <= start and end <= b:
                label = name
        labels.append(label)
    return (np.stack([w.samples for w in windows]), np.array(labels),
            np.array([w.end_sample for w in windows]), annotations, raw.n_times)


def map_labels(labels, task):
    if task == "E1":
        return np.where(np.isin(labels, ("T1", "T2")), "MI", labels)
    return labels


def fit_and_score(train_data, test_data, task, features, model, *,
                  classes=None, return_classifier=False):
    x_train, y_train, *_ = train_data
    x_test, y_test, *_ = test_data
    classes = TASKS[task] if classes is None else classes
    train_labels, test_labels = map_labels(y_train, task), map_labels(y_test, task)
    use_train, use_test = np.isin(train_labels, classes), np.isin(test_labels, classes)
    if set(train_labels[use_train]) != set(classes):
        raise ValueError(f"{task}: в однозначно размеченных окнах обучения есть не все классы")
    classifier = build_classifier(model, features, FS, CHANNELS, PAIRS)
    classifier.fit(x_train[use_train], train_labels[use_train])
    # Каждая строка доступна к правой границе окна.
    pred = classifier.predict(x_test)
    actual, scored = test_labels[use_test], pred[use_test]
    score = {
        "n_train": use_train.sum(), "n_test": use_test.sum(),
        "n_predicted": len(pred), "n_unscored": (~use_test).sum(),
        "balanced_accuracy": balanced_accuracy_score(actual, scored) if set(actual) == set(classes) else None,
        "macro_f1": f1_score(actual, scored, labels=classes, average="macro", zero_division=0) if len(actual) else None,
        "t0_windows": (actual == "T0").sum() if task != "E2" else None,
        "t0_wrong_windows": ((actual == "T0") & (scored != "T0")).sum() if task != "E2" else None,
    }
    if task == "E1":
        for label in ("T1", "T2"):
            mask = y_test == label
            score[f"recall_{label}"] = (pred[mask] == "MI").mean() if mask.any() else None
    result = score, pred, actual, scored, test_labels, use_test
    return (*result, classifier) if return_classifier else result


def plot_reference(task, direction, times, pred, annotations, states):
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True, layout="constrained")
    fig.suptitle(f"S005 · {task} · {direction} · B / μ+β / LDA")
    levels = {"INIT": -1, "T0": 0, "MI": 1, "T1": 1, "T2": 2}
    for ax in axes:
        for start, end, label in annotations:
            if label in ("T1", "T2"):
                ax.axvspan(start / FS, end / FS, color={"T1": "#c8e5f0", "T2": "#f9dbac"}[label], lw=0)
        classes = (("INIT",) if task == "E2" else ()) + TASKS[task]
        ax.set_yticks([levels[label] for label in classes], classes)
        ax.set_xlim(0, annotations[-1][1] / FS)
    axes[0].step(times / FS, [levels[label] for label in pred], where="post", color="#2b536e", lw=1.2)
    axes[0].set_ylabel("Предсказание")
    for n, line in states.items():
        axes[1].step(times / FS, [levels[label] + 0.06 * (n - 2.5) for label in line], where="post",
                     label=f"{n} подряд", lw=1.1)
    axes[1].set(xlabel="Время записи, с", ylabel="Подтверждённое состояние")
    axes[1].legend(ncols=4, loc="upper right")
    fig.legend(handles=[
        Patch(facecolor="#c8e5f0", label="T1: левая кисть"),
        Patch(facecolor="#f9dbac", label="T2: правая кисть"),
    ], loc="outside lower center", ncols=2)
    fig.savefig(ROOT / "results/figures" / f"s005_pilot_{task}_{direction}_timeline.png", dpi=145)
    plt.close(fig)


def plot_confusions(reference_matrices):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    fig.suptitle("S005 · Матрицы ошибок на размеченных окнах · B / μ+β / LDA")
    for row, (train, test) in enumerate(DIRECTIONS):
        direction = f"R{train:02d}_R{test:02d}"
        for col, (task, classes) in enumerate(TASKS.items()):
            matrix = reference_matrices[direction, task]
            ax = axes[row, col]
            rates = matrix / matrix.sum(axis=1, keepdims=True)
            image = ax.imshow(rates, vmin=0, vmax=1, cmap="Blues")
            for i, j in np.ndindex(matrix.shape):
                ax.text(j, i, f"{matrix[i, j]}\n{rates[i, j]:.0%}", ha="center", va="center",
                        color="white" if rates[i, j] > 0.5 else "#1b3444")
            ax.set(xticks=range(len(classes)), xticklabels=classes, yticks=range(len(classes)),
                   yticklabels=classes, title=f"{task} · R{train:02d} → R{test:02d}")
            if row == 1:
                ax.set_xlabel("Предсказание")
            if col == 0:
                ax.set_ylabel("Истинный класс")
    fig.colorbar(image, ax=axes, shrink=0.85, label="Доля внутри истинного класса")
    fig.savefig(ROOT / "results/figures/s005_pilot_confusions.png", dpi=155)
    plt.close(fig)


def main():
    data = {(run, filt): load_windows(run, filt) for run in (4, 12) for filt in ("B", "C")}
    scores, by_class, confusion, controls, attempt_rows, stop_rows, timelines = [], [], [], [], [], [], []
    reference_matrices = {}

    for train, test in DIRECTIONS:
        direction = f"R{train:02d}_R{test:02d}"
        for task, classes in TASKS.items():
            for filt, feat, model in VARIANTS:
                test_data = data[test, filt]
                _, _, times, annotations, end_sample = test_data
                score, pred, actual, scored, test_labels, use_test = fit_and_score(
                    data[train, filt], test_data, task, feat, model,
                )
                matrix = confusion_matrix(actual, scored, labels=classes)
                key = {"direction": direction, "task": task, "filter": "-" if model == "Dummy" else filt,
                       "features": feat, "model": model}
                precision, recall, _, support = precision_recall_fscore_support(
                    actual, scored, labels=classes, average=None, zero_division=0,
                )
                scores.append(key | score)
                for i, label in enumerate(classes):
                    by_class.append(key | {"label": label, "precision": precision[i], "recall": recall[i],
                                           "support": support[i]})
                    for j, guess in enumerate(classes):
                        confusion.append(key | {"actual": label, "prediction": guess, "count": matrix[i, j],
                                                "row_fraction": matrix[i, j] / support[i]})
                initial = "INIT" if task == "E2" else "T0"
                states = {n: confirmed(pred, n, initial) for n in (1, 2, 3, 4)}
                for n, state in states.items():
                    control, attempts, stops = evaluate_commands(times, state, annotations, task, FS, end_sample)
                    control_key = key | {"confirmation": n}
                    controls.append(control_key | control)
                    attempt_rows.extend(control_key | row for row in attempts)
                    stop_rows.extend(control_key | row for row in stops)
                for i, time in enumerate(times):
                    timelines.append(key | {
                        "window_end_s": time / FS, "window_label": test_labels[i] if use_test[i] else "",
                        "raw_prediction": pred[i],
                        **{f"command_{n}": state[i] for n, state in states.items()},
                    })
                if (filt, feat, model) == REFERENCE:
                    plot_reference(task, direction, times, pred, annotations, states)
                    reference_matrices[direction, task] = matrix

    for name, rows in (
        ("scores", scores), ("classes", by_class), ("confusions", confusion), ("control", controls),
        ("attempts", attempt_rows), ("stops", stop_rows), ("timeline", timelines),
    ):
        write_csv(ROOT / "results/metrics" / f"s005_pilot_{name}.csv", rows)
    plot_confusions(reference_matrices)
    print(f"Моделей: {len(scores)}, проверок политики: {len(controls)}")


if __name__ == "__main__":
    mne.set_log_level("ERROR")
    main()
