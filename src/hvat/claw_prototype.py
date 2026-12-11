"""Персональные модели и воспроизведение отложенных EDF для прототипа."""

import argparse
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from src.hvat.project_io import ROOT, write_csv
from src.hvat.pilot_control import confirmed, unique_annotation_parts
from src.hvat.signal.presets import CHANNELS, FS, PAIRS, processor
from src.hvat.dataset import read_recording, recording_path
from src.hvat.ml.classifiers import build_classifier
from src.hvat.signal.windowing import WindowBuffer
from src.hvat.simulation.claw import Claw, ClawController

CONFIG = Path(__file__).with_name("claw_config.json")
DATASET = ROOT / "data/eegmmidb-1.0.0"
RUNS = {"movement": (4, 12, 8), "grab": (6, 14, 10)}
WINDOW_SAMPLES, STEP_SAMPLES = 320, 40


def claw_display(position):
    """Показывает клешню в сдвигаемой линейке, центр которой равен x=0."""
    width = 21
    center = max(10, abs(position))
    low, high = -center, center
    slot = round((position - low) * (width - 1) / (high - low))
    cells = ["─"] * width
    cells[slot] = "▼"
    return f"{low:+d} |{''.join(cells)}| {high:+d}"


def model_recording(subject, run):
    raw = read_recording(recording_path(DATASET, subject, run))
    if raw.info["sfreq"] != FS:
        raise ValueError(f"R{run:02d}: частота {raw.info['sfreq']} Гц")
    if raw.n_times < WINDOW_SAMPLES:
        raise ValueError(f"R{run:02d}: запись короче окна модели")
    model_picks(raw)
    return raw


def model_picks(raw):
    names = {name.rstrip(".").casefold(): name for name in raw.ch_names}
    return [names[name.casefold()] for name in CHANNELS]


def filtered_chunks(raw, chunk_size, before_read=None):
    picks = model_picks(raw)
    preprocessor = processor("C")
    buffer = WindowBuffer(WINDOW_SAMPLES, STEP_SAMPLES, FS, CHANNELS)
    for i in range(0, raw.n_times, chunk_size):
        end = min(i + chunk_size, raw.n_times)
        if before_read is not None and before_read(end):
            return
        samples = preprocessor.process(raw.get_data(picks=picks, start=i, stop=end))
        yield samples, buffer.add(samples, i)


def load(subject, run):
    raw = model_recording(subject, run)
    annotations = [(round(start * FS), round((start + duration) * FS), desc)
                   for start, duration, desc in zip(raw.annotations.onset, raw.annotations.duration,
                                                    raw.annotations.description)]
    windows = [window for _, batch in filtered_chunks(raw, 64) for window in batch]
    labels = []
    for window in windows:
        overlapping = [(a, b, label) for a, b, label in annotations
                       if a < window.end_sample and b > window.start_sample]
        label = ""
        if len(overlapping) == 1 and window.start_sample >= 120:
            a, b, label = overlapping[0]
            if not (a <= window.start_sample and window.end_sample <= b):
                label = ""
        labels.append(label)
    return np.stack([w.samples for w in windows]), np.array(labels), np.array([w.end_sample for w in windows]), annotations, raw.n_times


def train(subject, mode):
    runs = RUNS[mode][:2]
    classes = ("T0", "T1", "T2") if mode == "movement" else ("T0", "T1")
    recordings = [load(subject, run) for run in runs]
    windows = np.concatenate([r[0] for r in recordings])
    labels = np.concatenate([r[1] for r in recordings])
    selected = np.isin(labels, classes)
    model = build_classifier("LDA", "csp", FS, CHANNELS, PAIRS)
    model.fit(windows[selected], labels[selected])
    return model, int(selected.sum())


def evaluate(subject, mode, trace=False):
    model, training_windows = train(subject, mode)
    run = RUNS[mode][-1]
    windows, labels, times, annotations, end_sample = load(subject, run)
    predictions = model.predict(windows)
    states = confirmed(predictions, 3, "INIT")
    claw = Claw()
    claw.set_mode(mode)
    actions, positions, toys = [], [], []
    for state in states:
        actions.append(claw.update(state))
        positions.append(claw.x)
        toys.append(claw.toys)
    times = np.asarray(times)
    actions = np.asarray(actions)
    previous = np.concatenate((["INIT"], states[:-1]))
    changed = states != previous
    interval_ends = np.r_[times[1:], end_sample]
    counts = Counter()
    attempt_rows = []
    for (start, end, label), parts in zip(annotations, unique_annotation_parts(annotations)):
        inside = np.zeros(len(times), dtype=bool)
        duration = np.zeros(len(times), dtype=int)
        for a, b in parts:
            inside |= (times >= a) & (times < b)
            duration += np.maximum(0, np.minimum(interval_ends, b) - np.maximum(times, a))
        if not parts:
            continue
        if label == "T0":
            counts["rest_samples"] += duration.sum()
            if mode == "grab":
                counts["false_grabs"] += np.count_nonzero(inside & (actions == "GRAB"))
                counts["active_rest_samples"] += duration[states == "T1"].sum()
            else:
                counts["wrong_movement_steps_during_rest"] += np.count_nonzero(
                    inside & np.isin(actions, ("LEFT", "RIGHT")))
                counts["active_rest_samples"] += duration[np.isin(states, ("T1", "T2"))].sum()
            continue
        if mode == "movement" and label in ("T1", "T2"):
            expected = "LEFT" if label == "T1" else "RIGHT"
            wrong = "RIGHT" if label == "T1" else "LEFT"
            counts["correct_steps"] += np.count_nonzero(inside & (actions == expected))
            counts["wrong_steps"] += np.count_nonzero(inside & (actions == wrong))
            counts["movement_attempts"] += 1
            counts["correct_attempts"] += int(np.any(inside & (actions == expected)))
            counts["wrong_attempts"] += int(np.any(inside & (actions == wrong)))
        elif mode == "grab" and label == "T1":
            occurrences = times[inside & (actions == "GRAB")]
            attempt_rows.append({"subject": f"S{subject:03d}", "onset_s": start / FS,
                                 "end_s": end / FS, "detected": bool(len(occurrences)),
                                 "delay_s": (occurrences[0] - start) / FS if len(occurrences) else None})
        elif mode == "grab" and label == "T2":
            counts["foot_samples"] += duration.sum()
            counts["foot_grabs"] += np.count_nonzero(inside & (actions == "GRAB"))
            counts["foot_active_samples"] += duration[states == "T1"].sum()
    key = {"subject": f"S{subject:03d}", "mode": mode, "test_run": run,
           "training_windows": training_windows, "test_windows": len(windows)}
    rest = counts["rest_samples"] / FS
    key.update(rest_observed_s=rest, active_rest_s=counts["active_rest_samples"] / FS,
               active_rest_fraction=counts["active_rest_samples"] / counts["rest_samples"]
               if counts["rest_samples"] else None)
    if mode == "grab":
        delays = [r["delay_s"] for r in attempt_rows if r["detected"]]
        foot = counts["foot_samples"]
        key.update(false_grabs=counts["false_grabs"],
                   false_grabs_per_min=counts["false_grabs"] * 60 / rest if rest else None,
                   attempts=len(attempt_rows), hits=len(delays), missed=len(attempt_rows)-len(delays),
                   miss_fraction=(len(attempt_rows)-len(delays))/len(attempt_rows) if attempt_rows else None,
                   median_delay_s=np.median(delays) if delays else None,
                   p90_delay_s=np.quantile(delays, .9) if delays else None,
                   foot_observed_s=foot / FS, foot_grabs=counts["foot_grabs"],
                   foot_active_fraction=counts["foot_active_samples"] / foot if foot else None,
                   toys=claw.toys)
    else:
        key.update({name: counts[name] for name in ("correct_steps", "wrong_steps", "movement_attempts",
                   "correct_attempts", "wrong_attempts", "wrong_movement_steps_during_rest")})
    history = []
    if trace:
        history = [{"time_s": t / FS, "prediction": p, "confirmed": s, "action": a, "x": x, "toys": n}
                   for t, p, s, a, x, n in zip(times, predictions, states, actions, positions, toys)]
    return key, attempt_rows, history


def worker(subject):
    mne.set_log_level("ERROR")
    results, attempts, errors = [], [], []
    with threadpool_limits(limits=1):
        for mode in ("movement", "grab"):
            try:
                row, trials, _ = evaluate(subject, mode)
                results.append(row)
                attempts.extend(trials)
            except Exception as error:
                errors.append({"subject": f"S{subject:03d}", "mode": mode,
                               "error": f"{type(error).__name__}: {error}"})
    return results, attempts, errors


def replay_chunks(subject, mode, speed=1.0, wait=time.sleep, clock=time.monotonic):
    """Подаёт фрагменты EDF по часам записи. Истинные метки здесь не используются."""
    if wait(0):
        return
    model, _ = train(subject, mode)
    raw = model_recording(subject, RUNS[mode][-1])
    controller = ClawController(mode)
    started = clock()

    def wait_for_samples(end_sample):
        return wait(max(0.0, started + end_sample / FS / speed - clock()))

    try:
        for samples, windows in filtered_chunks(raw, STEP_SAMPLES, wait_for_samples):
            events = []
            for window in windows:
                prediction = model.predict(window.samples[np.newaxis])[0]
                event = controller.update(window.end_time, prediction)
                event.update(window_start_sample=window.start_sample, window_end_sample=window.end_sample)
                events.append(event)
            if wait(0):
                return
            yield samples, events
    finally:
        raw.close()


def replay(subject, mode, speed):
    history = []
    for _, events in replay_chunks(subject, mode, speed):
        for event in events:
            history.append({key: value for key, value in event.items() if not key.startswith("window_")})
            print(f"{event['time_s']:6.2f} с | модель {event['prediction']} → {event['confirmed']}"
                  f" | действие {event['action']:5} | x={event['x']:+3} | игрушки={event['toys']} "
                  f"| {claw_display(event['x'])}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Новая папка для результатов")
    parser.add_argument("--jobs", type=int, default=4)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--replay", choices=("movement", "grab"), help="Воспроизвести одного участника в терминале")
    display.add_argument("--screen", action="store_true", help="Открыть настольное окно воспроизведения ЭЭГ")
    parser.add_argument("--subject", type=int, default=5)
    parser.add_argument("--speed", type=float, default=1.0, help="Скорость относительно записи")
    args = parser.parse_args()
    if not args.screen and args.output is None:
        parser.error("Укажите --output для сохранения результатов.")
    if args.output is not None and args.output.exists():
        parser.error("Папка существует. Укажите новую папку.")
    if args.jobs < 1 or not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("jobs и speed должны быть положительными.")
    if args.output is not None:
        args.output.mkdir(parents=True)
        (args.output / "config.json").write_text(CONFIG.read_text(), encoding="utf-8")
    mne.set_log_level("ERROR")
    if args.screen:
        from src.hvat.claw_screen import open_screen

        open_screen(args.speed, args.output, args.subject)
        return
    if args.replay:
        with threadpool_limits(limits=1):
            history = replay(args.subject, args.replay, args.speed)
        write_csv(args.output / "timeline.csv", history)
        return
    subjects = [i for i in range(1, 110) if i not in (88, 92, 100)]
    results, attempts, errors = [], [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for index, (rows, trials, failed) in enumerate(pool.map(worker, subjects), 1):
            results.extend(rows)
            attempts.extend(trials)
            errors.extend(failed)
            if index % 20 == 0:
                print(f"Участники: {index}/{len(subjects)}", flush=True)
    write_csv(args.output / "metrics.csv", results)
    write_csv(args.output / "attempts.csv", attempts)
    if errors:
        write_csv(args.output / "errors.csv", errors)
    else:
        (args.output / "errors.csv").write_text("subject,mode,error\n")
    for mode in ("movement", "grab"):
        with threadpool_limits(limits=1):
            _, _, history = evaluate(5, mode, trace=True)
        write_csv(args.output / f"s005_{mode}_timeline.csv", history)
    print(f"Результаты: {len(results)}, ошибки: {len(errors)}")


if __name__ == "__main__":
    main()
