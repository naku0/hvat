"""Проверка переноса E1 между R04 и R12 на участниках EEGMMIDB."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from statistics import median

import mne
from threadpoolctl import threadpool_limits

from src.hvat.project_io import ROOT, write_csv
from src.hvat.pilot_control import confirmed, evaluate_commands, unique_annotation_parts
from experiments.pilot_s005 import DIRECTIONS, FS, GUARD, STEP, VARIANTS, WINDOW, fit_and_score, load_windows
from src.hvat.dataset import recording_path

EXPECTED = 106
DIRECTION_NAMES = tuple(f"R{train:02d}_R{test:02d}" for train, test in DIRECTIONS)
CONFIRMATIONS = (1, 2, 3, 4)
KEYS = ("direction", "task", "filter", "features", "model")
LIMITS = {
    "balanced_accuracy": (0.70, True),
    "false_rest_activations_per_min": (2, False),
    "miss_fraction": (0.30, False),
    "median_delay_s": (2, False),
    "p90_delay_s": (3, False),
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def preflight():
    records = defaultdict(list)
    for row in read_csv(ROOT / "results/metrics/recordings.csv"):
        if row["run"] in {"04", "12"}:
            records[row["subject_id"], int(row["run"])].append(row)
    data_root = ROOT / "data/eegmmidb-1.0.0"
    expected_ids = {f"S{i:03d}" for i in range(1, 110)}
    audit, eligible, blockers = [], [], []
    for subject_id in sorted(expected_ids | {subject for subject, _ in records}):
        rows = {run: records[subject_id, run] for run in (4, 12)}
        row = {"subject_id": subject_id}
        reasons, errors = [], []
        if subject_id not in expected_ids:
            errors.append("unexpected_subject_id")
        for run, matches in rows.items():
            suffix = f"R{run:02d}"
            if len(matches) != 1:
                errors.append(f"{suffix}:inventory_rows={len(matches)}")
                continue
            record = matches[0]
            row[f"{suffix}_sampling_hz"] = record["sampling_hz"]
            row[f"{suffix}_path"] = record["edf_path"]
            row[f"{suffix}_deviations"] = record["deviations"]
            try:
                hz = float(record["sampling_hz"])
            except ValueError:
                errors.append(f"{suffix}:invalid_sampling_rate")
                continue
            if hz != FS:
                reasons.append(f"{suffix}:sampling_rate={hz:g}")
                continue
            if subject_id in expected_ids:
                expected_path = recording_path(data_root, int(subject_id[1:]), run)
                if expected_path.relative_to(data_root).as_posix() != record["edf_path"]:
                    errors.append(f"{suffix}:unexpected_edf_path")
                if not expected_path.is_file():
                    errors.append(f"{suffix}:missing_edf")
            if record["edf_status"] != "ok" or record["error"]:
                errors.append(f"{suffix}:inventory_error={record['edf_status']} {record['error']}".strip())
        if errors:
            blockers.append(f"{subject_id}: " + ", ".join(errors))
        if not reasons and not errors:
            eligible.append(int(subject_id[1:]))
        audit.append(row | {"eligible": not reasons and not errors, "reason": "|".join(reasons + errors)})
    if len(eligible) != EXPECTED:
        blockers.append(f"Число подходящих участников: {len(eligible)}. Ожидалось: {EXPECTED}.")
    return eligible, audit, blockers


def criteria(row, limits=LIMITS):
    failed, missing = [], []
    for field, (cutoff, minimum) in limits.items():
        value = row.get(field)
        if value is None or not math.isfinite(value):
            missing.append(field)
        elif (minimum and value < cutoff) or (not minimum and value > cutoff):
            failed.append(field)
    return {
        "passed": not failed and not missing and not row.get("error"),
        "failed_criteria": "|".join(failed),
        "missing_criteria": "|".join(missing),
    }


def run_subject(subject):
    subject_id = f"S{subject:03d}"
    scores, controls = [], []
    windows, load_errors = {}, {}
    mne.set_log_level("ERROR")
    with threadpool_limits(limits=1):
        for run in (4, 12):
            for band in ("B", "C"):
                try:
                    windows[run, band] = load_windows(run, band, subject)
                except Exception as error:
                    load_errors[run, band] = f"R{run:02d} {type(error).__name__}: {error}"
        for train, test in DIRECTIONS:
            for band, feat, model in VARIANTS:
                key = {
                    "subject_id": subject_id, "direction": f"R{train:02d}_R{test:02d}", "task": "E1",
                    "filter": "-" if model == "Dummy" else band, "features": feat, "model": model,
                }
                load_failed = [load_errors[run, band] for run in (train, test) if (run, band) in load_errors]
                score = key.copy()
                if load_failed:
                    score.update(error_stage="load", error=" | ".join(load_failed))
                else:
                    try:
                        test_data = windows[test, band]
                        values, pred, *_ = fit_and_score(windows[train, band], test_data, "E1", feat, model)
                        score.update(values)
                    except Exception as error:
                        score.update(error_stage="fit_or_score", error=f"{type(error).__name__}: {error}")
                scores.append(score)
                for n in CONFIRMATIONS:
                    control = key | {"confirmation": n, "balanced_accuracy": score.get("balanced_accuracy")}
                    if score.get("error"):
                        control.update(error_stage=score["error_stage"], error=score["error"])
                    else:
                        try:
                            _, _, times, annotations, end_sample = test_data
                            states = confirmed(pred, n, "T0")
                            metrics, _, _ = evaluate_commands(times, states, annotations, "E1", FS, end_sample)
                            rest_labeled = sum(
                                b - a for (_, _, label), parts in zip(annotations, unique_annotation_parts(annotations))
                                if label == "T0" for a, b in parts
                            )
                            observed = metrics["rest_observed_s"]
                            control.update(metrics)
                            control.update(
                                rest_labeled_s=rest_labeled / FS,
                                rest_active_fraction=metrics["rest_active_s"] / observed if observed else None,
                            )
                        except Exception as error:
                            control.update(error_stage="control", error=f"{type(error).__name__}: {error}")
                    controls.append(control | criteria(control))
    return scores, controls


def equivalent(old, new):
    new = "" if new is None else str(new)
    if old == new:
        return True
    try:
        return math.isclose(float(old), float(new), rel_tol=1e-12, abs_tol=1e-12)
    except ValueError:
        return False


def compare_smoke(scores, controls):
    comparison = []
    for kind, rows, key_columns in (
        ("scores", scores, KEYS), ("control", controls, KEYS + ("confirmation",)),
    ):
        old = {tuple(row[k] for k in key_columns): row
               for row in read_csv(ROOT / "results/metrics" / f"s005_pilot_{kind}.csv")
               if row["task"] == "E1"}
        new = {tuple(str(row[k]) for k in key_columns): row for row in rows}
        if len(new) != len(rows):
            raise ValueError(f"Дублированные ключи в таблице {kind}")
        for key in sorted(old.keys() | new.keys()):
            fields = [
                f"{field}: {previous!r} → {new[key].get(field)!r}"
                for field, previous in old.get(key, {}).items()
                if not equivalent(previous, new.get(key, {}).get(field))
            ]
            if key not in old or key not in new:
                fields.insert(0, "missing_row")
            comparison.append({"table": kind, "key": "|".join(key), "match": not fields,
                               "differences": " | ".join(fields)})
    return comparison


def validate_coverage(subjects, scores, controls):
    expected = {
        (f"S{subject:03d}", direction, "E1", "-" if model == "Dummy" else band, feat, model)
        for subject in subjects for direction in DIRECTION_NAMES for band, feat, model in VARIANTS
    }
    for rows, fields, keys in (
        (scores, ("subject_id", *KEYS), expected),
        (controls, ("subject_id", *KEYS, "confirmation"), {(*key, n) for key in expected for n in CONFIRMATIONS}),
    ):
        found = {tuple(row[k] for k in fields) for row in rows}
        if found != keys or len(rows) != len(keys):
            raise ValueError(f"Неполная таблица: {len(rows)} строк вместо {len(keys)}; "
                             f"отсутствуют {len(keys - found)}, лишних {len(found - keys)}.")


def summarize(controls, total):
    groups = defaultdict(list)
    for row in controls:
        groups[tuple(row[k] for k in ("filter", "features", "model", "confirmation"))].append(row)
    summary, reasons = [], []
    for (band, feat, model, n), rows in groups.items():
        labels = {"filter": band, "features": feat, "model": model, "confirmation": n}
        row = labels | {"participants": total}
        passed_sets = []
        for direction in DIRECTION_NAMES:
            subset = [r for r in rows if r["direction"] == direction]
            passed = {r["subject_id"] for r in subset if r["passed"]}
            passed_sets.append(passed)
            row[f"{direction}_passed"] = len(passed)
            row[f"{direction}_share"] = len(passed) / total
            row[f"{direction}_errors"] = sum(bool(r.get("error")) for r in subset)
            row[f"{direction}_missing_metrics"] = sum(bool(r["missing_criteria"]) for r in subset)
            for column in ("rest_active_fraction", "rest_active_s"):
                values = [r[column] for r in subset if r.get(column) is not None]
                row[f"{direction}_median_{column}"] = median(values) if values else None
            failed = Counter(field for r in subset for field in r["failed_criteria"].split("|") if field)
            missing = Counter(field for r in subset for field in r["missing_criteria"].split("|") if field)
            reasons.extend(labels | {"direction": direction, "criterion": field, "failed": failed[field],
                                     "missing": missing[field]} for field in LIMITS)
        both = passed_sets[0] & passed_sets[1]
        row.update(both_passed=len(both), both_share=len(both) / total,
                   both_subjects="|".join(sorted(both)))
        summary.append(row)
    return sorted(summary, key=lambda row: -row["both_passed"]), reasons


def write_report(output, subjects, audit, scores, controls, summary, reasons, jobs, overlap_ids):
    real = [row for row in controls if row["model"] != "Dummy"]
    real_summary = [row for row in summary if row["model"] != "Dummy"]
    maximum = max(r["both_passed"] for r in real_summary)
    if maximum:
        displayed = [r for r in real_summary if r["both_passed"] == maximum]
    else:
        displayed = sorted(real_summary, key=lambda r: -sum(r[f"{d}_passed"] for d in DIRECTION_NAMES))[:5]
    incomplete = [row for row in controls if row.get("error") or row["missing_criteria"]]
    errors = [row for row in scores if row.get("error")]
    control_errors = sum(bool(r.get("error")) for r in controls)
    no_latency = [r for r in incomplete if r.get("hits") == 0 and
                  r["missing_criteria"] == "median_delay_s|p90_delay_s"]
    excluded = ", ".join(r["subject_id"] for r in audit if not r["eligible"])
    results = [
        f"| {r['filter']} | {r['features']} | {r['model']} | {r['confirmation']} | "
        f"{r['R04_R12_passed']} | {r['R12_R04_passed']} | {r['both_passed']}/{len(subjects)} ({r['both_share']:.1%}) |"
        for r in displayed
    ]
    failed = Counter()
    missing = Counter()
    for r in reasons:
        if r["model"] != "Dummy":
            failed[r["criterion"]] += r["failed"]
            missing[r["criterion"]] += r["missing"]
    labels = {
        "balanced_accuracy": "Balanced Accuracy",
        "false_rest_activations_per_min": "Ложные активации в минуту T0",
        "miss_fraction": "Доля пропусков", "median_delay_s": "Медианная задержка", "p90_delay_s": "P90 задержки",
    }
    reasons_table = [f"| {labels[k]} | {failed[k]} | {missing[k]} |" for k in sorted(LIMITS, key=failed.get, reverse=True)]
    rates = [
        f"| {n} | {median(r['rest_active_fraction'] for r in real if r['confirmation'] == n and r.get('rest_active_fraction') is not None):.1%} |"
        for n in CONFIRMATIONS
        if any(r['confirmation'] == n and r.get('rest_active_fraction') is not None for r in real)
    ]
    directional_sets = [
        {r["subject_id"] for r in real if r["direction"] == direction and r["passed"]}
        for direction in DIRECTION_NAMES
    ]
    dirs = [f"| {direction.replace('_', '→')} | {len(passed)} / {len(subjects)} |"
            for direction, passed in zip(DIRECTION_NAMES, directional_sets)]
    any_both = {subject for row in real_summary for subject in row["both_subjects"].split("|") if subject}
    both_any_configuration = directional_sets[0] & directional_sets[1]
    ba_pass = defaultdict(set)
    for r in scores:
        if r["model"] != "Dummy" and r.get("balanced_accuracy") is not None and r["balanced_accuracy"] >= 0.70:
            ba_pass[tuple(r[k] for k in ("subject_id", "filter", "features", "model"))].add(r["direction"])
    ba_both = {key[0] for key, directions in ba_pass.items() if len(directions) == 2}
    report = [
        "# E1: перенос персональной модели между R04 и R12", "",
        f"Проверили {len(subjects)} участников × 2 направления. Все пары EDF на месте. "
        f"Исключены по инвентаризации: {excluded} (128 Гц в обоих запусках). R08 зарезервированы.", "",
        f"160 Гц, окна {WINDOW} отсчётов (2 с), шаг {STEP} (250 мс), перекрытие 87,5%. "
        f"Защитный отступ {GUARD / FS:g} с относится к отбору размеченных окон. "
        "Все полные окна проходят через модель и подтверждение. Каждый классификатор и все обучаемые преобразования обучались заново на тренировочной записи.", "",
        f"Число рабочих процессов: {jobs}. Один поток вычислительных библиотек на процесс. "
        f"MNE {version('mne')}, NumPy {version('numpy')}, SciPy {version('scipy')}, scikit-learn {version('scikit-learn')}.", "",
        f"{len(scores)} строк моделей и {len(controls)} строк управления, включая Dummy. "
        f"Строк с ошибками загрузки или расчёта моделей: {len(errors)}. Ошибок расчёта управления: {control_errors}. "
        f"Прогонов управления с ошибкой или неопределённым обязательным показателем: {len(incomplete)}. "
        f"Из них в {len(no_latency)} прогонах не было ни одной распознанной попытки, поэтому медиана и P90 "
        f"задержки не определены ({sum(r['model'] == 'Dummy' for r in no_latency)} Dummy, "
        f"{sum(r['model'] != 'Dummy' for r in no_latency)} обучаемых моделей). "
        "Строки с отсутствующей обязательной метрикой считаются непрошедшими.", "",
        "## Результат по фиксированной конфигурации", "",
        f"**Максимум для одной конфигурации в обоих направлениях: {maximum}/{len(subjects)}.** "
        + ("В таблице конфигурации с этим результатом." if maximum else
           "В таблице пять конфигураций с наибольшим суммарным числом проходов по отдельным направлениям."), "",
        "| Фильтр | Признаки | Модель | Подтверждение | R04→R12 | R12→R04 | Оба |",
        "|---|---|---|---:|---:|---:|---:|", *results, "",
        f"У {len(any_both)}/{len(subjects)} участников хотя бы одна комбинация прошла оба направления. "
        "Это диагностическая сводка с перебором вариантов, а не доля для единой конфигурации.", "",
        "| Направление | Участники, прошедшие хотя бы с одной конфигурацией |", "|---|---:|", *dirs, "",
        f"При разрешении разных конфигураций в разных направлениях оба прогона прошли "
        f"{len(both_any_configuration)} участников ({', '.join(sorted(both_any_configuration)) or 'никто'}). "
        f"Порог BA без требований к управлению прошли в обоих направлениях {len(ba_both)} участников "
        "хотя бы на одной фиксированной комбинации фильтра, признаков и модели.", "",
        "Критерии применены без округления: BA ≥ 70%, ≤ 2 новых ложных активаций/мин наблюдаемого T0, "
        "≤ 30% пропусков, медиана ≤ 2 с и P90 ≤ 3 с.", "",
        "| Критерий | Не прошёл | Не определён |", "|---|---:|---:|", *reasons_table, "",
        f"Счётчики относятся к {len(real)} строкам обучаемых моделей по обоим направлениям и четырём правилам подтверждения. "
        "Критерии могут не проходить одновременно, BA одной модели повторяется для каждого правила.", "",
        "## Активность в покое", "",
        "| Подтверждение | Медианная доля времени активности в наблюдаемом T0 |", "|---:|---:|", *rates, "",
        "Сохранили полную однозначно размеченную длительность T0 и наблюдаемую длительность с первого решения. "
        "Частоту ложных команд и долю активности считаем по наблюдаемому T0, как в пилоте. "
        f"В пересечениях аннотаций ({', '.join(overlap_ids) or 'таких записей не было'}) предсказания сохранены, "
        "но перекрытые отсчёты и команды в них не оцениваем. Задержка считается от начала исходной аннотации.", "",
        "## Вывод", "",
        "Это перенос между двумя запусками знакомого человека. Короткий покой EEGMMIDB ограничивает точность оценки "
        "редких ложных команд. Долю участников, необходимую для выбора V1, ещё предстоит согласовать. "
        "По этому прогону не делаем вывод о готовности механики.", "",
        "[Сводка](summary.csv) · [Модели](scores.csv) · [Управление](control.csv) · "
        "[Причины отказа](criterion_counts.csv) · [Состав выборки](preflight.csv)", "",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Новая папка для результатов")
    parser.add_argument("--smoke", action="store_true", help="Сравнить S005 с сохранённым пилотом")
    parser.add_argument("--smoke-dir", type=Path, default=ROOT / "results/e1-cohort/smoke-s005")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs должен быть положительным")
    if args.output.exists():
        parser.error(f"Папка уже существует, укажите новую: {args.output}")
    if not args.smoke:
        try:
            comparison = read_csv(args.smoke_dir / "comparison.csv")
        except OSError as error:
            parser.error(f"Не удалось прочитать сверку S005: {error}. Сначала выполните --smoke.")
        if Counter(row["table"] for row in comparison) != {"scores": 26, "control": 104} or not all(
            row["match"] == "True" for row in comparison
        ):
            parser.error("Сверка S005 не пройдена. Сначала выполните --smoke в новой папке.")

    args.output.mkdir(parents=True, exist_ok=False)
    if args.smoke:
        scores, controls = run_subject(5)
        validate_coverage([5], scores, controls)
        write_csv(args.output / "scores.csv", scores)
        write_csv(args.output / "control.csv", controls)
        comparison = compare_smoke(scores, controls)
        write_csv(args.output / "comparison.csv", comparison)
        different = sum(not r["match"] for r in comparison)
        print(f"S005: {len(comparison)} строк, расхождений: {different}", flush=True)
        if different:
            raise SystemExit(1)
        return

    subjects, audit, blockers = preflight()
    write_csv(args.output / "preflight.csv", audit)
    if blockers:
        print("\n".join(blockers), flush=True)
        raise SystemExit(1)

    print(f"До запуска подтверждено {len(subjects)} участников и {2 * len(subjects)} EDF.", flush=True)
    scores, controls = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (subject_scores, subject_controls) in enumerate(pool.map(run_subject, subjects), 1):
            scores.extend(subject_scores)
            controls.extend(subject_controls)
            if i % 10 == 0 or i == len(subjects):
                print(f"Участники: {i}/{len(subjects)}", flush=True)

    validate_coverage(subjects, scores, controls)
    summary, reasons = summarize(controls, len(subjects))
    for name, rows in (("scores", scores), ("control", controls), ("summary", summary), ("criterion_counts", reasons)):
        write_csv(args.output / f"{name}.csv", rows)
    overlap_ids = [r["subject_id"] for r in audit if r["eligible"] and
                   any("annotation_overlap" in r.get(f"R{run:02d}_deviations", "") for run in (4, 12))]
    write_report(args.output, subjects, audit, scores, controls, summary, reasons, args.jobs, overlap_ids)
    print(f"Готово: {len(scores)} моделей, {len(controls)} прогонов управления. {args.output}", flush=True)


if __name__ == "__main__":
    main()
