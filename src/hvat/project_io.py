"""Пути проекта и запись таблиц."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
