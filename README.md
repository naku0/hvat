# HVAT

Настольный симулятор BCI. Он воспроизводит запись ЭЭГ в темпе устройства и управляет игровой клешнёй по прогнозам персональной модели.

```bash
python -m src.hvat.claw_prototype --screen
```

## Подготовка

В корне проекта создай окружение на Python 3.13 с поддержкой Tkinter и установи зависимости.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для демонстрации и тестов скачай шесть EDF из [EEGMMIDB 1.0.0, участник S005](https://physionet.org/files/eegmmidb/1.0.0/S005/) в каталог `data/eegmmidb-1.0.0/S005/`.

| Режим | Обучение | Воспроизведение |
|---|---|---|
| Движение | `S005R04.edf`, `S005R12.edf` | `S005R08.edf` |
| Захват | `S005R06.edf`, `S005R14.edf` | `S005R10.edf` |

Файлы `.event` для демонстрации и тестов не нужны. В окне доступны «Движение · R08» и «Захват · R10». Если установлен весь датасет, можно выбрать другого совместимого участника.

Чтобы сохранить хронологии и статичный PNG сцены, передай новый каталог, например `--output results/runs/demo-01`.

```bash
python -m unittest discover -s tests -v
```

[Отчёт HVAT](report/README.md)
