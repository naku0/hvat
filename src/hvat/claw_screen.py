"""Настольное воспроизведение EDF с диагностикой входа модели."""

import time
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import mkdtemp
from threading import Event

import numpy as np
from threadpoolctl import threadpool_limits

from src.hvat.claw_prototype import RUNS, model_recording, replay_chunks
from src.hvat.claw_scene import SCALE, SIZE, ClawScene, grab_frame
from src.hvat.project_io import write_csv
from src.hvat.signal.presets import CHANNELS, FS

SCENARIOS = {"movement": "Движение · R08", "grab": "Захват · R10"}
PLOT_CHANNELS = tuple(name for name in ("C3", "Cz", "C4") if name in CHANNELS) or CHANNELS[:3]
PLOT_SAMPLES = 6 * FS
STATE_NAMES = {"INIT": "Ожидает подтверждения", "T0": "Покой", "T1": "Левая кисть", "T2": "Правая кисть"}
SCENE_WIDTH, CANVAS_HEIGHT = (size * SCALE for size in SIZE)
PLOT_WIDTH = 420
BACKGROUND = "#131f31"
PANEL = "#192e43"
BORDER = "#467b83"
GRID = "#345365"
TEXT = "#e3ece7"
MUTED = "#a2c6bd"
ACCENT = "#ffdc8c"


def available_subjects():
    compatible = {}
    for subject in range(1, 110):
        for run in {run for runs in RUNS.values() for run in runs}:
            try:
                raw = model_recording(subject, run)
            except (OSError, ValueError, KeyError, RuntimeError, EOFError):
                continue
            compatible[subject, run] = set(raw.annotations.description)
            raw.close()
    result = {}
    for mode, runs in RUNS.items():
        required = {"T0", "T1", "T2"} if mode == "movement" else {"T0", "T1"}
        result[mode] = [
            subject for subject in range(1, 110)
            if all((subject, run) in compatible for run in runs)
            and required <= (compatible[subject, runs[0]] | compatible[subject, runs[1]])
        ]
    return result


class ScreenStream:
    """У каждого прогона свои очередь, сигнал остановки и состояние модели."""

    def __init__(self, executor, subject, mode, speed):
        self.inbox = SimpleQueue()
        self.stopped = Event()
        self.future = executor.submit(self.run, subject, mode, speed)

    def run(self, subject, mode, speed):
        with threadpool_limits(limits=1):
            for chunk in replay_chunks(subject, mode, speed, wait=self.stopped.wait):
                if self.stopped.is_set():
                    break
                self.inbox.put(chunk)

    def cancel(self):
        self.stopped.set()
        self.future.cancel()


def draw_signal(canvas, signal_uv, received, event, signal_start=0):
    canvas.delete("all")
    left, top = 38, 15
    right, bottom = canvas.winfo_width() - 12, CANVAS_HEIGHT - 43
    if right <= left:
        return
    first = max(0, received - PLOT_SAMPLES)
    last = first + PLOT_SAMPLES

    def x(sample):
        return left + (sample - first) * (right - left) / PLOT_SAMPLES

    if event:
        start, end = event["window_start_sample"], event["window_end_sample"]
        canvas.create_rectangle(x(max(first, start)), top, x(end), bottom, fill="#233e52", outline="")

    for sample in range(ceil(first / FS) * FS, last + 1, FS):
        canvas.create_line(x(sample), top, x(sample), bottom, fill=GRID)
        canvas.create_text(x(sample), bottom + 12, text=str(sample // FS), fill=MUTED)
    if received:
        canvas.create_line(x(received), top, x(received), bottom, fill=MUTED, dash=(2, 4))
    if event:
        canvas.create_line(x(end), top, x(end), bottom, fill=ACCENT)
    canvas.create_text(right, bottom + 29, text="Время записи, с", fill=MUTED, anchor="e")

    shown = None if signal_uv is None else signal_uv[
        [CHANNELS.index(name) for name in PLOT_CHANNELS], first - signal_start:received - signal_start
    ]
    peak = float(np.max(np.abs(shown))) if shown is not None and shown.size else 0
    limit = max(20, ceil(peak / 10) * 10)
    height = (bottom - top) / len(PLOT_CHANNELS)
    for i, (name, color) in enumerate(zip(PLOT_CHANNELS, ("#81e6c1", "#a9cdff", "#e7a6da"))):
        y = top + (i + 0.5) * height
        canvas.create_text(left - 8, y, text=name, fill=color, anchor="e")
        canvas.create_line(left, y, right, y, fill=GRID)
        if shown is not None and shown.shape[1] > 1:
            points = [(x(first + j), y - value * height * 0.43 / limit) for j, value in enumerate(shown[i])]
            canvas.create_line(points, fill=color)
    canvas.create_text(left, top, text=f"±{limit} мкВ", fill=MUTED, anchor="nw")


def open_screen(speed, output=None, preferred_subject=5):
    import tkinter as tk
    from tkinter import ttk

    from PIL import ImageTk

    neutral_scene = ClawScene()
    if output is not None:
        neutral_scene.render().save(output / "scene-2x.png")

    root = tk.Tk()
    root.title("HVAT · Клешня")
    root.resizable(False, False)
    panel = tk.Frame(root, background=BACKGROUND, padx=16, pady=14)
    panel.grid()
    tk.Label(panel, text="HVAT · Клешня", font=("TkDefaultFont", 20, "bold"),
             background=BACKGROUND, foreground=TEXT).grid(sticky="w")

    controls = tk.Frame(panel, background=BACKGROUND)
    controls.grid(sticky="w", pady=(8, 12))
    tk.Label(controls, text="Сценарий", background=BACKGROUND, foreground=MUTED).pack(side="left", padx=(0, 4))
    scenario = ttk.Combobox(controls, values=list(SCENARIOS.values()), width=18, state="disabled")
    scenario.pack(side="left", padx=(0, 12))
    scenario.current(0)
    tk.Label(controls, text="Участник", background=BACKGROUND, foreground=MUTED).pack(side="left", padx=(0, 4))
    subject = ttk.Combobox(controls, width=7, state="disabled")
    subject.pack(side="left", padx=(0, 8))

    body = tk.Frame(panel, background=BACKGROUND)
    body.grid(sticky="w")
    canvases = []
    for column, (title, width) in enumerate((("Игровое поле", SCENE_WIDTH), ("ЭЭГ на входе модели", PLOT_WIDTH))):
        tk.Label(body, text=title, font=("TkDefaultFont", 13, "bold"),
                 background=BACKGROUND, foreground=TEXT).grid(row=0, column=column, sticky="w", pady=(0, 4))
        border = tk.Frame(body, background=BORDER, padx=1, pady=1)
        border.grid(row=1, column=column, sticky="nw", padx=(0, 14) if column == 0 else 0)
        canvas = tk.Canvas(border, width=width, height=CANVAS_HEIGHT, background=PANEL,
                           borderwidth=0, highlightthickness=0)
        canvas.grid()
        canvases.append(canvas)
    field, plot = canvases
    sprite = field.create_image(0, 0, anchor="nw")

    position_status, window_status = tk.StringVar(), tk.StringVar()
    for column, (value, color) in enumerate(((position_status, MUTED), (window_status, ACCENT))):
        tk.Label(body, textvariable=value, background=BACKGROUND,
                 foreground=color).grid(row=2, column=column, sticky="w", pady=(4, 0))
    tk.Label(body, text="Каналы модели   " + " · ".join(CHANNELS), wraplength=PLOT_WIDTH,
             justify="left", background=BACKGROUND, foreground=MUTED).grid(row=3, column=1, sticky="w")

    footer = tk.Frame(panel, background=BACKGROUND)
    footer.grid(sticky="ew", pady=(10, 0))
    diagnostics = [tk.StringVar(value="—") for _ in range(3)]
    for i, (title, value) in enumerate(zip(
        ("Прогноз модели", "Подтверждённое состояние", "Действие клешни"), diagnostics, strict=True
    )):
        column = i * 2
        footer.columnconfigure(column, weight=1, uniform="diagnostic")
        card = tk.Frame(footer, background=PANEL, highlightbackground=BORDER,
                        highlightthickness=1, padx=10, pady=5)
        card.grid(row=0, column=column, sticky="ew")
        tk.Label(card, text=title, background=PANEL, foreground=MUTED).grid(sticky="w")
        tk.Label(card, textvariable=value, background=PANEL,
                 foreground=ACCENT if i == 0 else TEXT,
                 font=("TkDefaultFont", 12, "bold")).grid(sticky="w")
        if i < 2:
            tk.Label(footer, text="→", background=BACKGROUND, foreground=MUTED,
                     padx=7).grid(row=0, column=column + 1)
    status = tk.StringVar(value="Воспроизведение ЭЭГ · — · — · 0.00 с · Проверка записей EEGMMIDB…")
    tk.Label(footer, textvariable=status, background=PANEL, foreground=MUTED,
             anchor="w", padx=10, pady=5).grid(row=1, column=0, columnspan=5, sticky="ew", pady=(5, 0))

    pool = ThreadPoolExecutor(max_workers=1)
    inventory = pool.submit(available_subjects)
    available = {}
    stream = None
    samples_uv = np.empty((len(CHANNELS), 0))
    received = 0
    history = []
    scene = neutral_scene
    animation = None
    shown = None
    mode = "movement"
    chosen = f"S{preferred_subject:03d}"

    def show_status(message, received=0):
        status.set(f"Воспроизведение ЭЭГ · {chosen or '—'} · R{RUNS[mode][-1]:02d} · {received / FS:.2f} с · {message}")

    def paint(now):
        nonlocal shown
        event = history[-1] if history else None
        position, toys = (event["x"], event["toys"]) if event else (0, 0)
        frame, y = grab_frame(now - animation[0], animation[1]) if animation else ("open", 48)
        image_key = (scene, position, frame, y)
        if image_key != shown:
            field.image = ImageTk.PhotoImage(scene.render(position, frame, y))
            field.itemconfigure(sprite, image=field.image)
            shown = image_key
        draw_signal(plot, samples_uv, received, event, received - samples_uv.shape[1])

        prediction, confirmed, action = "—", "—", "—"
        boundary = "Накопление сигнала" if received else "Окно прогноза   —"
        if event:
            names = STATE_NAMES | ({"T1": "Обе кисти"} if mode == "grab" else {})
            stamp = f"{event['time_s']:.2f} с"
            prediction = f"{names[event['prediction']]} · {stamp}"
            confirmed = f"{names[event['confirmed']]} · {stamp}"
            action = f"{event['action']} · {stamp}"
            boundary = f"Окно прогноза   [{event['window_start_sample'] / FS:.2f}; {event['time_s']:.2f}) с"
        for value, text in zip(diagnostics, (prediction, confirmed, action), strict=True):
            value.set(text)
        position_status.set(f"Позиция {position:+d}   ·   Игрушки {toys}")
        window_status.set(boundary)

    def begin(_event=None):
        nonlocal stream, animation, mode, chosen, scene, samples_uv, received
        if not available:
            return
        if stream is not None:
            stream.cancel()
            stream = None
        animation = None
        scene = neutral_scene
        samples_uv = np.empty((len(CHANNELS), 0))
        received = 0
        history.clear()
        mode = tuple(SCENARIOS)[scenario.current()]
        options = [f"S{person:03d}" for person in available[mode]]
        subject.configure(values=options, state="readonly" if options else "disabled")
        chosen = next((name for name in (subject.get(), chosen, "S005") if name in options), options[0] if options else "")
        subject.set(chosen)
        paint(time.monotonic())
        if not chosen:
            show_status("Нет совместимых записей")
            return
        show_status("Подготовка модели и сигнала…")
        stream = ScreenStream(pool, int(chosen[1:]), mode, speed)

    def tick():
        nonlocal available, stream, animation, scene, samples_uv, received
        now = time.monotonic()
        if not available and inventory.done():
            try:
                available = inventory.result()
            except Exception as error:
                show_status("Ошибка проверки записей")
                print(f"Не удалось проверить записи: {error}")
                return
            scenario.configure(state="readonly")
            if not available[mode] and available["grab"]:
                scenario.current(1)
            begin()

        if stream is not None:
            # При ускоренном прогоне оставляем Tk время на обработку ввода.
            for _ in range(32):
                try:
                    samples, events = stream.inbox.get_nowait()
                except Empty:
                    if stream.future.done() and stream.inbox.empty():
                        try:
                            stream.future.result()
                            if output is not None and history:
                                folder = mkdtemp(dir=output, prefix=f"{chosen}-R{RUNS[mode][-1]:02d}-")
                                write_csv(Path(folder) / "timeline.csv", history)
                            show_status("Завершено", received)
                        except Exception as error:
                            show_status("Ошибка воспроизведения", received)
                            print(f"Ошибка воспроизведения {chosen} · {mode}: {error}")
                        stream = None
                    break
                received += samples.shape[1]
                samples_uv = np.concatenate((samples_uv, samples * 1e6), axis=1)[:, -PLOT_SAMPLES:]
                for event in events:
                    if event["action"] == "GRAB":
                        previous_toys = history[-1]["toys"] if history else 0
                        animation = now, event["toys"] > previous_toys
                    if abs(event["x"]) > scene.extent:
                        scene = ClawScene([event])
                    history.append(event)
                show_status("Воспроизведение" if history else "Накопление сигнала", received)
            paint(now)
        elif animation is not None:
            paint(now)
        if animation is not None and now - animation[0] >= 0.66:
            animation = None
        root.after(40, tick)

    def close():
        if stream is not None:
            stream.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        root.destroy()

    ttk.Button(controls, text="С начала", command=begin).pack(side="left")
    scenario.bind("<<ComboboxSelected>>", begin)
    subject.bind("<<ComboboxSelected>>", begin)
    plot.bind("<Configure>", lambda _: paint(time.monotonic()))
    root.protocol("WM_DELETE_WINDOW", close)
    paint(time.monotonic())
    root.after(40, tick)
    root.mainloop()
