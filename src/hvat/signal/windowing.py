"""Формирование окон по индексам отсчётов."""

from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass(frozen=True)
class EEGWindow:
    samples: np.ndarray
    channels: tuple[str, ...]
    sampling_rate: float
    start_sample: int

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.samples.shape[1]

    @property
    def start_time(self) -> float:
        return self.start_sample / self.sampling_rate

    @property
    def end_time(self) -> float:
        return self.end_sample / self.sampling_rate


class WindowBuffer:
    """Выдаёт полные окна [start_sample, end_sample) в порядке поступления."""

    def __init__(self, window_samples: int, step_samples: int, sampling_rate: float, channels):
        self.window_samples = index(window_samples)
        self.step_samples = index(step_samples)
        self.sampling_rate = sampling_rate
        self.channels = tuple(channels)
        if self.window_samples <= 0 or self.step_samples <= 0:
            raise ValueError("Размер и шаг окна должны быть положительными.")
        if not np.isfinite(sampling_rate) or sampling_rate <= 0 or not self.channels:
            raise ValueError("Нужны частота дискретизации и каналы.")
        self.reset()

    def reset(self):
        self._tail = None
        self._end = None
        self._next_start = None

    def add(self, samples: np.ndarray, start_sample: int) -> list[EEGWindow]:
        start_sample = index(start_sample)
        chunk = np.asarray(samples)
        if start_sample < 0 or chunk.ndim != 2 or chunk.shape[0] != len(self.channels):
            raise ValueError("Неверные индекс начала или форма массива (каналы, отсчёты).")
        if not chunk.shape[1]:
            return []
        if self._end is not None and start_sample < self._end:
            raise ValueError("Фрагмент перекрывается с уже принятыми отсчётами. Для новой записи нужен reset().")
        if start_sample != self._end:
            self.reset()
            self._next_start = start_sample
        data = chunk if self._tail is None else np.concatenate((self._tail, chunk), axis=1)
        self._end = start_sample + chunk.shape[1]
        data_start = self._end - data.shape[1]
        windows = []
        while self._next_start + self.window_samples <= self._end:
            offset = self._next_start - data_start
            windows.append(EEGWindow(
                data[:, offset:offset + self.window_samples].copy(),
                self.channels, self.sampling_rate, self._next_start,
            ))
            self._next_start += self.step_samples
        offset = min(data.shape[1], self._next_start - data_start)
        self._tail = data[:, offset:].copy()
        return windows
