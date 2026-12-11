"""Причинная фильтрация фрагментов ЭЭГ."""

import numpy as np
from scipy.signal import butter, sosfilt


class EEGPreprocessor:
    """Обрабатывает массивы (каналы, отсчёты) с фиксированным порядком каналов."""

    def __init__(
        self,
        sampling_rate: float,
        band_hz: tuple[float, float] | None = None,
        *,
        order: int = 4,
    ):
        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("Частота дискретизации должна быть положительной и конечной.")
        if band_hz is not None and not 0 < band_hz[0] < band_hz[1] < sampling_rate / 2:
            raise ValueError("Границы полосы должны лежать между 0 и частотой Найквиста.")
        if not isinstance(order, (int, np.integer)) or order < 1:
            raise ValueError("Порядок фильтра должен быть положительным целым.")
        self._sos = None if band_hz is None else butter(
            order, band_hz, btype="bandpass", fs=sampling_rate, output="sos"
        )
        self.reset()

    @property
    def sos(self) -> np.ndarray | None:
        """Возвращает копию коэффициентов для анализа характеристики."""
        return None if self._sos is None else self._sos.copy()

    def reset(self) -> None:
        """Начинает новый поток с нулевым состоянием фильтра."""
        self._state = None
        self._channel_count = None

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Обрабатывает очередной фрагмент, сохраняя единицы и порядок каналов."""
        chunk = np.asarray(samples)
        if chunk.ndim != 2 or not chunk.shape[0] or np.iscomplexobj(chunk):
            raise ValueError("Ожидается вещественный массив (каналы, отсчёты).")
        chunk = chunk.astype(np.float64, copy=False)
        if not np.isfinite(chunk).all():
            raise ValueError("Фрагмент содержит NaN или Inf.")
        if self._channel_count is not None and chunk.shape[0] != self._channel_count:
            raise ValueError("Перед сменой набора каналов требуется сброс.")
        if not chunk.shape[1]:
            return chunk
        self._channel_count = chunk.shape[0]
        if self._sos is None:
            return chunk
        if self._state is None:
            self._state = np.zeros((len(self._sos), self._channel_count, 2))
        output, self._state = sosfilt(self._sos, chunk, axis=-1, zi=self._state)
        return output
