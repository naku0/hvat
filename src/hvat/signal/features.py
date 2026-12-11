"""Спектральные признаки для окон ЭЭГ одинаковой длины."""

import numpy as np
from scipy.signal import periodogram
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureExtractor(TransformerMixin, BaseEstimator):
    def __init__(self, sampling_rate, channels, *, asymmetry_pairs=()):
        self.sampling_rate = sampling_rate
        self.channels = channels
        self.asymmetry_pairs = asymmetry_pairs

    def fit(self, samples, labels=None):
        return self

    def transform(self, samples):
        """Принимает массив (окна, каналы, отсчёты) и возвращает строку признаков на окно."""
        samples = np.asarray(samples)
        if samples.ndim != 3 or samples.shape[1] != len(self.channels) or samples.shape[2] < 2:
            raise ValueError("Ожидается массив окон с заданным порядком каналов.")
        if self.sampling_rate <= 60 or not np.isfinite(samples).all():
            raise ValueError("Для μ и β нужны конечные отсчёты и частота выше 60 Гц.")
        freq, psd = periodogram(
            samples, fs=self.sampling_rate, window="hann", detrend="constant", scaling="density"
        )
        df = freq[1] - freq[0]
        power = np.stack([
            psd[..., (freq >= low) & (freq < high)].sum(axis=-1) * df
            for low, high in ((8, 13), (13, 30))
        ], axis=-1)
        log_power = np.log(np.maximum(power, np.finfo(float).tiny))
        features = [log_power.reshape(len(samples), -1)]
        for left, right in self.asymmetry_pairs:
            features.append(log_power[:, self.channels.index(left)] - log_power[:, self.channels.index(right)])
        return np.concatenate(features, axis=1)
