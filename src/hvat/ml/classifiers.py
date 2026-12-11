"""Фиксированные конфигурации для первого эксперимента."""

from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.hvat.signal.features import FeatureExtractor


def build_classifier(model, features, sampling_rate, channels, asymmetry_pairs):
    if model == "Dummy":
        return DummyClassifier(strategy="most_frequent")

    if features == "csp":
        transform = CSP(n_components=4, reg=0.1, cov_est="epoch", log=True)
    else:
        pairs = asymmetry_pairs if features == "asymmetry" else ()
        transform = FeatureExtractor(sampling_rate, channels, asymmetry_pairs=pairs)

    if model == "LDA":
        return make_pipeline(transform, StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if model == "RF":
        return make_pipeline(transform, RandomForestClassifier(
            n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42, n_jobs=1,
        ))
    raise ValueError(f"Неизвестная модель: {model}")
