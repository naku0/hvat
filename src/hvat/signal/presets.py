"""Фиксированные параметры ЭЭГ из экспериментов HVAT."""

from src.hvat.signal.preprocessing import EEGPreprocessor

FS = 160
CHANNELS = ("FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4")
PAIRS = (("FC3", "FC4"), ("C3", "C4"), ("CP3", "CP4"))
BANDS = {"A": None, "B": (4, 40), "C": (8, 30)}


def processor(variant):
    return EEGPreprocessor(FS, BANDS[variant], order=4)
