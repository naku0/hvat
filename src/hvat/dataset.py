"""Чтение локальных записей EEGMMIDB."""

from hashlib import file_digest
from importlib.resources import files
from pathlib import Path

from mne.io import read_raw_edf


def recording_path(root: Path, subject: int, run: int) -> Path:
    subject_id = f"S{subject:03d}"
    return root / subject_id / f"{subject_id}R{run:02d}.edf"


def read_recording(path: Path):
    return read_raw_edf(path, preload=False, verbose="ERROR")


def eegmmidb_checksums() -> dict[str, str]:
    manifest = files("mne").joinpath("data", "eegbci_checksums.txt")
    return dict(line.split() for line in manifest.read_text().splitlines() if line.strip())


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
