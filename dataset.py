import io
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TARGET = "Final Grade"
FEATURES = {
    "First Period Grade": (0, 20),
    "Second Period Grade": (0, 20),
    "Weekly Study Time Band": (1, 4),
    "Past Class Failures": (0, 4),
}
SOURCE_COLUMNS = dict(zip(["G1", "G2", "studytime", "failures", "G3"], [*FEATURES, TARGET]))
STUDY_BANDS = {1: "Under 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "Over 10 hours"}
EXAMPLE = pd.DataFrame([[12, 14, 2, 0], [9, 10, 3, 1]], columns=list(FEATURES))


def validate_inputs(frame):
    if frame.empty:
        raise ValueError("The CSV needs at least one student row.")
    missing = [column for column in FEATURES if column not in frame]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    values = frame[list(FEATURES)].apply(pd.to_numeric, errors="coerce")
    for column, (minimum, maximum) in FEATURES.items():
        numbers = values[column]
        valid = numbers.between(minimum, maximum) & numbers.mod(1).eq(0)
        if not valid.all():
            row = np.flatnonzero(~valid.to_numpy())[0] + 1
            raise ValueError(f"Data row {row} needs a whole number from {minimum} to {maximum} for {column}.")
    return values.astype(int)


URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

def load_data():
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    archive = directory / "student-performance.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        with urlopen(URL, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        partial.replace(archive)
    with ZipFile(archive) as outer, ZipFile(io.BytesIO(outer.read("student.zip"))) as inner:
        source = inner.read("student-por.csv")
    (directory / "student-por.csv").write_bytes(source)
    original = pd.read_csv(io.BytesIO(source), sep=";")
    unique = original.drop_duplicates()
    cleaned = unique[list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS)
    validate_inputs(cleaned)
    if not cleaned[TARGET].between(0, 20).all():
        raise ValueError("All final grades must be between 0 and 20.")
    cleaned.to_csv(directory / "student-grades.csv", index=False)
    return cleaned, len(original) - len(unique)

