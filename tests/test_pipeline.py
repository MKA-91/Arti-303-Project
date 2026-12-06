import io

import pandas as pd
import pytest

from studyconnect import data, matching, model
from studyconnect.config import ROOT, load_config

ROW = dict(studytime=2, failures=0, absences=4, freetime=3, goout=3, schoolsup="no")


@pytest.fixture(scope="module")
def fitted():
    frame = data.clean(data.load_data(ROOT / load_config()["data"]["sample_path"]))
    return frame, model.train(frame)


def test_semicolon_csv_loads():
    text = ";".join(ROW) + "\n" + ";".join(map(str, ROW.values())) + "\n"
    assert list(data.load_data(io.StringIO(text)).columns) == data.FEATURES


def test_missing_column_rejected():
    with pytest.raises(data.DataError, match="Missing required columns"):
        data.validate(pd.DataFrame([{"studytime": 1}]))


def test_clean_removes_bad_and_duplicate_rows():
    rows = [ROW, ROW, {**ROW, "studytime": 9}, {**ROW, "goout": "abc"},
            {**ROW, "freetime": 2.5}]
    assert len(data.clean(pd.DataFrame(rows))) == 1


def test_same_habits_different_students_are_kept():
    rows = [{**ROW, "id": 1}, {**ROW, "id": 2}]
    assert len(data.clean(pd.DataFrame(rows))) == 2


def test_all_invalid_rejected():
    with pytest.raises(data.DataError):
        data.clean(pd.DataFrame([{**ROW, "schoolsup": "maybe"}]))


def test_model_evaluation(fitted):
    frame, result = fitted
    assert len(result.labels) == len(frame)
    assert -1 <= result.silhouette <= 1
    assert result.k == result.scores.loc[result.scores.silhouette.idxmax(), "k"]


def test_too_little_data_rejected():
    with pytest.raises(data.DataError):
        model.train(pd.DataFrame([ROW, ROW]))


def test_matching_requires_course_and_time(fitted):
    peers = pd.DataFrame([
        {"name": "A", "course": "csc305", "slots": "Sun-10", **ROW},
        {"name": "B", "course": "CSC 305", "slots": "Mon-10", **ROW},
        {"name": "C", "course": "ARTI 303", "slots": "Sun-10", **ROW},
    ])
    student = {"course": "CSC 305", "slots": "Sun-10", **ROW}
    found = matching.find_matches(student, peers, fitted[1])
    assert found["name"].tolist() == ["A"]
    assert found.loc[0, "habit_distance"] == 0


def test_matching_needs_free_time(fitted):
    with pytest.raises(data.DataError):
        matching.find_matches({"course": "CSC 305", "slots": "", **ROW},
                              pd.DataFrame(), fitted[1])
