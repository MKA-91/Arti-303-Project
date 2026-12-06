"""Create SYNTHETIC demo data. It is random and must not be reported as real results."""
import numpy as np
import pandas as pd

from studyconnect.matching import SLOTS

rng = np.random.default_rng(42)


def habits(n):
    return pd.DataFrame({
        "studytime": rng.integers(1, 5, n), "failures": rng.integers(0, 4, n),
        "absences": rng.integers(0, 20, n), "freetime": rng.integers(1, 6, n),
        "goout": rng.integers(1, 6, n), "schoolsup": rng.choice(["yes", "no"], n),
    })


habits(200).to_csv("data/sample/synthetic_students.csv", index=False)
peers = habits(30)
peers.insert(0, "slots", [";".join(rng.choice(SLOTS[:28], 6, replace=False)) for _ in range(30)])
peers.insert(0, "course", rng.choice(["CSC 305", "ARTI 303"], 30))
peers.insert(0, "name", [f"Demo Student {i:02d}" for i in range(1, 31)])
peers.to_csv("data/sample/synthetic_peers.csv", index=False)
