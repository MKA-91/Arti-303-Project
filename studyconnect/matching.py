"""Study partner matching: hard rules first, then ranking by habit similarity."""
import numpy as np
import pandas as pd

from .data import FEATURES, DataError, clean, validate

DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
SLOTS = [f"{day}-{hour}" for day in DAYS for hour in range(8, 22)]
PEER_COLUMNS = ["name", "course", "slots"] + FEATURES
RESULT_COLUMNS = ["name", "course", "shared_hours", "shared_slots",
                  "same_cluster", "habit_distance"]


def normalize_course(code):
    """'csc305' and ' CSC 305 ' both become 'CSC305'."""
    return "".join(str(code).upper().split())


def parse_slots(text):
    """Turn 'Sun-10;Mon-11' into a set, ignoring unknown values."""
    return {part.strip() for part in str(text).split(";")} & set(SLOTS)


def prepare_peers(frame):
    """Validate and clean a table of possible study partners."""
    missing = [c for c in PEER_COLUMNS if c not in frame.columns]
    if missing:
        raise DataError(f"Peer file is missing columns: {', '.join(missing)}")
    validate(frame)
    return clean(frame)


def find_matches(student, peers, model):
    """Require same course and shared time; rank same-cluster, similar peers first."""
    course = normalize_course(student["course"])
    mine = parse_slots(student["slots"])
    if not course:
        raise DataError("Please enter a course code.")
    if not mine:
        raise DataError("Please choose at least one free hour.")
    own = model.prepare(pd.DataFrame([student]))
    own_cluster = model.kmeans.predict(own)[0]
    vectors = model.prepare(peers)
    clusters = model.kmeans.predict(vectors)
    results = []
    for position, (_, peer) in enumerate(peers.iterrows()):
        shared = mine & parse_slots(peer["slots"])
        if normalize_course(peer["course"]) != course or not shared:
            continue
        results.append({
            "name": peer["name"],
            "course": course,
            "shared_hours": len(shared),
            "shared_slots": "; ".join(sorted(shared, key=SLOTS.index)),
            "same_cluster": bool(clusters[position] == own_cluster),
            "habit_distance": round(float(np.linalg.norm(vectors[position] - own[0])), 3),
        })
    table = pd.DataFrame(results, columns=RESULT_COLUMNS)
    return table.sort_values(["same_cluster", "habit_distance", "shared_hours"],
                             ascending=[False, True, False]).reset_index(drop=True)
