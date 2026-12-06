# StudyConnect (Python): AI study partner finder

ARTI303 final project draft. Category: AI for Education.

## Problem
- **Target user:** university students looking for study partners.
- **Problem:** finding classmates with the same course, shared free time and similar study habits.
- **Inputs:** course, free hours and six habit values. **Output:** ranked list of partners.
- **Why AI:** K-Means finds groups across several habits without labeled "good partner" data.

## Dataset
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5TG7T. License: CC BY 4.0.
Page: https://archive.ics.uci.edu/dataset/320/student+performance

Download it, extract it (including any inner zip) and copy `student-mat.csv` to `data/raw/`.
Without it the app uses **synthetic** data, which is only for testing.
Columns used: studytime, failures, absences, freetime, goout, schoolsup.
G3 (final grade) is only used to describe clusters. Sex, age and family fields are not used.

**Limitations:** the data comes from two Portuguese secondary schools, not university students.
It has no partner outcomes, course codes like ours or weekly free slots. Peers in the app are made up.

## Run (from this folder)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py
    python -m pytest

Settings are in `config.yaml`. Exports and logs go to `outputs/`.

## Workflow and design
Load, validate, clean, explore, visualize, transform, export, summary (`studyconnect/data.py`,
`plots.py`). Clustering is in `model.py`, matching in `matching.py`, the interface in `app.py`.
Cleaning drops exact duplicates (all columns) and rows with missing or invalid values.

## AI method and evaluation
Features are standardized (yes/no becomes 1/0). K-Means is run for k = 2 to 6 and the highest
silhouette score is chosen. Stability is the mean adjusted Rand index against five other seeds.
Neither measure shows that matches are good. Review example matches and errors by hand.
Other limits: K-Means uses Euclidean distance, which is crude for ordinal and yes/no values;
skewed absences may dominate; similar students are not necessarily the best partners.

## Example input and expected behavior
| Input | Expected |
|---|---|
| Course and a free hour shared with a demo peer | Ranked list; same-cluster peers first |
| Course nobody has | "No match" warning |
| No free hours | Error asking for at least one hour |
| CSV missing a required column | Error naming the column |

Peer CSV columns: name, course, slots (like `Sun-10;Mon-14`) and the six habit columns.
