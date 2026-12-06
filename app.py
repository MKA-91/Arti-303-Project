"""Streamlit entry point. Run with: streamlit run app.py"""
import logging

import matplotlib.pyplot as plt
import streamlit as st

from studyconnect import data, matching, model, plots
from studyconnect.config import ROOT, load_config, setup_logging


def show(figure):
    st.pyplot(figure)
    plt.close(figure)


def main():
    st.set_page_config(page_title="StudyConnect", layout="wide")
    st.title("StudyConnect: study partner finder")
    try:
        config = load_config()
        setup_logging(config["log_file"])

        st.sidebar.header("Data")
        upload = st.sidebar.file_uploader("Habit dataset (CSV)", type="csv")
        real_path = ROOT / config["data"]["default_path"]
        if upload is not None:
            source = upload
        elif real_path.exists():
            source = real_path
            st.sidebar.success("Using the dataset in data/raw")
        else:
            source = ROOT / config["data"]["sample_path"]
            st.sidebar.warning("Using SYNTHETIC data. Results are for testing only.")

        raw = data.load_data(source)
        report = data.validate(raw)
        cleaned = data.clean(raw)
        habit_model = model.train(cleaned, **config["model"])
        clustered = cleaned.assign(cluster=habit_model.labels)

        data_tab, ai_tab, match_tab = st.tabs(["Data", "AI clustering", "Find partners"])

        with data_tab:
            st.subheader("Validation and summary")
            st.json({**report, **data.summarize(raw, cleaned)})
            statistics, correlations = data.explore(cleaned)
            st.dataframe(statistics)
            show(plots.histograms(cleaned))
            show(plots.correlation_map(correlations))
            if st.button("Export results"):
                folder = ROOT / config["output_dir"]
                data.export(cleaned, folder, "cleaned.csv")
                data.export(clustered, folder, "clustered.csv")
                st.success(f"Saved to {folder}")
            st.download_button("Download clustered data", clustered.to_csv(index=False),
                               "clustered.csv", "text/csv")

        with ai_tab:
            first, second, third = st.columns(3)
            first.metric("Clusters (k)", habit_model.k)
            second.metric("Silhouette score", f"{habit_model.silhouette:.3f}")
            third.metric("Seed stability (ARI)", f"{habit_model.stability:.3f}")
            show(plots.silhouette_curve(habit_model.scores))
            show(plots.cluster_scatter(habit_model.prepare(cleaned), habit_model.labels))
            st.subheader("Average habits per cluster")
            st.dataframe(model.cluster_profiles(cleaned, habit_model.labels))
            if "G3" in clustered:
                st.subheader("Final grade by cluster (not used for training)")
                st.dataframe(clustered.groupby("cluster")["G3"].describe())
            st.info("Clusters describe similar habits. They do not show that two "
                    "students will study well together.")

        with match_tab:
            st.caption("Demo peers are made up. Do not upload real personal data.")
            peer_upload = st.file_uploader("Peer list (CSV, optional)", type="csv")
            peer_source = peer_upload if peer_upload is not None else ROOT / config["data"]["peers_path"]
            peers = matching.prepare_peers(data.load_data(peer_source))
            with st.form("student"):
                course = st.text_input("Course code", "CSC 305")
                slots = st.multiselect("Free hours (day-start hour)", matching.SLOTS,
                                       default=["Sun-10", "Sun-11"])
                studytime = st.slider("Weekly study time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)", 1, 4, 2)
                failures = st.slider("Past class failures", 0, 4, 0)
                absences = st.number_input("Absences", 0, 93, 2)
                freetime = st.slider("Free time (1 low to 5 high)", 1, 5, 3)
                goout = st.slider("Going out (1 low to 5 high)", 1, 5, 3)
                schoolsup = st.selectbox("Extra educational support", ["no", "yes"])
                submitted = st.form_submit_button("Find partners")
            if submitted:
                student = dict(course=course, slots=";".join(slots), studytime=studytime,
                               failures=failures, absences=absences, freetime=freetime,
                               goout=goout, schoolsup=schoolsup)
                results = matching.find_matches(student, peers, habit_model)
                if results.empty:
                    st.warning("No match: nobody shares this course and a free hour.")
                else:
                    st.dataframe(results)
    except data.DataError as error:
        st.error(str(error))
    except Exception:
        logging.getLogger(__name__).exception("Unexpected error")
        st.error("Something went wrong. See the log file for details.")


if __name__ == "__main__":
    main()
