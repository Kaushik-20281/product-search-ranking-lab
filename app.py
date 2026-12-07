"""Explore out-of-fold product search rankings and evaluation results."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "artifacts" / "cv_predictions.csv"
METRICS = ROOT / "artifacts" / "metrics.json"
METHODS = {
    "keyword_baseline": ("Keyword baseline", "keyword_score"),
    "original_logistic": ("Original logistic model", "original_score"),
    "tfidf_similarity": ("TF-IDF similarity model", "tfidf_score"),
}

st.set_page_config(page_title="Product Search Ranking Lab", page_icon=":material/search:", layout="wide")
st.title("Product search ranking lab", icon=":material/search:")
st.caption("A small applied-ML study: can a learned model rank product results better than keyword matching?")

if not PREDICTIONS.exists() or not METRICS.exists():
    st.info("The experiment has not been run yet. Follow the setup and run steps in README.md.")
    st.stop()

predictions = pd.read_csv(PREDICTIONS).fillna({"query": "", "product_title": ""})
metrics = json.loads(METRICS.read_text(encoding="utf-8"))
results = metrics["results"]
baseline_ndcg = results["keyword_baseline"]["NDCG@10"]
baseline_mrr = results["keyword_baseline"]["MRR@10"]
candidate = results["tfidf_similarity"]
ndcg_delta = candidate["NDCG@10"] - baseline_ndcg
mrr_delta = candidate["MRR@10"] - baseline_mrr

st.subheader("What the experiment found")
st.markdown(
    f"The TF-IDF model changes the trade-off: **NDCG@10 {ndcg_delta:+.3f}** versus the keyword baseline, "
    f"and **MRR@10 {mrr_delta:+.3f}**. It improves graded ordering slightly in this run, but the baseline is better at putting a highly relevant result first."
)
st.caption("These are five-fold cross-validation averages. Each query stays entirely in one fold, so the model never trains on a query it is being evaluated on.")

cards = st.columns(3)
for card, key in zip(cards, METHODS):
    name, _ = METHODS[key]
    with card:
        with st.container(border=True):
            st.markdown(f"**{name}**")
            st.metric("NDCG@10", f"{results[key]['NDCG@10']:.3f}")
            st.metric("MRR@10", f"{results[key]['MRR@10']:.3f}")

st.subheader("Inspect a query")
query = st.selectbox("Choose a search query", sorted(predictions["query"].unique().tolist()))
method_key = st.segmented_control(
    "Ranking method",
    options=list(METHODS),
    format_func=lambda key: METHODS[key][0],
    default="tfidf_similarity",
    key="ranking_method",
)
method_name, score_column = METHODS[method_key or "tfidf_similarity"]
group = predictions[predictions["query"] == query].copy()
group = group.sort_values(score_column, ascending=False, kind="stable").head(10).copy()
group.insert(0, "Rank", range(1, len(group) + 1))
group["Keyword coverage"] = group.keyword_score.map(lambda score: f"{score:.0%}")
group["Model score"] = group[score_column].map(lambda score: f"{score:.4f}")
group["Human grade"] = group.grade.astype(int)
display = group[["Rank", "product_title", "Keyword coverage", "Model score", "Human grade"]]
display = display.rename(columns={"product_title": "Product title"})
display = display.reset_index(drop=True)
st.caption(f"Showing out-of-fold rankings for **{method_name}**. The model score is a ranking signal, not a calibrated probability.")
st.dataframe(
    display,
    hide_index=True,
    alt=f"Top ranked product candidates for the query {query}, with keyword coverage, model score and human relevance grade.",
)

with st.expander("What do these measures mean?"):
    st.markdown(
        "- **NDCG@10** rewards placing highly rated products near the top and gives more credit for grade 4 than grade 3.\n"
        "- **MRR@10** looks for the first grade 3 or 4 product; it rewards getting a strong result into the top ranks quickly.\n"
        "- **Keyword coverage** is the share of query words found in a product title. It is simple and explainable, but does not understand meaning.\n"
        "- **Human grade** is the dataset's rating from 1 (least relevant) to 4 (most relevant)."
    )
