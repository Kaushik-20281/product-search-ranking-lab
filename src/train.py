"""Compare rankers with five-fold query-grouped cross-validation."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from ranking import TfidfSimilarityRanker, evaluate, frame_features, lexical_score, make_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "products.csv"
ARTIFACTS = ROOT / "artifacts"
SCORE_COLUMNS = {
    "keyword_baseline": "keyword_score",
    "original_logistic": "original_score",
    "tfidf_similarity": "tfidf_score",
}


def main():
    if not DATA.exists():
        raise FileNotFoundError("Prepared data missing. Run python src/prepare_data.py first.")
    data = pd.read_csv(DATA).fillna({"query": "", "product_title": "", "product_description": ""})
    if data["query"].nunique() < 5:
        raise ValueError("At least five distinct queries are required for grouped cross-validation.")

    fold_rows = []
    out_of_fold = []
    cv = GroupKFold(n_splits=5)
    for fold, (train_index, valid_index) in enumerate(cv.split(data, groups=data["query"]), start=1):
        train = data.iloc[train_index].copy()
        valid = data.iloc[valid_index].copy()
        valid["fold"] = fold
        valid["keyword_score"] = [
            lexical_score(q, title) for q, title in zip(valid["query"], valid.product_title)
        ]

        original = make_model()
        original.fit(frame_features(train), train.high_relevance.astype(int))
        valid["original_score"] = original.predict_proba(frame_features(valid))[:, 1]

        tfidf = TfidfSimilarityRanker().fit(train, train.high_relevance.astype(int))
        valid["tfidf_score"] = tfidf.predict_score(valid)
        out_of_fold.append(valid)
        fold_rows.append({
            "fold": fold,
            **{
                name: evaluate(valid, score_column)
                for name, score_column in SCORE_COLUMNS.items()
            },
        })
        print(f"Finished fold {fold}/5", flush=True)

    predictions = pd.concat(out_of_fold, ignore_index=True)
    fold_summary = {}
    for name in SCORE_COLUMNS:
        fold_summary[name] = {
            metric: {
                "mean": float(np.mean([row[name][metric] for row in fold_rows])),
                "std": float(np.std([row[name][metric] for row in fold_rows], ddof=1)),
            }
            for metric in ("NDCG@10", "MRR@10")
        }
    results = {
        "dataset": "Crowdflower Search Results Relevance (labeled training file)",
        "protocol": "Five-fold GroupKFold; all rows for each query are kept in one fold. Metrics are computed from out-of-fold predictions.",
        "label_definition": "Grades 3-4 are high relevance for model fitting; gain = grade - 1 for NDCG.",
        "rows": int(len(data)),
        "queries": int(data["query"].nunique()),
        "fold_count": 5,
        "grade_counts": {str(k): int(v) for k, v in data.grade.value_counts().sort_index().items()},
        "results": {
            name: evaluate(predictions, score_column)
            for name, score_column in SCORE_COLUMNS.items()
        },
        "fold_variability": fold_summary,
        "per_fold": fold_rows,
    }

    ARTIFACTS.mkdir(exist_ok=True)
    predictions.to_csv(ARTIFACTS / "cv_predictions.csv", index=False)
    (ARTIFACTS / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    final_model = TfidfSimilarityRanker().fit(data, data.high_relevance.astype(int))
    joblib.dump(final_model, ARTIFACTS / "relevance_model.joblib")
    print(json.dumps(results["results"], indent=2))
    print(f"Saved out-of-fold predictions, metrics, and final model under {ARTIFACTS}")


if __name__ == "__main__":
    main()
