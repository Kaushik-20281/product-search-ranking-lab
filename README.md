# Product Search Ranking Lab

**Can a small machine learning model rank a shopper's product results better than simple keyword matching?** This project studies that question using labeled product-search examples.

Given a query and a set of products already retrieved for it, the app reorders those products. It is a **reranker**: it does not crawl stores, fetch live inventory, or generate products.

## What the experiment found

The data has 261 distinct queries, so the evaluation keeps every product for one query together. We used five-fold GroupKFold cross-validation and measured each query only in the fold where it was held out.

| Method | NDCG@10 | MRR@10 |
| --- | ---: | ---: |
| Keyword coverage baseline | 0.915 | **0.908** |
| Original logistic model | 0.875 | 0.853 |
| TF-IDF similarity model | **0.920** | 0.898 |

The TF-IDF model improves NDCG@10 by about 0.005, while MRR@10 falls by about 0.010 versus the baseline. That means it orders the graded list slightly better on average, but the simple keyword baseline is more likely to put a highly relevant item in the first position. The original model performed worse than the baseline. These mixed results are the finding; the model is not claimed to win every measure.

Scores are averages of out-of-fold predictions across the 261 queries. Fold-to-fold variation is saved in `artifacts/metrics.json` after training. The app lets you inspect the held-out predictions for individual queries and see where methods differ.

## Dataset

The project uses the Crowdflower Search Results Relevance labeled training file, containing about 10,158 query-product examples across 261 queries before cleaning. Product titles and descriptions have human relevance grades from 1 to 4. The downloader fetches the 4.91 MB CSV from the [Hugging Face dataset repository](https://huggingface.co/datasets/napsternxg/kaggle_crowdflower_ecommerce_search_relevance/blob/main/train.csv). Its source is the [Kaggle Crowdflower Search Results Relevance competition](https://www.kaggle.com/c/crowdflower-search-relevance/overview). Review the source terms before redistribution; this repository excludes the dataset file.

Project label choices:

- Grades 3 and 4 count as high relevance when training the binary classifier.
- `grade - 1` is used as the graded gain for NDCG.
- MRR counts the first grade 3 or 4 item as a successful result.

These choices are documented so the experiment can be reproduced and debated.

## Methods

1. **Keyword baseline:** fraction of unique query words found in the product title, after removing a small fixed set of common words.
2. **Original logistic model:** learned token and overlap features. It is retained in the comparison because it underperformed and illustrates why a learned model is not automatically better.
3. **TF-IDF similarity model:** combines word unigram/bigram and character n-gram query-to-title similarity, query-to-description similarity, and overlap features. Logistic regression learns a ranking score for each query-product pair.

The score is a ranking signal, not a calibrated probability. Similarity features use only training-fold text when fitting each cross-validation model.

## Metrics

- **NDCG@10** rewards putting high-grade products near the top and gives more value to grade 4 than grade 3.
- **MRR@10** rewards placing the first grade 3 or 4 product near the top.

Looking at both matters: one metric describes the quality of the whole top-ten ordering; the other focuses on how quickly a strong result appears.

## Run on Windows

Install Python 3.10 or newer. Open PowerShell **in this project folder**, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/download_data.py
python src/prepare_data.py
python src/train.py
streamlit run app.py
```

The Streamlit app opens in your browser. Choose a query and switch ranking methods to compare their product order. “Human grade” is the dataset rating; “keyword coverage” shows how many query words appear in the title.

## Project layout

```text
app.py                  Interactive comparison and metric dashboard
src/download_data.py    Downloads the small labeled CSV
src/prepare_data.py     Cleans and validates the input data
src/ranking.py          Features, models, and ranking metrics
src/train.py            Five-fold query-grouped experiment
```

Downloaded data, model files, and generated evaluation outputs are excluded from Git by `.gitignore`.

## Limitations and next research steps

- The labeled set has only 261 distinct queries; results may vary on new query types or modern catalogs.
- It covers English text and title/description matching, not live retrieval, inventory, personalization, or multilingual search.
- Relevance labels come from an older competition dataset and may not match today's shoppers' preferences.
- The reported cross-validation results are for model exploration. A stronger portfolio study should add a second dataset or an untouched external test set before making broad claims.
- Useful next experiments: tune the decision target, compare a pairwise ranking loss, inspect error cases by query type, and test whether descriptions help on held-out queries.

Run on Windows:
After you start the app, open http://localhost:8501 in your browser. This address works only on your computer while the app is running; it isn’t a public link you can share.

## Citation

Aaron Zukoff, Anna Montoya, Justin Tenuto, and Wendy Kan, “Crowdflower Search Results Relevance” (Kaggle, 2015). Source details are listed in the [dataset card](https://huggingface.co/datasets/napsternxg/kaggle_crowdflower_ecommerce_search_relevance).
