# Trump Truth Social Analysis

A reproducible notebook project for analyzing Donald Trump's Truth Social posts.
It combines engagement analysis, K-means, NMF, LDA, BERTopic, semantic event
labels, FAISS search, and an exploratory study that maps text topics to ETFs.

The full write-up is available in the [Markdown report](report.md).
The report is written in Polish; this README provides the public project overview
and reproduction instructions in English.


## Repository layout

```text
README.md          Project documentation and launch instructions
report.md          Regenerated Polish-language report
analysis.ipynb     Single end-to-end analysis workflow
helpers.py         Reusable data, modeling, plotting, and report functions
figures/           PNG figures referenced by report.md
```

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Several gigabytes of free disk space for the virtual environment and model cache

The full workflow is CPU-intensive. K-means/NMF/LDA are relatively quick, while
three BERTopic fits and transformer encoding can take several minutes. Later runs
reuse local embedding, FAISS, and market-price caches.

## Run the project

Install the locked environment:

```bash
uv sync --locked
```

Launch JupyterLab:

```bash
uv run jupyter lab
```

Open `analysis.ipynb` and run all cells in order. The notebook will:

1. Download or load the pinned dataset.
2. Validate and prepare the data.
3. Run engagement and activity analysis.
4. Fit K-means, NMF, and LDA across deterministic seeds.
5. Fit MiniLM and BGE-small BERTopic variants.
6. Build a local FAISS vector store.
7. Assign semantic event, sentiment, and market labels.
8. Map market-related topics to ETFs and download adjusted prices.
9. Run an event study and chronological prediction experiment.
10. Regenerate `report.md`, all report figures, and ignored intermediate outputs.

Notebook outputs are intentionally cleared in the committed file. Calculated
tables are written to `outputs/tables/`, processed data to `outputs/data/`, and
run metadata to `outputs/metadata/run_manifest.json`.

## Data

The project pins version 1 of the Kaggle
[Donald Trump Truths Dataset](https://www.kaggle.com/datasets/epurevsuren/donald-trump-truths-dataset/versions/1):

```text
epurevsuren/donald-trump-truths-dataset/versions/1
```

To use an existing CSV instead of the Kaggle dataset, set `RAW_CSV` in the first configuration cell:

```python
RAW_CSV = ROOT / "path" / "to" / "trump_truths.csv"
```

The expected columns are `id`, `date`, `text`, `url`, `favorites`, `retweets`,
and `replies`.

## Methods

The topic-modeling subset contains original posts with at least four cleaned
words. Classical models use eight topics so their results are directly
comparable. Stability is evaluated over five random seeds. BERTopic compares
`sentence-transformers/all-MiniLM-L6-v2` with `BAAI/bge-small-en` under baseline
and tuned UMAP/HDBSCAN settings.

The financial section uses semantic descriptions to map selected BERTopic topics
to ETFs. Posts from the same day, topic, and ETF are aggregated into one event.
The prediction experiment uses a chronological split; encoders and scaling are
fit only on the training period, and future returns are used only as labels.
This remains a small, transductive, exploratory study rather than a trading system.
