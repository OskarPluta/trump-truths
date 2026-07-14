from __future__ import annotations

import hashlib
import html
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

DATASET_SLUG = "epurevsuren/donald-trump-truths-dataset/versions/1"
RAW_FILENAME = "trump_truths.csv"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en"
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
REQUIRED_COLUMNS = {"id", "date", "text", "url", "favorites", "retweets", "replies"}

LOCAL_STOP_WORDS = {
    "donald",
    "trump",
    "president",
    "america",
    "american",
    "truth",
    "truthsocial",
    "realdonaldtrump",
    "https",
    "www",
}

DEFAULT_TOPIC_LABELS = {
    0: "Poparcia, energia i 2A",
    1: "Konflikt partyjny",
    2: "Mobilizacja i pochwały",
    3: "Nominacje i sądy",
    4: "Geopolityka i komunikaty",
    5: "Biały Dom i wydarzenia",
    6: "Media i amplifikacja",
    7: "Poparcia stanowe i Indiana",
}

THEME_PATTERNS = {
    "Epstein/lista klientów": r"\b(?:epstein|maxwell|ghislaine|client list|client files|bondi)\b",
    "Wenezuela/Maduro": r"\b(?:venezuela|maduro)\b",
    "Wojny i geopolityka": r"\b(?:war|peace|iran|israel|russia|ukraine|china|nato|hostage|middle east)\b",
    "Giełda, taryfy i handel": r"\b(?:stock|stocks|nasdaq|dow|crypto|tariff|tariffs|trade|china|market)\b",
    "Imigracja i granica": r"\b(?:border|immigration|illegal|migrant|ice|deport|criminals)\b",
}

EVENT_LABELS = {
    "policy_threat": "threat of tariffs taxes sanctions regulation investigations penalties legal action import restrictions",
    "policy_support": "support for deregulation tax cuts subsidies approvals favorable policy lower regulation",
    "praise": "praise approval compliments support for a company sector executive investment or business decision",
    "attack": "criticism blame insults accusations attacks against a company sector executive institution or media outlet",
    "investment_jobs": "factories investment jobs hiring production reshoring manufacturing building in America",
    "legal_regulatory": "lawsuits courts judges regulators criminal referrals investigations enforcement legal disputes",
    "geopolitical_risk": "war conflict military escalation sanctions hostages Middle East Russia China Iran Ukraine",
    "neutral_announcement": "neutral announcement schedule ceremony event informational update public appearance",
}

SENTIMENT_LABELS = {
    "positive": "positive sentiment praise approval optimism support benefit opportunity",
    "negative": "negative sentiment criticism anger blame threat accusation risk concern",
    "neutral": "neutral factual information without clear positive or negative sentiment",
    "mixed": "both positive and negative sentiment tradeoffs conflict and support in the same text",
}

MARKET_KIND_LABELS = {
    "company_specific": "mentions a specific public company product executive or corporate action",
    "sector_specific": "about an industry sector such as technology healthcare energy banks defense autos media or materials",
    "macro_economic": "about inflation interest rates jobs taxes trade deficits economic growth or broad market conditions",
    "commodity_related": "about oil gas gold metals agriculture supply shocks or commodity prices",
    "geopolitical_risk": "about war foreign conflict sanctions hostages Middle East China Russia Iran or Ukraine",
    "not_market_related": "campaign endorsements personal attacks ceremonies polls media commentary with little stock market relevance",
}

ETF_DESCRIPTIONS = {
    "SPY": "broad United States stock market and large cap equities",
    "QQQ": "large cap technology growth stocks and Nasdaq companies",
    "XLK": "technology sector software hardware cloud computing and semiconductors",
    "SMH": "semiconductor chip makers artificial intelligence and advanced computing",
    "XLV": "healthcare pharmaceuticals drug prices hospitals insurance and medical companies",
    "XLE": "energy oil gas drilling pipelines and fuel production",
    "XLF": "banks financial services interest rates credit and insurance",
    "XLI": "industrials manufacturing transportation aerospace and capital goods",
    "ITA": "aerospace defense weapons military contractors and national security",
    "XLY": "consumer discretionary autos retail travel and leisure",
    "XLB": "materials steel chemicals mining and raw materials",
    "FXI": "China large cap equities Chinese economy and trade with China",
    "KWEB": "Chinese internet technology and platform companies",
    "USO": "crude oil prices oil supply Middle East energy shock",
    "GLD": "gold safe haven inflation and geopolitical uncertainty",
}


@dataclass
class NMFResult:
    vectorizer: TfidfVectorizer
    model: NMF
    topics: pd.DataFrame
    assignments: pd.DataFrame
    stats: pd.DataFrame


@dataclass
class VectorCacheConfig:
    cache_dir: Path = Path(".cache/vector_store")
    model_name: str = DEFAULT_EMBEDDING_MODEL
    batch_size: int = 256
    normalize_embeddings: bool = True
    force_rebuild: bool = False


@dataclass
class VectorStore:
    cache_dir: Path
    metadata: dict[str, Any]
    index: Any
    embeddings: np.ndarray
    sentences: list[str]


@dataclass
class ClassicalTopicResult:
    method: str
    model: Any
    labels: np.ndarray
    topics: pd.DataFrame


@dataclass
class BERTopicResult:
    variant: str
    model: Any
    labels: np.ndarray
    topic_info: pd.DataFrame
    quality: dict[str, float | int]


def load_raw_data(raw_csv: str | Path | None = None) -> pd.DataFrame:
    """Load a local CSV or the pinned Kaggle dataset used by the report."""
    if raw_csv is not None:
        frame = pd.read_csv(Path(raw_csv))
        return validate_raw_data(frame)

    import kagglehub

    dataset_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
    return validate_raw_data(pd.read_csv(dataset_dir / RAW_FILENAME))


def validate_raw_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and fail early when the expected schema changed."""
    frame = raw_df.copy()
    frame.columns = [str(column).removeprefix("\ufeff").strip() for column in frame.columns]
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    return frame


def clean_text(value: object) -> str:
    text = "" if pd.isna(value) else html.unescape(str(value))
    text = URL_RE.sub(" ", text)
    text = re.sub(r"\bRT:\s*", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[@#]\w+", " ", text)
    text = re.sub(r"[^A-Za-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = validate_raw_data(raw_df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.dropna(subset=["date"]).copy()

    df["text"] = df["text"].fillna("").astype(str)
    df["text_raw"] = df["text"]
    if "is_rt" in df:
        parsed_rt = df["is_rt"].replace(
            {True: 1, False: 0, "true": 1, "false": 0, "True": 1, "False": 0}
        )
        df["is_rt"] = pd.to_numeric(parsed_rt, errors="coerce").fillna(0).astype(int)
    else:
        df["is_rt"] = df["text"].str.startswith("RT:", na=False).astype(int)
    df["contains_url"] = df["text"].str.contains(r"http[s]?://|www\.", regex=True).astype(int)

    for column in ["favorites", "retweets", "replies"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)

    df["engagement"] = df["favorites"] + df["retweets"] + df["replies"]
    df["log_engagement"] = np.log1p(df["engagement"])
    if df["engagement"].nunique() < 3:
        raise ValueError("At least three distinct engagement values are required for terciles.")
    df["engagement_class"] = pd.qcut(
        df["engagement"].rank(method="first"),
        q=3,
        labels=["low", "medium", "high"],
    )

    df["day"] = df["date"].dt.date
    df["hour"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.day_name()
    df["month"] = df["date"].dt.tz_convert(None).dt.to_period("M").astype(str)
    df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)

    df["text_clean"] = df["text"].apply(clean_text)
    df["clean_word_count"] = df["text_clean"].str.split().str.len()
    df["text_length"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()
    df["exclamation_count"] = df["text"].str.count("!")
    df["question_count"] = df["text"].str.count(r"\?")
    df["uppercase_ratio"] = df["text"].apply(uppercase_ratio)

    return df.reset_index(drop=True)


def modeling_subset(df: pd.DataFrame, min_clean_words: int = 4) -> pd.DataFrame:
    mask = (df["is_rt"] == 0) & (df["clean_word_count"] >= min_clean_words)
    return df.loc[mask].copy().reset_index(drop=True)


def dataset_summary(df: pd.DataFrame, model_df: pd.DataFrame) -> pd.DataFrame:
    class_counts = df["engagement_class"].value_counts().sort_index()
    date_min = df["date"].min().date().isoformat()
    date_max = df["date"].max().date().isoformat()
    rows = [
        ("Liczba rekordów", f"{len(df):,}".replace(",", " ")),
        ("Zakres dat UTC", f"{date_min} -- {date_max}"),
        ("Liczba atrybutów", len(df.columns)),
        ("Wpisy autorskie", f"{int((df['is_rt'] == 0).sum()):,}".replace(",", " ")),
        ("Reposty", f"{int((df['is_rt'] == 1).sum()):,}".replace(",", " ")),
        ("Dokumenty użyte do modelowania tematów", f"{len(model_df):,}".replace(",", " ")),
        ("Klasa high w dokumentach modelowania", f"{(model_df['engagement_class'] == 'high').mean():.1%}"),
        ("Mediana zaangażowania", f"{df['engagement'].median():,.0f}".replace(",", " ")),
        ("Średnia zaangażowania", f"{df['engagement'].mean():,.0f}".replace(",", " ")),
        ("Maksimum zaangażowania", f"{df['engagement'].max():,.0f}".replace(",", " ")),
        ("Klasy popularności", " / ".join(f"{key}: {value}" for key, value in class_counts.items())),
    ]
    return pd.DataFrame(rows, columns=["Cecha", "Wartość"])


def engagement_class_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("engagement_class", observed=True)["engagement"]
    return grouped.agg(n="size", min="min", mediana="median", max="max", średnia="mean").reset_index()


def correlation_summary(df: pd.DataFrame) -> pd.DataFrame:
    features = [
        "contains_url",
        "exclamation_count",
        "word_count",
        "text_length",
        "uppercase_ratio",
        "is_rt",
        "question_count",
    ]
    rows = []
    for feature in features:
        rho = df[[feature, "engagement"]].corr(method="spearman").iloc[0, 1]
        rows.append({"Atrybut": feature, "rho Spearmana z zaangażowaniem": rho})
    return pd.DataFrame(rows).sort_values("rho Spearmana z zaangażowaniem")


def theme_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    text = df["text"].str.lower()
    for label, pattern in THEME_PATTERNS.items():
        matched = df.loc[text.str.contains(pattern, regex=True, na=False)]
        if matched.empty:
            continue
        rows.append(
            {
                "Słownik": label,
                "n": len(matched),
                "udział": len(matched) / len(df),
                "top miesiąc": matched["month"].value_counts().idxmax(),
                "top dzień": str(matched["day"].value_counts().idxmax()),
                "śr. zaang.": matched["engagement"].mean(),
                "klasa high": (matched["engagement_class"] == "high").mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def daily_activity_summary(df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Return the busiest UTC days with composition and engagement diagnostics."""
    summary = (
        df.groupby("day", observed=True)
        .agg(
            n=("text", "size"),
            original_posts=("is_rt", lambda values: int((values == 0).sum())),
            reposts=("is_rt", "sum"),
            url_share=("contains_url", "mean"),
            high_share=("engagement_class", lambda values: float((values == "high").mean())),
            mean_engagement=("engagement", "mean"),
        )
        .reset_index()
        .rename(columns={"day": "date_utc"})
        .sort_values(["n", "date_utc"], ascending=[False, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    summary["date_utc"] = summary["date_utc"].astype(str)
    return summary


def theme_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Create one row per post/theme match for episode and timeline analysis."""
    rows: list[pd.DataFrame] = []
    lowered = df["text"].str.lower()
    for label, pattern in THEME_PATTERNS.items():
        matched = df.loc[lowered.str.contains(pattern, regex=True, na=False)].copy()
        if matched.empty:
            continue
        matched["theme"] = label
        rows.append(
            matched[["theme", "day", "month", "engagement", "engagement_class", "id", "url"]]
        )
    if not rows:
        return pd.DataFrame(
            columns=["theme", "day", "month", "engagement", "engagement_class", "id", "url"]
        )
    return pd.concat(rows, ignore_index=True)


def theme_episode_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Select each dictionary's busiest UTC day and describe its engagement."""
    matches = theme_matches(df)
    if matches.empty:
        return pd.DataFrame(columns=["theme", "date_utc", "n", "mean_engagement", "high_share"])
    daily = (
        matches.groupby(["theme", "day"], observed=True)
        .agg(
            n=("id", "size"),
            mean_engagement=("engagement", "mean"),
            high_share=("engagement_class", lambda values: float((values == "high").mean())),
        )
        .reset_index()
        .sort_values(["theme", "n", "mean_engagement", "day"], ascending=[True, False, False, True])
    )
    result = daily.groupby("theme", observed=True, as_index=False).first()
    result = result.rename(columns={"day": "date_utc"})
    result["date_utc"] = result["date_utc"].astype(str)
    return result.sort_values("n", ascending=False).reset_index(drop=True)


def text_vectorizers(model_df: pd.DataFrame) -> tuple[TfidfVectorizer, Any, CountVectorizer, Any]:
    """Fit the shared TF-IDF and count representations used by classical models."""
    stop_words = sorted(ENGLISH_STOP_WORDS | LOCAL_STOP_WORDS)
    tfidf_vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        max_features=5000,
        min_df=5,
        max_df=0.85,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    count_vectorizer = CountVectorizer(
        stop_words=stop_words,
        max_features=5000,
        min_df=5,
        max_df=0.85,
        ngram_range=(1, 2),
    )
    texts = model_df["text_clean"].fillna("")
    return (
        tfidf_vectorizer,
        tfidf_vectorizer.fit_transform(texts),
        count_vectorizer,
        count_vectorizer.fit_transform(texts),
    )


def component_terms(
    components: np.ndarray,
    feature_names: np.ndarray,
    n_terms: int = 10,
) -> pd.DataFrame:
    rows = []
    for topic_id, component in enumerate(components):
        indices = np.asarray(component).argsort()[::-1][:n_terms]
        rows.append(
            {
                "topic": topic_id,
                "top_terms": ", ".join(str(feature_names[index]) for index in indices),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans_topics(
    matrix: Any,
    vectorizer: TfidfVectorizer,
    n_clusters: int = 8,
    random_state: int = 42,
) -> ClassicalTopicResult:
    model = KMeans(
        n_clusters=n_clusters,
        n_init=20,
        max_iter=500,
        random_state=random_state,
    )
    labels = model.fit_predict(matrix)
    topics = component_terms(model.cluster_centers_, vectorizer.get_feature_names_out())
    return ClassicalTopicResult("kmeans", model, labels, topics)


def fit_lda_topics(
    matrix: Any,
    vectorizer: CountVectorizer,
    n_topics: int = 8,
    random_state: int = 42,
) -> ClassicalTopicResult:
    model = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method="batch",
        max_iter=30,
        evaluate_every=-1,
        random_state=random_state,
        n_jobs=1,
    )
    weights = model.fit_transform(matrix)
    labels = weights.argmax(axis=1)
    topics = component_terms(model.components_, vectorizer.get_feature_names_out())
    return ClassicalTopicResult("lda", model, labels, topics)


def safe_silhouette(
    matrix: Any,
    labels: np.ndarray,
    random_state: int,
    sample_size: int = 2000,
) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    size = min(sample_size, matrix.shape[0])
    return float(
        silhouette_score(
            matrix,
            labels,
            metric="cosine",
            sample_size=size if size < matrix.shape[0] else None,
            random_state=random_state,
        )
    )


def umass_coherence(binary_matrix: Any, top_indices: list[np.ndarray]) -> float:
    """Compute mean UMass coherence with add-one smoothing."""
    binary = binary_matrix.astype(bool).astype(np.int8).tocsc()
    topic_scores: list[float] = []
    for indices in top_indices:
        pair_scores: list[float] = []
        for later in range(1, len(indices)):
            word_i = int(indices[later])
            for earlier in range(later):
                word_j = int(indices[earlier])
                document_j = int(binary[:, word_j].sum())
                if document_j == 0:
                    continue
                together = int(binary[:, word_i].multiply(binary[:, word_j]).sum())
                pair_scores.append(math.log((together + 1) / document_j))
        if pair_scores:
            topic_scores.append(float(np.mean(pair_scores)))
    return float(np.mean(topic_scores)) if topic_scores else float("nan")


def evaluate_kmeans_range(
    matrix: Any,
    cluster_counts: range = range(4, 11),
    random_state: int = 42,
) -> pd.DataFrame:
    rows = []
    for n_clusters in cluster_counts:
        model = KMeans(
            n_clusters=n_clusters,
            n_init=20,
            max_iter=500,
            random_state=random_state,
        )
        labels = model.fit_predict(matrix)
        rows.append(
            {
                "n_clusters": n_clusters,
                "silhouette_cosine": safe_silhouette(matrix, labels, random_state),
                "largest_cluster_share": float(pd.Series(labels).value_counts(normalize=True).max()),
                "inertia": float(model.inertia_),
            }
        )
    return pd.DataFrame(rows)


def compare_classical_models(
    tfidf_matrix: Any,
    tfidf_vectorizer: TfidfVectorizer,
    count_matrix: Any,
    count_vectorizer: CountVectorizer,
    seeds: tuple[int, ...] = (40, 41, 42, 43, 44),
    n_topics: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate K-means, NMF, and LDA across deterministic random seeds."""
    run_rows: list[dict[str, float | int | str]] = []
    assignments: dict[str, list[np.ndarray]] = {"kmeans": [], "nmf": [], "lda": []}
    for seed in seeds:
        kmeans = fit_kmeans_topics(tfidf_matrix, tfidf_vectorizer, n_topics, seed)

        nmf = NMF(
            n_components=n_topics,
            init="nndsvda",
            random_state=seed,
            max_iter=700,
            solver="cd",
        )
        nmf_weights = nmf.fit_transform(tfidf_matrix)
        nmf_labels = nmf_weights.argmax(axis=1)

        lda = fit_lda_topics(count_matrix, count_vectorizer, n_topics, seed)

        models = {
            "kmeans": (kmeans.labels, kmeans.model.cluster_centers_, tfidf_matrix),
            "nmf": (nmf_labels, nmf.components_, tfidf_matrix),
            "lda": (lda.labels, lda.model.components_, count_matrix),
        }
        for method, (labels, components, metric_matrix) in models.items():
            assignments[method].append(np.asarray(labels))
            top_indices = [np.asarray(component).argsort()[::-1][:10] for component in components]
            run_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "n_topics": int(len(np.unique(labels))),
                    "silhouette_cosine": safe_silhouette(metric_matrix, labels, seed),
                    "umass": umass_coherence(count_matrix, top_indices),
                    "largest_cluster_share": float(pd.Series(labels).value_counts(normalize=True).max()),
                }
            )

    runs = pd.DataFrame(run_rows)
    stability: dict[str, float] = {}
    stability_std: dict[str, float] = {}
    for method, label_runs in assignments.items():
        scores = [adjusted_rand_score(left, right) for left, right in combinations(label_runs, 2)]
        stability[method] = float(np.mean(scores))
        stability_std[method] = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0

    summary = (
        runs.groupby("method", observed=True)
        .agg(
            n_topics=("n_topics", "max"),
            silhouette_mean=("silhouette_cosine", "mean"),
            silhouette_std=("silhouette_cosine", "std"),
            umass_mean=("umass", "mean"),
            umass_std=("umass", "std"),
            largest_cluster_mean=("largest_cluster_share", "mean"),
        )
        .reset_index()
    )
    summary["ari_mean"] = summary["method"].map(stability)
    summary["ari_std"] = summary["method"].map(stability_std)
    return runs, summary


def fit_nmf_topics(model_df: pd.DataFrame, n_topics: int = 8, random_state: int = 42) -> NMFResult:
    stop_words = sorted(ENGLISH_STOP_WORDS | LOCAL_STOP_WORDS)
    vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        max_features=5000,
        min_df=5,
        max_df=0.85,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(model_df["text_clean"].fillna(""))
    model = NMF(
        n_components=n_topics,
        init="nndsvda",
        random_state=random_state,
        max_iter=700,
        solver="cd",
    )
    weights = model.fit_transform(matrix)
    labels = weights.argmax(axis=1)
    strengths = weights.max(axis=1)

    topics = topic_terms(model, vectorizer, n_terms=10)
    assignments = topic_assignments(model_df, labels, strengths)
    stats = topic_stats(assignments, topics)
    return NMFResult(vectorizer=vectorizer, model=model, topics=topics, assignments=assignments, stats=stats)


def topic_terms(model: NMF, vectorizer: TfidfVectorizer, n_terms: int) -> pd.DataFrame:
    terms = vectorizer.get_feature_names_out()
    rows = []
    for topic_id, component in enumerate(model.components_):
        top_indices = component.argsort()[::-1][:n_terms]
        rows.append(
            {
                "Temat": topic_id,
                "Interpretacja": DEFAULT_TOPIC_LABELS.get(topic_id, f"Temat {topic_id}"),
                "Najważniejsze terminy": ", ".join(terms[index] for index in top_indices),
            }
        )
    return pd.DataFrame(rows)


def topic_assignments(model_df: pd.DataFrame, labels: np.ndarray, strengths: np.ndarray) -> pd.DataFrame:
    columns = [column for column in ["id", "date", "engagement", "engagement_class"] if column in model_df]
    assignments = model_df.loc[:, columns].copy()
    if "id" not in assignments:
        assignments.insert(0, "row_id", model_df.index)
    assignments["nmf_topic"] = labels
    assignments["nmf_weight"] = strengths
    return assignments


def topic_stats(assignments: pd.DataFrame, topics: pd.DataFrame) -> pd.DataFrame:
    stats = (
        assignments.groupby("nmf_topic", observed=True)
        .agg(
            n=("nmf_topic", "size"),
            średnie_zaangażowanie=("engagement", "mean"),
            mediana_zaangażowania=("engagement", "median"),
            klasa_high=("engagement_class", lambda values: (values == "high").mean()),
            średnia_waga=("nmf_weight", "mean"),
        )
        .reset_index()
        .rename(columns={"nmf_topic": "Temat"})
    )
    stats["udział"] = stats["n"] / stats["n"].sum()
    return stats.merge(topics[["Temat", "Interpretacja"]], on="Temat", how="left")[
        ["Temat", "Interpretacja", "n", "udział", "średnie_zaangażowanie", "mediana_zaangażowania", "klasa_high", "średnia_waga"]
    ]


def write_dataframe_outputs(frame: pd.DataFrame, base_path: Path) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(base_path.with_suffix(".csv"), index=False)
    base_path.with_suffix(".md").write_text(dataframe_to_markdown(frame), encoding="utf-8")


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    rows = [[format_value(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    lines = [
        "| " + " | ".join(escape_markdown(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(escape_markdown(value) for value in row) + " |")
    return "\n".join(lines) + "\n"


def format_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        if abs(value) < 1 and value != 0:
            return f"{value:.3f}"
        return f"{value:,.2f}".replace(",", " ")
    return str(value)


def escape_markdown(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def plot_engagement_distribution(df: pd.DataFrame, path: Path) -> None:
    q1, q2 = df["engagement"].quantile([1 / 3, 2 / 3])
    plt.figure(figsize=(9, 5))
    plt.hist(df["log_engagement"], bins=60)
    plt.axvline(np.log1p(q1), linestyle="--", label=f"low/medium: {q1:.0f}")
    plt.axvline(np.log1p(q2), linestyle="--", label=f"medium/high: {q2:.0f}")
    plt.title("Rozkład logarytmu zaangażowania z granicami klas")
    plt.xlabel("log(1 + favorites + retweets + replies)")
    plt.ylabel("Liczba wpisów")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_posts_per_day(df: pd.DataFrame, path: Path) -> None:
    posts_per_day = df.groupby("day").size().reset_index(name="posts_count")
    posts_per_day["day"] = pd.to_datetime(posts_per_day["day"])
    peaks = posts_per_day.sort_values("posts_count", ascending=False).head(8)
    plt.figure(figsize=(13, 5))
    plt.plot(posts_per_day["day"], posts_per_day["posts_count"])
    plt.scatter(peaks["day"], peaks["posts_count"], zorder=3)
    for _, row in peaks.iterrows():
        plt.annotate(
            f"{row['day'].strftime('%Y-%m-%d')}\n{int(row['posts_count'])}",
            (row["day"], row["posts_count"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7,
        )
    plt.title("Liczba wpisów dziennie i największe maksima aktywności")
    plt.xlabel("Data UTC")
    plt.ylabel("Liczba wpisów")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_nmf_topic_engagement(
    assignments: pd.DataFrame,
    topics: pd.DataFrame,
    path: Path,
    random_state: int = 42,
    n_bootstrap: int = 5000,
) -> None:
    """Plot mean engagement with deterministic percentile bootstrap intervals."""
    rng = np.random.default_rng(random_state)
    labels = topics.set_index("Temat")["Interpretacja"]
    rows = []
    for topic_id, group in assignments.groupby("nmf_topic", observed=True):
        values = group["engagement"].to_numpy(dtype=float)
        samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
        mean = float(values.mean())
        lower, upper = np.quantile(samples, [0.025, 0.975])
        rows.append(
            {
                "Interpretacja": labels.loc[topic_id],
                "mean": mean,
                "lower": float(lower),
                "upper": float(upper),
            }
        )
    plot_df = pd.DataFrame(rows).sort_values("mean")
    plt.figure(figsize=(9, 5))
    plt.barh(
        plot_df["Interpretacja"],
        plot_df["mean"],
        xerr=np.vstack([plot_df["mean"] - plot_df["lower"], plot_df["upper"] - plot_df["mean"]]),
        capsize=3,
    )
    plt.title("Średnie zaangażowanie w tematach NMF")
    plt.xlabel("Średnie zaangażowanie")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_nmf_engagement_heatmap(assignments: pd.DataFrame, topics: pd.DataFrame, path: Path) -> None:
    share = pd.crosstab(assignments["nmf_topic"], assignments["engagement_class"], normalize="index")
    share = share.reindex(columns=["low", "medium", "high"])
    labels = topics.set_index("Temat").loc[share.index, "Interpretacja"]
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(share.to_numpy(), aspect="auto", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, label="Udział")
    ax.set_xticks(range(len(share.columns)), share.columns)
    ax.set_yticks(range(len(labels)), labels)
    for row_idx in range(share.shape[0]):
        for col_idx in range(share.shape[1]):
            ax.text(col_idx, row_idx, f"{share.iloc[row_idx, col_idx]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Udział klas popularności w tematach NMF")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_theme_timeline(df: pd.DataFrame, path: Path) -> None:
    matches = theme_matches(df)
    months = pd.Index(sorted(df["month"].unique()), name="month")
    totals = df.groupby("month", observed=True).size().reindex(months)
    timeline = (
        matches.groupby(["month", "theme"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(months, fill_value=0)
        .div(totals, axis=0)
    )
    ax = timeline.plot(figsize=(12, 5), marker="o", linewidth=1.5)
    ax.set_title("Miesięczny udział wpisów pasujących do słowników tematycznych")
    ax.set_xlabel("Miesiąc UTC")
    ax.set_ylabel("Udział wpisów")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_kmeans_range(evaluation: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(evaluation["n_clusters"], evaluation["silhouette_cosine"], marker="o")
    plt.xlabel("Liczba klastrów")
    plt.ylabel("Sylwetka cosinusowa")
    plt.title("Dobór liczby klastrów K-means")
    plt.xticks(evaluation["n_clusters"])
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_bertopic_comparison(comparison: pd.DataFrame, path: Path) -> None:
    plot_df = comparison.sort_values("silhouette_cosine")
    plt.figure(figsize=(9, 4.5))
    plt.barh(plot_df["variant"], plot_df["silhouette_cosine"])
    for index, row in plot_df.reset_index(drop=True).iterrows():
        plt.text(row["silhouette_cosine"], index, f"  {row['n_topics']} tematów", va="center")
    plt.xlabel("Sylwetka cosinusowa")
    plt.title("Porównanie wariantów BERTopic")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_event_study(event_curve: pd.DataFrame, ticker: str, path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(event_curve["relative_session"], event_curve["cumulative_abnormal_return"], marker="o")
    plt.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.axhline(0, color="grey", linewidth=0.8)
    plt.xlabel("Sesja względem zdarzenia")
    plt.ylabel("Skumulowana stopa anormalna")
    plt.title(f"Badanie zdarzeń: {ticker} względem SPY")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_prediction_scores(predictions: pd.DataFrame, score_column: str, path: Path) -> None:
    ordered = predictions.sort_values(score_column).reset_index(drop=True)
    plt.figure(figsize=(8, 4.5))
    colors = np.where(ordered["label"] == "long", "tab:green", "tab:red")
    plt.scatter(ordered[score_column], ordered["future_abnormal"], c=colors, alpha=0.7)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.axhline(0.02, color="tab:green", linestyle="--", linewidth=1, label="próg long = 2%")
    plt.xlabel("Przewidywane prawdopodobieństwo klasy long")
    plt.ylabel("Przyszła stopa anormalna")
    plt.title("Wynik modelu a przyszła stopa anormalna w zbiorze testowym")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def load_or_build_vector_store(sentences: list[str], config: VectorCacheConfig) -> VectorStore:
    cache_dir = Path(config.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / "metadata.json"
    embeddings_path = cache_dir / "embeddings.npy"
    index_path = cache_dir / "index.faiss"
    sentences_path = cache_dir / "sentences.json"
    expected = {
        "model_name": config.model_name,
        "normalize_embeddings": config.normalize_embeddings,
        "n_sentences": len(sentences),
        "fingerprint": fingerprint_sentences(sentences, config.model_name, config.normalize_embeddings),
    }

    if not config.force_rebuild:
        if cache_matches(metadata_path, expected, embeddings_path, index_path, sentences_path):
            return load_vector_store(cache_dir)
        # Migrate the project's own legacy cache without ever deserializing its pickle.
        if cache_matches(metadata_path, expected, embeddings_path, index_path):
            sentences_path.write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
            return load_vector_store(cache_dir)

    from sentence_transformers import SentenceTransformer
    import faiss

    model = SentenceTransformer(config.model_name)
    embeddings = model.encode(
        sentences,
        batch_size=config.batch_size,
        normalize_embeddings=config.normalize_embeddings,
        show_progress_bar=True,
    ).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1]) if config.normalize_embeddings else faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    np.save(embeddings_path, embeddings)
    faiss.write_index(index, str(index_path))
    sentences_path.write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    metadata_path.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return VectorStore(cache_dir=cache_dir, metadata=expected, index=index, embeddings=embeddings, sentences=sentences)


def load_vector_store(cache_dir: str | Path) -> VectorStore:
    import faiss

    cache_dir = Path(cache_dir)
    metadata = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
    embeddings = np.load(cache_dir / "embeddings.npy")
    index = faiss.read_index(str(cache_dir / "index.faiss"))
    sentences = json.loads((cache_dir / "sentences.json").read_text(encoding="utf-8"))
    return VectorStore(cache_dir=cache_dir, metadata=metadata, index=index, embeddings=embeddings, sentences=sentences)


def search_vector_store(store: VectorStore, query: str, top_k: int = 5) -> pd.DataFrame:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(store.metadata["model_name"])
    query_embedding = model.encode(
        [query],
        normalize_embeddings=bool(store.metadata["normalize_embeddings"]),
    ).astype("float32")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    top_k = min(top_k, len(store.sentences))
    scores, indices = store.index.search(query_embedding, top_k)
    rows = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        rows.append({"rank": rank, "score": float(score), "index": int(idx), "text": store.sentences[int(idx)]})
    return pd.DataFrame(rows)


def load_or_build_embeddings(
    sentences: list[str],
    model_name: str,
    cache_dir: str | Path,
    batch_size: int = 512,
    force_rebuild: bool = False,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Load deterministic normalized embeddings or build a local NumPy cache."""
    from sentence_transformers import SentenceTransformer

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / "metadata.json"
    embeddings_path = cache_dir / "embeddings.npy"
    expected = {
        "model_name": model_name,
        "normalize_embeddings": True,
        "n_sentences": len(sentences),
        "fingerprint": fingerprint_sentences(sentences, model_name, True),
    }
    model = SentenceTransformer(model_name)
    if not force_rebuild and cache_matches(metadata_path, expected, embeddings_path):
        return model, np.load(embeddings_path), expected
    embeddings = model.encode(
        sentences,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")
    np.save(embeddings_path, embeddings)
    metadata_path.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return model, embeddings, expected


def topic_quality(labels: np.ndarray, embeddings: np.ndarray) -> dict[str, float | int]:
    labels = np.asarray(labels)
    keep = labels != -1
    kept_labels = labels[keep]
    counts = pd.Series(labels).value_counts()
    non_outlier = counts[counts.index != -1]
    result: dict[str, float | int] = {
        "n_topics": int(len(non_outlier)),
        "outlier_rate": float((labels == -1).mean()),
        "largest_topic_share": float(non_outlier.max() / len(labels)) if not non_outlier.empty else 0.0,
        "silhouette_cosine": float("nan"),
        "davies_bouldin": float("nan"),
        "calinski_harabasz": float("nan"),
    }
    if keep.sum() > 2 and len(np.unique(kept_labels)) > 1:
        result["silhouette_cosine"] = float(
            silhouette_score(embeddings[keep], kept_labels, metric="cosine")
        )
        result["davies_bouldin"] = float(davies_bouldin_score(embeddings[keep], kept_labels))
        result["calinski_harabasz"] = float(
            calinski_harabasz_score(embeddings[keep], kept_labels)
        )
    return result


def fit_bertopic_variant(
    sentences: list[str],
    embeddings: np.ndarray,
    embedding_model: Any,
    variant: str,
    n_neighbors: int,
    min_cluster_size: int,
    min_samples: int,
    random_state: int = 42,
) -> BERTopicResult:
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    model = BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=CountVectorizer(
            stop_words="english",
            ngram_range=(1, 3),
            min_df=2,
        ),
        umap_model=UMAP(
            n_neighbors=n_neighbors,
            n_components=10,
            min_dist=0.0,
            metric="cosine",
            random_state=random_state,
            low_memory=True,
        ),
        hdbscan_model=HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        ),
        calculate_probabilities=False,
        verbose=True,
    )
    labels, _ = model.fit_transform(sentences, embeddings)
    info = model.get_topic_info().copy()
    if "Representation" in info:
        info["top_words"] = info["Representation"].apply(
            lambda words: ", ".join(str(word) for word in list(words)[:8])
        )
    return BERTopicResult(
        variant=variant,
        model=model,
        labels=np.asarray(labels),
        topic_info=info,
        quality=topic_quality(np.asarray(labels), embeddings),
    )


def semantic_post_labels(
    model_df: pd.DataFrame,
    embeddings: np.ndarray,
    embedding_model: Any,
) -> pd.DataFrame:
    """Assign reproducible zero-shot event and sentiment labels by cosine similarity."""
    event_names = list(EVENT_LABELS)
    sentiment_names = list(SENTIMENT_LABELS)
    event_embeddings = embedding_model.encode(
        list(EVENT_LABELS.values()), normalize_embeddings=True
    )
    sentiment_embeddings = embedding_model.encode(
        list(SENTIMENT_LABELS.values()), normalize_embeddings=True
    )
    event_scores = embeddings @ np.asarray(event_embeddings).T
    sentiment_scores = embeddings @ np.asarray(sentiment_embeddings).T
    result = model_df[["id", "date", "url", "text_clean"]].copy().reset_index(drop=True)
    result["event_type"] = [event_names[index] for index in event_scores.argmax(axis=1)]
    result["event_score"] = event_scores.max(axis=1)
    result["sentiment"] = [sentiment_names[index] for index in sentiment_scores.argmax(axis=1)]
    result["sentiment_score"] = sentiment_scores.max(axis=1)
    return result


def map_topics_to_market(
    bertopic_result: BERTopicResult,
    embedding_model: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify BERTopic topics by market relevance and map relevant topics to ETFs."""
    kind_names = list(MARKET_KIND_LABELS)
    kind_embeddings = embedding_model.encode(
        list(MARKET_KIND_LABELS.values()), normalize_embeddings=True
    )
    not_market_index = kind_names.index("not_market_related")
    rows = []
    for row in bertopic_result.topic_info.itertuples(index=False):
        topic_id = int(getattr(row, "Topic"))
        if topic_id == -1:
            continue
        top_words = getattr(row, "top_words", str(getattr(row, "Name", "")))
        representatives = bertopic_result.model.get_representative_docs(topic_id) or []
        examples = " ".join(representatives[:3])[:2500]
        topic_text = f"Keywords: {top_words}\nExamples: {examples}"
        scores = np.asarray(
            embedding_model.encode(topic_text, normalize_embeddings=True)
        ) @ np.asarray(kind_embeddings).T
        best = int(scores.argmax())
        market_score = float(np.delete(scores, not_market_index).max())
        not_market_score = float(scores[not_market_index])
        rows.append(
            {
                "cluster": topic_id,
                "n_posts": int(getattr(row, "Count")),
                "top_words": top_words,
                "market_label": (
                    "market_relevant"
                    if market_score >= not_market_score + 0.02
                    else "not_market_relevant"
                ),
                "market_score": market_score,
                "not_market_score": not_market_score,
                "kind": kind_names[best],
                "kind_score": float(scores[best]),
                "topic_text": topic_text,
            }
        )
    topics = pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)
    market_topics = topics.loc[topics["market_label"] == "market_relevant"].copy()
    if market_topics.empty:
        market_topics = topics.nlargest(min(5, len(topics)), "market_score").copy()

    etf_names = list(ETF_DESCRIPTIONS)
    etf_embeddings = embedding_model.encode(
        list(ETF_DESCRIPTIONS.values()), normalize_embeddings=True
    )
    topic_embeddings = embedding_model.encode(
        market_topics["topic_text"].tolist(), normalize_embeddings=True
    )
    scores = np.asarray(topic_embeddings) @ np.asarray(etf_embeddings).T
    best = scores.argmax(axis=1)
    market_topics["etf"] = [etf_names[index] for index in best]
    market_topics["etf_score"] = scores[np.arange(len(best)), best]
    return topics, market_topics.sort_values("market_score", ascending=False).reset_index(drop=True)


def load_or_download_close_prices(
    tickers: list[str],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache_path: str | Path,
    force_download: bool = False,
) -> pd.DataFrame:
    """Download adjusted close prices once and cache a portable CSV locally."""
    cache_path = Path(cache_path)
    metadata_path = cache_path.with_suffix(".metadata.json")
    if cache_path.exists() and not force_download:
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        cached.index = pd.DatetimeIndex(cached.index).tz_localize(None).normalize()
        if set(tickers).issubset(cached.columns):
            if not metadata_path.exists():
                metadata_path.write_text(
                    json.dumps(
                        {
                            "downloaded_at_utc": datetime.fromtimestamp(
                                cache_path.stat().st_mtime, tz=timezone.utc
                            ).isoformat(),
                            "tickers": sorted(cached.columns),
                            "requested_start": pd.Timestamp(start).date().isoformat(),
                            "requested_end": pd.Timestamp(end).date().isoformat(),
                            "first_session": cached.index.min().date().isoformat(),
                            "last_session": cached.index.max().date().isoformat(),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            return cached.sort_index()

    import yfinance as yf

    data = yf.download(
        sorted(set(tickers)),
        start=pd.Timestamp(start).date().isoformat(),
        end=pd.Timestamp(end).date().isoformat(),
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if data.empty:
        raise RuntimeError("No market prices were downloaded from Yahoo Finance.")
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(sorted(set(tickers))[0])
    close.columns = [str(column) for column in close.columns]
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close.sort_index().dropna(how="all")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    close.to_csv(cache_path)
    metadata_path.write_text(
        json.dumps(
            {
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "tickers": sorted(set(tickers)),
                "requested_start": pd.Timestamp(start).date().isoformat(),
                "requested_end": pd.Timestamp(end).date().isoformat(),
                "first_session": close.index.min().date().isoformat(),
                "last_session": close.index.max().date().isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return close


def build_market_events(
    model_df: pd.DataFrame,
    topic_labels: np.ndarray,
    semantic_labels: pd.DataFrame,
    embeddings: np.ndarray,
    market_topics: pd.DataFrame,
    prices: pd.DataFrame,
    horizon: int = 5,
    threshold: float = 0.02,
    benchmark: str = "SPY",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build one event per topic/ETF/day using only information available at posting time."""
    topic_to_etf = market_topics.set_index("cluster")["etf"].to_dict()
    topic_features = market_topics.set_index("cluster")
    source = semantic_labels.copy().reset_index(drop=True)
    source["cluster"] = np.asarray(topic_labels)
    source["target"] = source["cluster"].map(topic_to_etf)
    source["signal_date"] = source["date"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    source["embedding_row"] = np.arange(len(source))
    source = source.dropna(subset=["target"])

    rows: list[dict[str, Any]] = []
    event_embeddings: list[np.ndarray] = []
    for (signal_date, cluster, target), group in source.groupby(
        ["signal_date", "cluster", "target"], observed=True, sort=True
    ):
        first_possible_session = pd.Timestamp(signal_date) + pd.Timedelta(days=1)
        entry_position = int(prices.index.searchsorted(first_possible_session))
        exit_position = entry_position + horizon
        if exit_position >= len(prices) or target not in prices or benchmark not in prices:
            continue
        required = prices[[target, benchmark]].iloc[[entry_position, exit_position]]
        if required.isna().any().any():
            continue
        target_return = float(prices[target].iloc[exit_position] / prices[target].iloc[entry_position] - 1)
        benchmark_return = float(
            prices[benchmark].iloc[exit_position] / prices[benchmark].iloc[entry_position] - 1
        )
        future_abnormal = target_return if target == benchmark else target_return - benchmark_return
        feature_row = topic_features.loc[int(cluster)]
        indices = group["embedding_row"].to_numpy(dtype=int)
        rows.append(
            {
                "signal_date": pd.Timestamp(signal_date),
                "entry_date": prices.index[entry_position],
                "exit_date": prices.index[exit_position],
                "cluster": int(cluster),
                "target": str(target),
                "kind": str(feature_row["kind"]),
                "market_score": float(feature_row["market_score"]),
                "kind_score": float(feature_row["kind_score"]),
                "etf_score": float(feature_row["etf_score"]),
                "event_type": str(group["event_type"].mode().iloc[0]),
                "event_score": float(group["event_score"].mean()),
                "sentiment": str(group["sentiment"].mode().iloc[0]),
                "sentiment_score": float(group["sentiment_score"].mean()),
                "post_count": int(len(group)),
                "target_return": target_return,
                "benchmark_return": benchmark_return,
                "future_abnormal": future_abnormal,
                "label": "long" if future_abnormal > threshold else "no_long",
            }
        )
        event_embeddings.append(np.asarray(embeddings[indices]).mean(axis=0))
    events = pd.DataFrame(rows).sort_values(["entry_date", "cluster", "target"]).reset_index(drop=True)
    if not event_embeddings:
        return events, np.empty((0, embeddings.shape[1]), dtype="float32")
    return events, np.vstack(event_embeddings).astype("float32")


def calculate_event_study(
    prices: pd.DataFrame,
    event_days: list[pd.Timestamp],
    ticker: str,
    benchmark: str = "SPY",
    window: int = 5,
) -> pd.DataFrame:
    returns = prices[[ticker, benchmark]].pct_change().dropna()
    abnormal = returns[ticker] if ticker == benchmark else returns[ticker] - returns[benchmark]
    event_windows = []
    for day in sorted(set(pd.Timestamp(value).normalize() for value in event_days)):
        position = int(abnormal.index.searchsorted(day + pd.Timedelta(days=1)))
        if position - window < 0 or position + window >= len(abnormal):
            continue
        values = abnormal.iloc[position - window : position + window + 1].to_numpy()
        event_windows.append(values)
    if not event_windows:
        return pd.DataFrame(
            columns=["relative_session", "average_abnormal_return", "cumulative_abnormal_return"]
        )
    average = np.vstack(event_windows).mean(axis=0)
    return pd.DataFrame(
        {
            "relative_session": np.arange(-window, window + 1),
            "average_abnormal_return": average,
            "cumulative_abnormal_return": np.cumsum(average),
        }
    )


def train_market_models(
    events: pd.DataFrame,
    event_embeddings: np.ndarray,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit preprocessing on the chronological training split and evaluate future events."""
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if len(events) < 20:
        raise ValueError("At least 20 market events are required for a chronological evaluation.")
    ordered = events.copy().reset_index(drop=True)
    ordered["embedding_row"] = np.arange(len(ordered))
    ordered = ordered.sort_values(["entry_date", "cluster", "target"]).reset_index(drop=True)
    unique_dates = np.sort(ordered["entry_date"].unique())
    cutoff_index = min(max(int(len(unique_dates) * 0.8), 1), len(unique_dates) - 1)
    cutoff = pd.Timestamp(unique_dates[cutoff_index])
    is_train = ordered["entry_date"] < cutoff
    if is_train.sum() == 0 or (~is_train).sum() == 0:
        raise ValueError("Chronological split produced an empty training or test set.")

    categorical = ["cluster", "target", "kind", "event_type", "sentiment"]
    numeric = [
        "market_score",
        "kind_score",
        "etf_score",
        "event_score",
        "sentiment_score",
        "post_count",
    ]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()
    train_cat = encoder.fit_transform(ordered.loc[is_train, categorical].astype(str))
    test_cat = encoder.transform(ordered.loc[~is_train, categorical].astype(str))
    train_num = scaler.fit_transform(ordered.loc[is_train, numeric].fillna(0))
    test_num = scaler.transform(ordered.loc[~is_train, numeric].fillna(0))
    train_indices = ordered.loc[is_train, "embedding_row"].to_numpy(dtype=int)
    test_indices = ordered.loc[~is_train, "embedding_row"].to_numpy(dtype=int)
    x_train = np.hstack([event_embeddings[train_indices], train_cat, train_num])
    x_test = np.hstack([event_embeddings[test_indices], test_cat, test_num])
    y_train = ordered.loc[is_train, "label"].to_numpy()
    y_test = ordered.loc[~is_train, "label"].to_numpy()
    if len(np.unique(y_train)) < 2:
        raise ValueError("The chronological training split contains only one target class.")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
        "hgb": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.04,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=random_state,
        ),
    }
    predictions = ordered.loc[~is_train].drop(columns="embedding_row").copy().reset_index(drop=True)
    metric_rows = []
    binary_truth = (y_test == "long").astype(int)
    for name, model in models.items():
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        predictions[f"{name}_pred"] = predicted
        probabilities = np.zeros(len(predicted), dtype=float)
        if hasattr(model, "predict_proba") and "long" in model.classes_:
            long_index = list(model.classes_).index("long")
            probabilities = model.predict_proba(x_test)[:, long_index]
        predictions[f"{name}_p_long"] = probabilities
        auc = (
            float(roc_auc_score(binary_truth, probabilities))
            if len(np.unique(binary_truth)) > 1
            else float("nan")
        )
        metric_rows.append(
            {
                "model": name,
                "train_events": int(is_train.sum()),
                "test_events": int((~is_train).sum()),
                "cutoff_date": cutoff.date().isoformat(),
                "accuracy": float(accuracy_score(y_test, predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
                "precision_long": float(precision_score(y_test, predicted, pos_label="long", zero_division=0)),
                "recall_long": float(recall_score(y_test, predicted, pos_label="long", zero_division=0)),
                "f1_long": float(f1_score(y_test, predicted, pos_label="long", zero_division=0)),
                "roc_auc": auc,
            }
        )
    return predictions, pd.DataFrame(metric_rows)


def run_metadata(
    df: pd.DataFrame,
    model_df: pd.DataFrame,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    packages = [
        "pandas",
        "numpy",
        "scikit-learn",
        "sentence-transformers",
        "bertopic",
        "umap-learn",
        "hdbscan",
        "faiss-cpu",
        "yfinance",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_slug": DATASET_SLUG,
        "dataset_rows": int(len(df)),
        "modeling_rows": int(len(model_df)),
        "date_min_utc": df["date"].min().isoformat(),
        "date_max_utc": df["date"].max().isoformat(),
        "corpus_fingerprint": fingerprint_sentences(
            model_df["text_clean"].tolist(), DEFAULT_EMBEDDING_MODEL, True
        ),
        "parameters": parameters,
        "package_versions": versions,
    }


def render_markdown_report(report_path: str | Path, artifacts: dict[str, Any]) -> None:
    """Render the checked-in Polish report exclusively from notebook artifacts."""
    df = artifacts["df"]
    model_df = artifacts["model_df"]
    summary = artifacts["dataset_summary"]
    correlations = artifacts["correlations"]
    activity = artifacts["activity"]
    kmeans_range = artifacts["kmeans_range"]
    classical = artifacts["classical_summary"]
    kmeans_topics = artifacts["kmeans_topics"]
    nmf_topics = artifacts["nmf_topics"]
    nmf_stats = artifacts["nmf_stats"]
    lda_topics = artifacts["lda_topics"]
    bertopic_comparison = artifacts["bertopic_comparison"]
    bge_topics = artifacts["bge_topics"]
    themes = artifacts["themes"]
    theme_episodes = artifacts["theme_episodes"]
    semantic_summary = artifacts["semantic_summary"]
    market_topics = artifacts["market_topics"]
    event_curve = artifacts["event_curve"]
    event_ticker = artifacts["event_ticker"]
    events = artifacts["events"]
    model_metrics = artifacts["model_metrics"]
    predictions = artifacts["predictions"]

    best_k = int(kmeans_range.loc[kmeans_range["silhouette_cosine"].idxmax(), "n_clusters"])
    best_k_score = float(kmeans_range["silhouette_cosine"].max())
    nmf_row = classical.set_index("method").loc["nmf"]
    best_bertopic = bertopic_comparison.loc[
        bertopic_comparison["silhouette_cosine"].idxmax()
    ]
    event_final = (
        float(event_curve["cumulative_abnormal_return"].iloc[-1])
        if not event_curve.empty
        else float("nan")
    )
    prediction_return_summary = (
        predictions.groupby("hgb_pred", observed=True)["future_abnormal"]
        .agg(events="size", mean_abnormal_return="mean", median_abnormal_return="median")
        .reset_index()
    )
    dataset_count = f"{len(df):,}".replace(",", " ")
    modeling_count = f"{len(model_df):,}".replace(",", " ")

    report = f"""# Studium przypadku: analiza wpisów Donalda Trumpa w Truth Social

**Autor:** Oskar Pluta  
**Wersja danych:** Kaggle `epurevsuren/donald-trump-truths-dataset/versions/1`  
**Kod analizy:** [`analysis.ipynb`](analysis.ipynb)

## Streszczenie

Projekt łączy klasyczne modelowanie tematów, embeddingi zdaniowe i eksploracyjne
badanie relacji między treścią wpisów a zachowaniem wybranych funduszy ETF.
Analiza obejmuje {dataset_count} wpisów z okresu {df['date'].min().date()}–{df['date'].max().date()}.
Po odrzuceniu repostów i bardzo krótkich tekstów do modelowania tematów pozostaje
{modeling_count} dokumentów. Część finansowa jest badaniem eksploracyjnym i nie
stanowi dowodu przyczynowości ani strategii inwestycyjnej.

> **Zastrzeżenie:** wyniki części rynkowej nie są poradą inwestycyjną. Mapowanie
> tematów na ETF-y jest heurystyczne, dane cenowe mogą być korygowane, a wyniki
> historyczne nie opisują przyszłych stóp zwrotu.

## Dane i przygotowanie

Źródłem jest [Donald Trump Truths Dataset](https://www.kaggle.com/datasets/epurevsuren/donald-trump-truths-dataset/versions/1).
Zaangażowanie zdefiniowano jako sumę `favorites + retweets + replies`. Tekst
oczyszczono z adresów URL, prefiksu `RT:`, znaczników `@`/`#`, cyfr i znaków
niealfabetycznych. Daty interpretowano w UTC, a klasę zaangażowania utworzono
przez podział na tercyle.

{dataframe_to_markdown(summary)}

## Zaangażowanie i aktywność

![Rozkład zaangażowania](figures/engagement_distribution.png)

Korelacje Spearmana opisują współwystępowanie cech, a nie efekt przyczynowy.

{dataframe_to_markdown(correlations)}

![Aktywność dzienna](figures/posts_per_day_peaks.png)

Najbardziej aktywne dni trzeba interpretować razem z udziałem repostów i linków:

{dataframe_to_markdown(activity)}

## Modele klasyczne: K-means, NMF i LDA

Wspólna reprezentacja TF-IDF ma maksymalnie 5000 cech, progi `min_df=5` i
`max_df=0.85`, unigramy i bigramy. LDA korzysta z analogicznej macierzy zliczeń.
Sylwetkę liczono na deterministycznej próbie maksymalnie 2000 dokumentów.
Stabilność ARI jest średnią ze wszystkich par pięciu uruchomień z ziarnami
40–44. Spójność UMass obliczono dla dziesięciu najważniejszych terminów.

![Dobór K-means](figures/kmeans_silhouette.png)

Najwyższą sylwetkę w zakresie 4–10 uzyskało `k={best_k}` ({best_k_score:.3f}).
Do porównania metod i interpretacji pozostawiono osiem grup, zgodnie z celem
porównania modeli o tej samej liczbie tematów.

{dataframe_to_markdown(kmeans_range)}

{dataframe_to_markdown(classical)}

NMF osiągnął średnią stabilność ARI {nmf_row['ari_mean']:.3f} i średnią sylwetkę
{nmf_row['silhouette_mean']:.3f}. Niskie sylwetki oznaczają, że wpisy tworzą
miękkie osie interpretacji, a nie jednoznacznie rozdzielone klasy.

### Tematy K-means

{dataframe_to_markdown(kmeans_topics)}

### Tematy NMF

{dataframe_to_markdown(nmf_topics)}

{dataframe_to_markdown(nmf_stats)}

![Zaangażowanie w tematach NMF](figures/nmf_topic_engagement.png)

![Klasy zaangażowania w tematach NMF](figures/nmf_engagement_heatmap.png)

### Tematy LDA

{dataframe_to_markdown(lda_topics)}

## BERTopic i embeddingi

Porównano bazowy `all-MiniLM-L6-v2`, bazowy `BAAI/bge-small-en` oraz wariant
BGE z mniejszym sąsiedztwem UMAP i mniejszym minimalnym klastrem HDBSCAN.
Wszystkie warianty używają tego samego podzbioru dokumentów co modele klasyczne.

![Porównanie BERTopic](figures/bertopic_comparison.png)

{dataframe_to_markdown(bertopic_comparison)}

Najwyższą sylwetkę uzyskał wariant **{best_bertopic['variant']}**
({best_bertopic['silhouette_cosine']:.3f}), tworząc {int(best_bertopic['n_topics'])}
tematów i oznaczając {best_bertopic['outlier_rate']:.1%} dokumentów jako outliery.

Największe tematy finalnego wariantu BGE:

{dataframe_to_markdown(bge_topics)}

## Rzadkie motywy i etykiety semantyczne

Słowniki zdarzeń uzupełniają modele nienadzorowane o motywy zbyt rzadkie, aby
tworzyły osobny temat.

{dataframe_to_markdown(themes)}

{dataframe_to_markdown(theme_episodes)}

![Oś czasu słowników](figures/theme_timeline.png)

Etykiety zdarzeń i sentymentu są wybierane na podstawie podobieństwa embeddingów
do jawnych opisów klas. Nie są ręcznie zweryfikowanymi etykietami prawdy.

{dataframe_to_markdown(semantic_summary)}

Przykłady wykorzystane do kontroli interpretacji pochodzą bezpośrednio z wpisów:

- [rynek, taryfy i stopy procentowe](https://truthsocial.com/@realDonaldTrump/114829408208555940),
- [Wenezuela i Nicolás Maduro](https://truthsocial.com/@realDonaldTrump/115830428767897167),
- [Pam Bondi i Jeffrey Epstein](https://truthsocial.com/@realDonaldTrump/116058518017586892).

## Eksploracyjne mapowanie tematów na ETF-y

Opis każdego tematu porównano semantycznie z opisami piętnastu ETF-ów. Temat
uznano za rynkowy tylko wtedy, gdy najlepsze podobieństwo rynkowe przewyższało
wynik klasy `not_market_related` o co najmniej 0.02. Wynik jest heurystyką
podobieństwa tekstowego, a nie stwierdzeniem ekspozycji ekonomicznej.

{dataframe_to_markdown(market_topics)}

## Badanie zdarzeń

Dla wpisów przypisanych do tematu mapowanego na `{event_ticker}` obliczono średnią
stopę anormalną względem SPY w oknie ±5 sesji. Wielokrotne wpisy z tego samego
dnia, tematu i ETF-u tworzą jedno zdarzenie. Pierwszą ceną wejścia jest sesja
po dacie publikacji, więc przyszłe ceny nie trafiają do cech.

![Badanie zdarzeń](figures/market_event_study.png)

Końcowa skumulowana średnia stopa anormalna w pokazanym oknie wyniosła
{event_final:.2%}. Próbka obejmuje {len(events)} zagregowanych obserwacji użytych
w dalszym eksperymencie predykcyjnym.

## Eksperyment predykcyjny

Etykieta `long` oznacza przyszłą pięciosesyjną stopę anormalną powyżej 2%.
Podział jest chronologiczny: kodery kategorii i skalowanie liczb są dopasowane
wyłącznie do części treningowej. Cechy obejmują embedding tekstu oraz informacje
dostępne w chwili publikacji; przyszłe stopy zwrotu służą wyłącznie jako etykieta.

{dataframe_to_markdown(model_metrics)}

{dataframe_to_markdown(prediction_return_summary)}

![Prawdopodobieństwo modelu i przyszły zwrot](figures/market_prediction_scores.png)

Model musi być porównywany z naiwną bazą. Nawet wynik lepszy od bazy na tym
pojedynczym podziale nie stanowi walidacji strategii inwestycyjnej.

## Ograniczenia

1. Niskie sylwetki pokazują słabe geometryczne rozdzielenie tematów.
2. Nazwy tematów i słowniki są interpretacjami autora.
3. BERTopic ma outliery, a wyniki UMAP/HDBSCAN zależą od parametrów.
4. Modelowanie tematów wykorzystuje cały korpus, więc część finansowa ma charakter
   transdukcyjny, choć nie używa przyszłych zwrotów jako cech.
5. Mapowanie ETF jest semantyczne i nie mierzy faktycznej ekspozycji spółek.
6. Zdarzenia polityczne nakładają się w czasie, a kontrola SPY nie usuwa wszystkich
   wspólnych czynników rynkowych.
7. Dane Yahoo Finance mogą zostać skorygowane po wykonaniu analizy.
8. Jeden chronologiczny podział i mała liczba zdarzeń nie wystarczają do oceny
   stabilności modelu inwestycyjnego.

## Wnioski

Klasyczne modele dają stabilne, szerokie osie tematyczne, podczas gdy BERTopic
wydziela mniejsze rdzenie semantyczne kosztem większej liczby outlierów. Słowniki
pomagają śledzić rzadkie epizody. Część rynkowa pokazuje techniczny sposób budowy
hipotez z treści wpisów, lecz jej wyniki pozostają eksploracyjne i wymagają
niezależnej walidacji przed jakimkolwiek zastosowaniem praktycznym.
"""
    report_path = Path(report_path)
    report_path.write_text(report, encoding="utf-8")


def fingerprint_sentences(sentences: list[str], model_name: str, normalize_embeddings: bool) -> str:
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8"))
    digest.update(str(normalize_embeddings).encode("utf-8"))
    for sentence in sentences:
        digest.update(b"\0")
        digest.update(sentence.encode("utf-8", errors="replace"))
    return digest.hexdigest()


def cache_matches(metadata_path: Path, expected: dict[str, Any], *paths: Path) -> bool:
    if not metadata_path.exists() or not all(path.exists() for path in paths):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return all(metadata.get(key) == value for key, value in expected.items())


def uppercase_ratio(text: str) -> float:
    alpha = [char for char in text if char.isalpha()]
    if not alpha:
        return 0.0
    return sum(char.isupper() for char in alpha) / len(alpha)
