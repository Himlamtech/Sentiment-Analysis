from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from typing import Any
from urllib.request import urlopen

import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

DATA_ROOT = "https://raw.githubusercontent.com/swaggy66/M-ABSA/main/data"
SOURCE_DOMAIN = "restaurant"
TARGET_DOMAINS = ("hotel", "food")
LANGUAGE = "en"
SEPARATOR = "####"
LABEL_ORDER = ("negative", "neutral", "positive", "conflict")
PSEUDO_LABEL_THRESHOLD = 0.84
MAX_PSEUDO_LABELS = 400
WINDOW_RADIUS = 4
RANDOM_STATE = 7


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for the sentiment analysis benchmark."""

    source_domain: str = SOURCE_DOMAIN
    target_domains: tuple[str, ...] = TARGET_DOMAINS
    language: str = LANGUAGE
    pseudo_label_threshold: float = PSEUDO_LABEL_THRESHOLD
    max_pseudo_labels: int = MAX_PSEUDO_LABELS


def download_split(domain: str, split: str, language: str = LANGUAGE) -> list[str]:
    """Download a raw split file from the official M-ABSA repository."""

    url = f"{DATA_ROOT}/{domain}/{language}/{split}.txt"
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8").strip().splitlines()


def parse_annotation_block(block: str) -> list[tuple[str, str, str]]:
    """Parse a raw annotation block into triplets.

    The public M-ABSA data uses single-quoted Python-style lists and includes
    aspect terms such as ``Water's Edge`` that break ``ast.literal_eval``.
    This parser anchors on the right-most two quoted fields, which are stable
    because category and sentiment do not contain apostrophes.
    """

    cleaned = block.strip()
    if cleaned == "[]":
        return []

    inner = cleaned.removeprefix("[").removesuffix("]")
    chunks = re.split(r"\],\s*\[", inner)
    triplets: list[tuple[str, str, str]] = []

    for chunk in chunks:
        normalized = chunk.strip().lstrip("[").rstrip("]")
        match = re.match(
            r"""^\s*(["'])(?P<aspect>.*)\1\s*,\s*'(?P<category>[^']+)'\s*,\s*'(?P<sentiment>[^']+)'\s*$""",
            normalized,
        )
        if match is None:
            message = f"Unable to parse annotation chunk: {chunk}"
            raise ValueError(message)
        aspect = match.group("aspect").strip()
        category = match.group("category").strip()
        sentiment = match.group("sentiment").strip()
        triplets.append((aspect, category, sentiment))

    return triplets


def build_prompt_text(domain: str, sentence: str, aspect: str, category: str) -> str:
    """Create a structured input string for aspect-aware classification."""

    return (
        f"domain={domain} [CATEGORY] {category} [ASPECT] {aspect} "
        f"[SENTENCE] {sentence}"
    )


def normalize_text(text: str) -> str:
    """Normalize whitespace for vectorization."""

    return re.sub(r"\s+", " ", text).strip()


def find_aspect_window(sentence: str, aspect: str, radius: int = WINDOW_RADIUS) -> str:
    """Extract a small context window centered on the aspect term when possible."""

    sentence_tokens = sentence.split()
    aspect_tokens = aspect.split()
    if aspect == "NULL" or not aspect_tokens:
        return sentence

    lowered_sentence = [token.lower() for token in sentence_tokens]
    lowered_aspect = [token.lower() for token in aspect_tokens]
    span_length = len(lowered_aspect)

    for start_index in range(len(lowered_sentence) - span_length + 1):
        if lowered_sentence[start_index : start_index + span_length] == lowered_aspect:
            left = max(0, start_index - radius)
            right = min(len(sentence_tokens), start_index + span_length + radius)
            return " ".join(sentence_tokens[left:right])

    return sentence


def flatten_examples(
    raw_lines: list[str],
    *,
    domain: str,
    split: str,
    language: str,
) -> pd.DataFrame:
    """Convert sentence-level triplets into one row per aspect-sentiment pair."""

    records: list[dict[str, Any]] = []
    for line in raw_lines:
        sentence, annotation_block = line.split(SEPARATOR, maxsplit=1)
        sentence = normalize_text(sentence)
        for aspect, category, sentiment in parse_annotation_block(annotation_block):
            aspect_clean = normalize_text(aspect)
            category_clean = normalize_text(category)
            records.append(
                {
                    "sentence": sentence,
                    "aspect": aspect_clean,
                    "category": category_clean,
                    "sentiment": sentiment,
                    "domain": domain,
                    "split": split,
                    "language": language,
                    "prompt_text": build_prompt_text(
                        domain=domain,
                        sentence=sentence,
                        aspect=aspect_clean,
                        category=category_clean,
                    ),
                    "local_text": find_aspect_window(sentence=sentence, aspect=aspect_clean),
                    "category_text": category_clean.replace(" ", "_"),
                    "aspect_text": aspect_clean if aspect_clean != "NULL" else "implicit_aspect",
                    "aspect_is_implicit": int(aspect_clean == "NULL"),
                    "sentence_length": len(sentence.split()),
                    "local_length": len(find_aspect_window(sentence, aspect_clean).split()),
                }
            )

    return pd.DataFrame.from_records(records)


def load_domain_dataframe(domain: str, language: str = LANGUAGE) -> pd.DataFrame:
    """Load and flatten all splits for a domain."""

    frames = [
        flatten_examples(download_split(domain=domain, split=split, language=language), domain=domain, split=split, language=language)
        for split in ("train", "dev", "test")
    ]
    return pd.concat(frames, ignore_index=True)


def split_domain_dataframe(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, dev, and test frames."""

    train_frame = dataframe[dataframe["split"] == "train"].reset_index(drop=True)
    dev_frame = dataframe[dataframe["split"] == "dev"].reset_index(drop=True)
    test_frame = dataframe[dataframe["split"] == "test"].reset_index(drop=True)
    return train_frame, dev_frame, test_frame


def build_global_logreg_pipeline() -> Pipeline:
    """TF-IDF + Logistic Regression baseline."""

    features = ColumnTransformer(
        transformers=[
            (
                "prompt_word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                "prompt_text",
            ),
        ],
        remainder="drop",
    )
    classifier = LogisticRegression(
        max_iter=2_000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def build_char_svm_pipeline() -> Pipeline:
    """Word + character TF-IDF baseline with a large-margin classifier."""

    features = ColumnTransformer(
        transformers=[
            (
                "prompt_word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                "prompt_text",
            ),
            (
                "prompt_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
                "prompt_text",
            ),
        ],
        remainder="drop",
    )
    classifier = LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)
    return Pipeline([("features", features), ("classifier", classifier)])


def build_structured_hybrid_pipeline() -> Pipeline:
    """Structured feature pipeline inspired by reasoning-first ABSA work."""

    features = ColumnTransformer(
        transformers=[
            (
                "prompt_word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                "prompt_text",
            ),
            (
                "prompt_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
                "prompt_text",
            ),
            (
                "local_word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                "local_text",
            ),
            (
                "aspect_word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
                "aspect_text",
            ),
            (
                "category_word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
                "category_text",
            ),
        ],
        remainder="drop",
    )
    classifier = LogisticRegression(
        max_iter=2_500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def fit_model(model: Pipeline, train_frame: pd.DataFrame) -> Pipeline:
    """Fit a model on the flattened aspect-sentiment dataframe."""

    fitted = clone(model)
    fitted.fit(train_frame, train_frame["sentiment"])
    return fitted


def _predict_confidences(model: Pipeline, frame: pd.DataFrame) -> tuple[list[str], list[float]]:
    """Return predictions and confidence scores."""

    classifier: ClassifierMixin = model.named_steps["classifier"]
    predicted = model.predict(frame).tolist()

    if hasattr(classifier, "predict_proba"):
        probabilities = model.predict_proba(frame)
        confidences = probabilities.max(axis=1).tolist()
        return predicted, confidences

    if hasattr(classifier, "decision_function"):
        margins = model.decision_function(frame)
        if getattr(margins, "ndim", 1) == 1:
            confidences = [1.0 / (1.0 + math.exp(-abs(float(value)))) for value in margins]
            return predicted, confidences

        confidences = []
        for row in margins:
            top_margin = float(sorted(row)[-1])
            confidences.append(1.0 / (1.0 + math.exp(-top_margin)))
        return predicted, confidences

    return predicted, [0.0] * len(predicted)


def pseudo_label_target_domain(
    model: Pipeline,
    source_frame: pd.DataFrame,
    unlabeled_frame: pd.DataFrame,
    *,
    threshold: float,
    max_examples: int,
) -> tuple[pd.DataFrame, int]:
    """Create a pseudo-labeled training set using high-confidence target examples."""

    pseudo_pool = unlabeled_frame.copy()
    predictions, confidences = _predict_confidences(model=model, frame=pseudo_pool)
    pseudo_pool["predicted_sentiment"] = predictions
    pseudo_pool["confidence"] = confidences

    selected = (
        pseudo_pool[pseudo_pool["confidence"] >= threshold]
        .sort_values("confidence", ascending=False)
        .head(max_examples)
        .copy()
    )
    selected["sentiment"] = selected["predicted_sentiment"]

    combined = pd.concat(
        [source_frame, selected[source_frame.columns]],
        ignore_index=True,
    )
    return combined, int(len(selected))


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict[str, Any]:
    """Compute the classification metrics used in the report."""

    labels = [label for label in LABEL_ORDER if label in set(y_true) | set(y_pred)]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def run_single_evaluation(
    model_name: str,
    model: Pipeline,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    *,
    train_domain: str,
    test_domain: str,
    pseudo_labels_used: int = 0,
) -> dict[str, Any]:
    """Fit a model and evaluate it on a target test set."""

    fitted = fit_model(model=model, train_frame=train_frame)
    predictions = pd.Series(fitted.predict(test_frame), index=test_frame.index)
    metrics = evaluate_predictions(test_frame["sentiment"], predictions)
    metrics.update(
        {
            "model": model_name,
            "train_domain": train_domain,
            "test_domain": test_domain,
            "train_examples": int(len(train_frame)),
            "test_examples": int(len(test_frame)),
            "pseudo_labels_used": pseudo_labels_used,
        }
    )
    return metrics


def evaluate_domain_transfer(config: ExperimentConfig) -> dict[str, Any]:
    """Run all experiments and return structured results."""

    source_df = load_domain_dataframe(domain=config.source_domain, language=config.language)
    source_train, source_dev, source_test = split_domain_dataframe(source_df)
    source_train_all = pd.concat([source_train, source_dev], ignore_index=True)

    target_frames = {
        domain: split_domain_dataframe(load_domain_dataframe(domain=domain, language=config.language))
        for domain in config.target_domains
    }

    base_models: dict[str, Pipeline] = {
        "tfidf_logreg": build_global_logreg_pipeline(),
        "tfidf_char_svm": build_char_svm_pipeline(),
        "structured_hybrid": build_structured_hybrid_pipeline(),
    }

    results: list[dict[str, Any]] = []
    for model_name, model in base_models.items():
        results.append(
            run_single_evaluation(
                model_name=model_name,
                model=model,
                train_frame=source_train_all,
                test_frame=source_test,
                train_domain=config.source_domain,
                test_domain=config.source_domain,
            )
        )

        for target_domain, (_, _, target_test) in target_frames.items():
            results.append(
                run_single_evaluation(
                    model_name=model_name,
                    model=model,
                    train_frame=source_train_all,
                    test_frame=target_test,
                    train_domain=config.source_domain,
                    test_domain=target_domain,
                )
            )

    structured_base = fit_model(build_structured_hybrid_pipeline(), source_train_all)
    for target_domain, (target_train, _, target_test) in target_frames.items():
        adapted_train, pseudo_count = pseudo_label_target_domain(
            model=structured_base,
            source_frame=source_train_all,
            unlabeled_frame=target_train,
            threshold=config.pseudo_label_threshold,
            max_examples=config.max_pseudo_labels,
        )
        results.append(
            run_single_evaluation(
                model_name="structured_hybrid_self_training",
                model=build_structured_hybrid_pipeline(),
                train_frame=adapted_train,
                test_frame=target_test,
                train_domain=f"{config.source_domain}+pseudo_{target_domain}",
                test_domain=target_domain,
                pseudo_labels_used=pseudo_count,
            )
        )

    return {
        "config": {
            "source_domain": config.source_domain,
            "target_domains": list(config.target_domains),
            "language": config.language,
            "pseudo_label_threshold": config.pseudo_label_threshold,
            "max_pseudo_labels": config.max_pseudo_labels,
        },
        "dataset_summary": build_dataset_summary(source_df, target_frames),
        "results": results,
    }


def build_dataset_summary(
    source_df: pd.DataFrame,
    target_frames: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
) -> dict[str, Any]:
    """Aggregate dataset statistics for the report and notebooks."""

    summary: dict[str, Any] = {
        "source_domain": summarize_dataframe(source_df),
        "target_domains": {},
    }
    for domain, frames in target_frames.items():
        summary["target_domains"][domain] = summarize_dataframe(pd.concat(frames, ignore_index=True))
    return summary


def summarize_dataframe(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Summarize a flattened ABSA dataframe."""

    return {
        "aspect_examples": int(len(dataframe)),
        "unique_sentences": int(dataframe["sentence"].nunique()),
        "sentiment_distribution": dataframe["sentiment"].value_counts().to_dict(),
        "average_sentence_length": round(float(dataframe["sentence_length"].mean()), 2),
        "average_local_length": round(float(dataframe["local_length"].mean()), 2),
        "implicit_aspect_ratio": round(float(dataframe["aspect_is_implicit"].mean()), 4),
    }


def build_results_table(results_payload: dict[str, Any]) -> pd.DataFrame:
    """Create a compact results table."""

    rows = []
    for item in results_payload["results"]:
        rows.append(
            {
                "model": item["model"],
                "test_domain": item["test_domain"],
                "accuracy": round(item["accuracy"] * 100, 2),
                "macro_f1": round(item["macro_f1"] * 100, 2),
                "weighted_f1": round(item["weighted_f1"] * 100, 2),
                "pseudo_labels_used": item["pseudo_labels_used"],
            }
        )
    return pd.DataFrame(rows).sort_values(["test_domain", "macro_f1"], ascending=[True, False])


def print_report(results_payload: dict[str, Any]) -> None:
    """Print dataset statistics and model results."""

    print("=== DATASET SUMMARY ===")
    print(json.dumps(results_payload["dataset_summary"], indent=2))
    print()
    print("=== RESULTS TABLE ===")
    print(build_results_table(results_payload).to_string(index=False))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Run the M-ABSA sentiment benchmark.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the full results payload as JSON after the human-readable report.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=PSEUDO_LABEL_THRESHOLD,
        help="Confidence threshold for pseudo-label selection.",
    )
    parser.add_argument(
        "--max-pseudo-labels",
        type=int,
        default=MAX_PSEUDO_LABELS,
        help="Maximum number of pseudo-labeled target examples per domain.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the benchmark runner."""

    args = parse_args()
    config = ExperimentConfig(
        pseudo_label_threshold=args.threshold,
        max_pseudo_labels=args.max_pseudo_labels,
    )
    results_payload = evaluate_domain_transfer(config=config)
    print_report(results_payload)
    if args.json:
        print()
        print("=== JSON PAYLOAD ===")
        print(json.dumps(results_payload, indent=2))


if __name__ == "__main__":
    main()
