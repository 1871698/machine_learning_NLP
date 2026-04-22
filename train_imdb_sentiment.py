from __future__ import annotations

import argparse
import html
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import ParserError
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


WHITESPACE_RE = re.compile(r"\s+")
HTML_BREAK_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
DEFAULT_OUTPUT_DIR = Path(r"D:\codeX_project")


def normalize_review(text: str) -> str:
    text = html.unescape(str(text))
    text = HTML_BREAK_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip().lower()


def extract_movie_group(review_id: str) -> str:
    return str(review_id).split("_", maxsplit=1)[0]


def load_dataset(path: Path, has_target: bool) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, sep="\t", escapechar="\\")
    except ParserError:
        df = pd.read_csv(path, sep="\t", escapechar="\\", engine="python", on_bad_lines="skip")
    df["review"] = df["review"].map(normalize_review)
    if has_target:
        df["sentiment"] = df["sentiment"].astype(int)
        df["movie_group"] = df["id"].map(extract_movie_group)
    return df


class NBSVMClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, c: float = 1.0, alpha: float = 1.0, max_iter: int = 3_000) -> None:
        self.c = c
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, x, y):
        y_array = np.asarray(y, dtype=int)
        positive = np.asarray(x[y_array == 1].sum(axis=0)).ravel() + self.alpha
        negative = np.asarray(x[y_array == 0].sum(axis=0)).ravel() + self.alpha
        self.log_count_ratio_ = np.log(positive / negative)

        transformed_x = x.multiply(self.log_count_ratio_)
        self.linear_svc_ = LinearSVC(C=self.c, random_state=42, max_iter=self.max_iter)
        self.linear_svc_.fit(transformed_x, y_array)
        self.classes_ = np.array([0, 1], dtype=int)
        return self

    def decision_function(self, x) -> np.ndarray:
        transformed_x = x.multiply(self.log_count_ratio_)
        return np.asarray(self.linear_svc_.decision_function(transformed_x), dtype=float)

    def predict(self, x) -> np.ndarray:
        return self.linear_svc_.predict(x.multiply(self.log_count_ratio_))


def build_word_lr(
    *,
    c: float,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    max_df: float = 0.95,
    max_features: int | None = 120_000,
    binary: bool = False,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_df=max_df,
                    binary=binary,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    max_features=max_features,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    solver="liblinear",
                    max_iter=1_000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_char_lr(
    *,
    c: float = 4.0,
    ngram_range: tuple[int, int] = (3, 5),
    min_df: int = 2,
    max_features: int | None = 200_000,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_df=0.95,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    max_features=max_features,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    solver="liblinear",
                    max_iter=1_000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_word_svc(
    *,
    c: float = 1.0,
    min_df: int = 3,
    max_features: int | None = 160_000,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_df=0.95,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    max_features=max_features,
                ),
            ),
            ("clf", LinearSVC(C=c, random_state=42, max_iter=3_000)),
        ]
    )


def build_word_nbsvm(
    *,
    c: float = 1.0,
    alpha: float = 1.0,
    min_df: int = 2,
    max_features: int | None = 220_000,
    binary: bool = True,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "vectorizer",
                CountVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_df=0.95,
                    binary=binary,
                    strip_accents="unicode",
                    max_features=max_features,
                ),
            ),
            ("clf", NBSVMClassifier(c=c, alpha=alpha, max_iter=3_000)),
        ]
    )


def build_candidates() -> dict[str, Pipeline]:
    return {
        "word_lr_base": build_word_lr(c=4.0, min_df=3, max_features=120_000),
        "word_lr_more_features": build_word_lr(c=6.0, min_df=2, max_features=200_000),
        "word_lr_trigram": build_word_lr(c=5.0, ngram_range=(1, 3), min_df=2, max_features=220_000),
        "word_lr_binary": build_word_lr(c=4.0, min_df=2, max_features=180_000, binary=True),
        "char_lr": build_char_lr(),
        "char_lr_wide": build_char_lr(c=6.0, ngram_range=(3, 6), min_df=2, max_features=260_000),
        "word_linear_svc": build_word_svc(),
        "word_linear_svc_refined": build_word_svc(c=1.5, min_df=2, max_features=220_000),
        "word_nbsvm": build_word_nbsvm(c=1.0, alpha=1.0, min_df=2, max_features=220_000),
        "word_nbsvm_refined": build_word_nbsvm(c=1.5, alpha=0.5, min_df=2, max_features=260_000),
    }


def supports_probability(model: Pipeline) -> bool:
    final_estimator = model.steps[-1][1]
    return hasattr(final_estimator, "predict_proba")


def predict_scores(model: Pipeline, texts: pd.Series) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(texts)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(texts), dtype=float)
    raise TypeError(f"Model {model.__class__.__name__} does not expose scores.")


def to_probability_like(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, -20, 20)
    return 1.0 / (1.0 + np.exp(-clipped))


def round_float(value: float) -> float:
    return round(float(value), 6)


def normalize_weights(raw_weights: list[float] | np.ndarray) -> list[float]:
    weights = np.asarray(raw_weights, dtype=float)
    if np.any(weights <= 0):
        raise ValueError("All model weights must be positive.")
    normalized = weights / weights.sum()
    return [round_float(value) for value in normalized]


def generate_weight_vectors(num_models: int, step: float) -> list[list[float]]:
    if num_models == 1:
        return [[1.0]]

    total_units = round(1.0 / step)
    if not np.isclose(total_units * step, 1.0):
        raise ValueError("--weight-search-step must divide 1.0 exactly, such as 0.1 or 0.05.")
    if total_units < num_models:
        raise ValueError("--weight-search-step is too coarse for the requested combination size.")

    weight_vectors: list[list[float]] = []

    def backtrack(remaining_units: int, remaining_slots: int, prefix: list[int]) -> None:
        if remaining_slots == 1:
            if remaining_units >= 1:
                weight_vectors.append(normalize_weights(prefix + [remaining_units]))
            return

        min_units_for_rest = remaining_slots - 1
        max_current_units = remaining_units - min_units_for_rest
        for current_units in range(1, max_current_units + 1):
            backtrack(remaining_units - current_units, remaining_slots - 1, prefix + [current_units])

    backtrack(total_units, num_models, [])
    return weight_vectors


def combine_scores(score_arrays: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    if not score_arrays:
        raise ValueError("At least one score array is required for fusion.")

    if weights is None:
        weights = [1.0 / len(score_arrays)] * len(score_arrays)
    normalized_weights = np.asarray(normalize_weights(weights), dtype=float)
    stacked = np.vstack(score_arrays)
    return np.average(stacked, axis=0, weights=normalized_weights)


def search_best_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    enable_search: bool,
    threshold_start: float,
    threshold_end: float,
    threshold_step: float,
    fixed_threshold: float | None = None,
) -> dict[str, float]:
    auc = round_float(roc_auc_score(labels, scores))

    if fixed_threshold is not None:
        predictions = (scores >= fixed_threshold).astype(int)
        return {
            "threshold": round_float(fixed_threshold),
            "accuracy": round_float(accuracy_score(labels, predictions)),
            "auc": auc,
        }

    if not enable_search:
        threshold = 0.5
        predictions = (scores >= threshold).astype(int)
        return {
            "threshold": threshold,
            "accuracy": round_float(accuracy_score(labels, predictions)),
            "auc": auc,
        }

    candidate_thresholds = np.arange(threshold_start, threshold_end + threshold_step / 2.0, threshold_step)
    best_result: dict[str, float] | None = None
    for threshold in candidate_thresholds:
        predictions = (scores >= threshold).astype(int)
        result = {
            "threshold": round_float(threshold),
            "accuracy": round_float(accuracy_score(labels, predictions)),
            "auc": auc,
        }
        if best_result is None:
            best_result = result
            continue
        if float(result["accuracy"]) > float(best_result["accuracy"]):
            best_result = result
            continue
        if float(result["accuracy"]) == float(best_result["accuracy"]):
            if abs(float(result["threshold"]) - 0.5) < abs(float(best_result["threshold"]) - 0.5):
                best_result = result

    if best_result is None:
        raise RuntimeError("Threshold search did not evaluate any candidates.")
    return best_result


def evaluate_candidates(
    train_df: pd.DataFrame,
    candidates: dict[str, Pipeline],
    cv_splits: int,
) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    texts = train_df["review"]
    labels = train_df["sentiment"].to_numpy()
    groups = train_df["movie_group"].to_numpy()
    splitter = GroupKFold(n_splits=cv_splits)

    candidate_results: list[dict[str, object]] = []
    oof_probability_like: dict[str, np.ndarray] = {}

    for name, candidate in candidates.items():
        fold_metrics: list[dict[str, float | int]] = []
        oof_scores = np.zeros(len(train_df), dtype=float)

        for fold, (train_idx, valid_idx) in enumerate(splitter.split(texts, labels, groups), start=1):
            model = clone(candidate)
            model.fit(texts.iloc[train_idx], labels[train_idx])

            predictions = model.predict(texts.iloc[valid_idx])
            scores = predict_scores(model, texts.iloc[valid_idx])
            oof_scores[valid_idx] = scores

            fold_metrics.append(
                {
                    "fold": fold,
                    "accuracy": round_float(accuracy_score(labels[valid_idx], predictions)),
                    "auc": round_float(roc_auc_score(labels[valid_idx], scores)),
                    "validation_samples": int(len(valid_idx)),
                }
            )

        accuracies = [float(item["accuracy"]) for item in fold_metrics]
        aucs = [float(item["auc"]) for item in fold_metrics]
        candidate_results.append(
            {
                "name": name,
                "mean_accuracy": round_float(np.mean(accuracies)),
                "std_accuracy": round_float(np.std(accuracies)),
                "mean_auc": round_float(np.mean(aucs)),
                "std_auc": round_float(np.std(aucs)),
                "supports_probability": supports_probability(candidate),
                "folds": fold_metrics,
            }
        )

        if supports_probability(candidate):
            oof_probability_like[name] = oof_scores
        else:
            oof_probability_like[name] = to_probability_like(oof_scores)

    candidate_results.sort(key=lambda item: float(item["mean_auc"]), reverse=True)
    return candidate_results, oof_probability_like


def evaluate_best_combination(
    train_df: pd.DataFrame,
    candidate_results: list[dict[str, object]],
    oof_probability_like: dict[str, np.ndarray],
    max_combination_size: int,
    *,
    enable_weight_search: bool,
    weight_search_step: float,
    enable_threshold_search: bool,
    threshold_search_start: float,
    threshold_search_end: float,
    threshold_search_step: float,
) -> dict[str, object]:
    labels = train_df["sentiment"].to_numpy()
    candidate_names = [str(item["name"]) for item in candidate_results]
    best_result: dict[str, object] | None = None

    for size in range(1, max_combination_size + 1):
        for selected_tuple in combinations(candidate_names, size):
            selected_names = list(selected_tuple)
            weight_candidates = [[1.0]] if size == 1 else (
                generate_weight_vectors(size, weight_search_step)
                if enable_weight_search
                else [normalize_weights([1.0] * size)]
            )

            for weight_vector in weight_candidates:
                combined_scores = combine_scores(
                    [oof_probability_like[name] for name in selected_names],
                    weights=weight_vector,
                )
                threshold_result = search_best_threshold(
                    labels,
                    combined_scores,
                    enable_search=enable_threshold_search,
                    threshold_start=threshold_search_start,
                    threshold_end=threshold_search_end,
                    threshold_step=threshold_search_step,
                )
                result = {
                    "selected_models": selected_names,
                    "selected_model_weights": weight_vector,
                    "decision_threshold": threshold_result["threshold"],
                    "accuracy": threshold_result["accuracy"],
                    "auc": threshold_result["auc"],
                }

                if best_result is None:
                    best_result = result
                    continue

                if float(result["auc"]) > float(best_result["auc"]):
                    best_result = result
                    continue

                if float(result["auc"]) == float(best_result["auc"]):
                    if float(result["accuracy"]) > float(best_result["accuracy"]):
                        best_result = result
                        continue
                    if float(result["accuracy"]) == float(best_result["accuracy"]):
                        if len(selected_names) < len(list(best_result["selected_models"])):
                            best_result = result
                            continue
                        if len(selected_names) == len(list(best_result["selected_models"])):
                            current_distance = sum(abs(weight - (1.0 / len(weight_vector))) for weight in weight_vector)
                            best_distance = sum(
                                abs(weight - (1.0 / len(list(best_result["selected_model_weights"]))))
                                for weight in list(best_result["selected_model_weights"])
                            )
                            if current_distance < best_distance:
                                best_result = result

    if best_result is None:
        raise RuntimeError("No candidate combination was evaluated.")
    return best_result


def average_model_scores(
    train_df: pd.DataFrame,
    target_df: pd.DataFrame,
    candidates: dict[str, Pipeline],
    selected_model_names: list[str],
    selected_model_weights: list[float] | None = None,
) -> np.ndarray:
    score_list: list[np.ndarray] = []
    for name in selected_model_names:
        model = clone(candidates[name])
        model.fit(train_df["review"], train_df["sentiment"])
        scores = predict_scores(model, target_df["review"])
        if not supports_probability(candidates[name]):
            scores = to_probability_like(scores)
        score_list.append(scores)
    return combine_scores(score_list, weights=selected_model_weights)


def build_pseudo_labeled_training_data(
    train_df: pd.DataFrame,
    unlabeled_df: pd.DataFrame,
    candidates: dict[str, Pipeline],
    selected_model_names: list[str],
    selected_model_weights: list[float] | None,
    threshold: float,
    max_per_class: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    unlabeled_scores = average_model_scores(
        train_df,
        unlabeled_df,
        candidates,
        selected_model_names,
        selected_model_weights=selected_model_weights,
    )
    unlabeled_with_scores = unlabeled_df.loc[:, ["id", "review"]].copy()
    unlabeled_with_scores["score"] = unlabeled_scores

    positive_selected = (
        unlabeled_with_scores.loc[unlabeled_with_scores["score"] >= threshold]
        .sort_values("score", ascending=False)
        .head(max_per_class)
        .copy()
    )
    negative_selected = (
        unlabeled_with_scores.loc[unlabeled_with_scores["score"] <= 1.0 - threshold]
        .sort_values("score", ascending=True)
        .head(max_per_class)
        .copy()
    )

    positive_selected["sentiment"] = 1
    negative_selected["sentiment"] = 0
    pseudo_df = pd.concat([positive_selected, negative_selected], ignore_index=True)

    if pseudo_df.empty:
        info = {
            "enabled": True,
            "threshold": threshold,
            "max_per_class": max_per_class,
            "selected_total": 0,
            "selected_positive": 0,
            "selected_negative": 0,
            "selected_models": selected_model_names,
        }
        return train_df.copy(), info

    pseudo_df["movie_group"] = pseudo_df["id"].map(extract_movie_group)
    augmented_train_df = pd.concat(
        [train_df, pseudo_df.loc[:, ["id", "sentiment", "review", "movie_group"]]],
        ignore_index=True,
    )
    info = {
        "enabled": True,
        "threshold": threshold,
        "max_per_class": max_per_class,
        "selected_total": int(len(pseudo_df)),
        "selected_positive": int(len(positive_selected)),
        "selected_negative": int(len(negative_selected)),
        "selected_models": selected_model_names,
        "mean_selected_score": round_float(pseudo_df["score"].mean()),
        "min_positive_score": round_float(positive_selected["score"].min()) if len(positive_selected) else None,
        "max_negative_score": round_float(negative_selected["score"].max()) if len(negative_selected) else None,
    }
    return augmented_train_df, info


def evaluate_fixed_combination_with_pseudo_cv(
    train_df: pd.DataFrame,
    unlabeled_df: pd.DataFrame | None,
    candidates: dict[str, Pipeline],
    selected_model_names: list[str],
    selected_model_weights: list[float],
    decision_threshold: float,
    cv_splits: int,
    pseudo_label_threshold: float,
    max_pseudo_per_class: int,
    disable_pseudo_labeling: bool,
) -> dict[str, object]:
    texts = train_df["review"]
    labels = train_df["sentiment"].to_numpy()
    groups = train_df["movie_group"].to_numpy()
    splitter = GroupKFold(n_splits=cv_splits)

    fold_metrics: list[dict[str, float | int]] = []
    pseudo_counts: list[int] = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(texts, labels, groups), start=1):
        fold_train_df = train_df.iloc[train_idx].copy()
        fold_valid_df = train_df.iloc[valid_idx].copy()

        pseudo_info = {
            "selected_total": 0,
            "selected_positive": 0,
            "selected_negative": 0,
        }
        final_fold_train_df = fold_train_df

        if not disable_pseudo_labeling and unlabeled_df is not None and max_pseudo_per_class > 0:
            final_fold_train_df, pseudo_info = build_pseudo_labeled_training_data(
                train_df=fold_train_df,
                unlabeled_df=unlabeled_df,
                candidates=candidates,
                selected_model_names=selected_model_names,
                selected_model_weights=selected_model_weights,
                threshold=pseudo_label_threshold,
                max_per_class=max_pseudo_per_class,
            )

        valid_scores = average_model_scores(
            train_df=final_fold_train_df,
            target_df=fold_valid_df,
            candidates=candidates,
            selected_model_names=selected_model_names,
            selected_model_weights=selected_model_weights,
        )
        valid_pred = (valid_scores >= decision_threshold).astype(int)
        pseudo_counts.append(int(pseudo_info["selected_total"]))

        fold_metrics.append(
            {
                "fold": fold,
                "accuracy": round_float(accuracy_score(fold_valid_df["sentiment"], valid_pred)),
                "auc": round_float(roc_auc_score(fold_valid_df["sentiment"], valid_scores)),
                "validation_samples": int(len(fold_valid_df)),
                "pseudo_labels_added": int(pseudo_info["selected_total"]),
            }
        )

    accuracies = [float(item["accuracy"]) for item in fold_metrics]
    aucs = [float(item["auc"]) for item in fold_metrics]
    return {
        "selected_models": selected_model_names,
        "selected_model_weights": selected_model_weights,
        "decision_threshold": round_float(decision_threshold),
        "mean_accuracy": round_float(np.mean(accuracies)),
        "std_accuracy": round_float(np.std(accuracies)),
        "mean_auc": round_float(np.mean(aucs)),
        "std_auc": round_float(np.std(aucs)),
        "pseudo_labeling_enabled": not disable_pseudo_labeling,
        "pseudo_label_threshold": pseudo_label_threshold,
        "max_pseudo_per_class": max_pseudo_per_class,
        "mean_pseudo_labels_added": round_float(np.mean(pseudo_counts)),
        "folds": fold_metrics,
    }


def fit_ensemble_and_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    candidates: dict[str, Pipeline],
    selected_model_names: list[str],
    selected_model_weights: list[float] | None,
    decision_threshold: float,
) -> pd.DataFrame:
    ensemble_scores = average_model_scores(
        train_df,
        test_df,
        candidates,
        selected_model_names,
        selected_model_weights=selected_model_weights,
    )
    predictions = (ensemble_scores >= decision_threshold).astype(int)
    return pd.DataFrame({"id": test_df["id"], "sentiment": predictions})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune IMDB sentiment models and generate submission file.")
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path(r"D:\MachineLearning\Word2vec_project\labeledTrainData.tsv"),
        help="Path to labeledTrainData.tsv",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path(r"D:\MachineLearning\Word2vec_project\testData.tsv"),
        help="Path to testData.tsv",
    )
    parser.add_argument(
        "--unlabeled-path",
        type=Path,
        default=Path(r"D:\MachineLearning\Word2vec_project\unlabeledTrainData.tsv"),
        help="Path to unlabeledTrainData.tsv for pseudo-label training.",
    )
    parser.add_argument(
        "--submission-path",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "sampleSubmission.csv",
        help="Output path for the generated sampleSubmission.csv",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "imdb_validation_metrics.json",
        help="Output path for validation metrics json",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Number of GroupKFold splits.",
    )
    parser.add_argument(
        "--top-k-ensemble",
        type=int,
        default=3,
        help="Search all model combinations up to this size and keep the best validation result.",
    )
    parser.add_argument(
        "--pseudo-label-threshold",
        type=float,
        default=0.985,
        help="Keep unlabeled predictions above this positive confidence or below 1-threshold for pseudo labels.",
    )
    parser.add_argument(
        "--max-pseudo-per-class",
        type=int,
        default=4000,
        help="Maximum number of pseudo-labeled samples to add per class.",
    )
    parser.add_argument(
        "--disable-pseudo-labeling",
        action="store_true",
        help="Disable pseudo-label training on unlabeledTrainData.tsv.",
    )
    parser.add_argument(
        "--selected-models",
        nargs="+",
        default=None,
        help="Use the provided model names directly and skip model search.",
    )
    parser.add_argument(
        "--selected-model-weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional weights for --selected-models. If omitted, equal weights are used.",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=None,
        help="Optional classification threshold. If omitted, auto search uses the best threshold or defaults to 0.5.",
    )
    parser.add_argument(
        "--disable-weight-search",
        action="store_true",
        help="Disable weighted fusion search and use equal weights for model combinations.",
    )
    parser.add_argument(
        "--weight-search-step",
        type=float,
        default=0.1,
        help="Discrete step for weight search. Must divide 1.0 exactly, e.g. 0.1 or 0.05.",
    )
    parser.add_argument(
        "--disable-threshold-search",
        action="store_true",
        help="Disable decision-threshold search and use 0.5 unless --decision-threshold is provided.",
    )
    parser.add_argument(
        "--threshold-search-start",
        type=float,
        default=0.4,
        help="Start of threshold search range.",
    )
    parser.add_argument(
        "--threshold-search-end",
        type=float,
        default=0.6,
        help="End of threshold search range.",
    )
    parser.add_argument(
        "--threshold-search-step",
        type=float,
        default=0.01,
        help="Step size for threshold search.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df = load_dataset(args.train_path, has_target=True)
    test_df = load_dataset(args.test_path, has_target=False)
    unlabeled_df = None if args.disable_pseudo_labeling else load_dataset(args.unlabeled_path, has_target=False)

    candidates = build_candidates()
    if args.top_k_ensemble < 1 or args.top_k_ensemble > len(candidates):
        raise ValueError(f"--top-k-ensemble must be between 1 and {len(candidates)}.")
    if not 0.5 < args.pseudo_label_threshold < 1.0:
        raise ValueError("--pseudo-label-threshold must be between 0.5 and 1.0.")
    if args.max_pseudo_per_class < 0:
        raise ValueError("--max-pseudo-per-class must be non-negative.")
    if args.weight_search_step <= 0 or args.weight_search_step > 1:
        raise ValueError("--weight-search-step must be in the interval (0, 1].")
    if not 0 < args.threshold_search_start < 1 or not 0 < args.threshold_search_end < 1:
        raise ValueError("--threshold-search-start and --threshold-search-end must be in the interval (0, 1).")
    if args.threshold_search_start > args.threshold_search_end:
        raise ValueError("--threshold-search-start must be less than or equal to --threshold-search-end.")
    if args.threshold_search_step <= 0:
        raise ValueError("--threshold-search-step must be positive.")
    if args.decision_threshold is not None and not 0 < args.decision_threshold < 1:
        raise ValueError("--decision-threshold must be in the interval (0, 1).")

    fixed_combination_result = None
    if args.selected_models:
        unknown_models = [name for name in args.selected_models if name not in candidates]
        if unknown_models:
            raise ValueError(f"Unknown model names in --selected-models: {unknown_models}")
        if args.selected_model_weights is not None and len(args.selected_model_weights) != len(args.selected_models):
            raise ValueError("--selected-model-weights must have the same length as --selected-models.")
        selected_model_weights = (
            normalize_weights(args.selected_model_weights)
            if args.selected_model_weights is not None
            else normalize_weights([1.0] * len(args.selected_models))
        )
        decision_threshold = round_float(args.decision_threshold if args.decision_threshold is not None else 0.5)
        candidate_results = []
        ensemble_result = {
            "selected_models": list(args.selected_models),
            "selected_model_weights": selected_model_weights,
            "decision_threshold": decision_threshold,
            "accuracy": None,
            "auc": None,
        }
        fixed_combination_result = evaluate_fixed_combination_with_pseudo_cv(
            train_df=train_df,
            unlabeled_df=unlabeled_df,
            candidates=candidates,
            selected_model_names=list(args.selected_models),
            selected_model_weights=selected_model_weights,
            decision_threshold=decision_threshold,
            cv_splits=args.cv_splits,
            pseudo_label_threshold=args.pseudo_label_threshold,
            max_pseudo_per_class=args.max_pseudo_per_class,
            disable_pseudo_labeling=args.disable_pseudo_labeling,
        )
        ensemble_result["accuracy"] = fixed_combination_result["mean_accuracy"]
        ensemble_result["auc"] = fixed_combination_result["mean_auc"]
    else:
        candidate_results, oof_probability_like = evaluate_candidates(train_df, candidates, args.cv_splits)
        ensemble_result = evaluate_best_combination(
            train_df=train_df,
            candidate_results=candidate_results,
            oof_probability_like=oof_probability_like,
            max_combination_size=args.top_k_ensemble,
            enable_weight_search=not args.disable_weight_search,
            weight_search_step=args.weight_search_step,
            enable_threshold_search=not args.disable_threshold_search,
            threshold_search_start=args.threshold_search_start,
            threshold_search_end=args.threshold_search_end,
            threshold_search_step=args.threshold_search_step,
        )
    final_train_df = train_df
    pseudo_labeling: dict[str, object] = {
        "enabled": False,
        "threshold": args.pseudo_label_threshold,
        "max_per_class": args.max_pseudo_per_class,
        "selected_total": 0,
    }
    if unlabeled_df is not None and args.max_pseudo_per_class > 0:
        final_train_df, pseudo_labeling = build_pseudo_labeled_training_data(
            train_df=train_df,
            unlabeled_df=unlabeled_df,
            candidates=candidates,
            selected_model_names=list(ensemble_result["selected_models"]),
            selected_model_weights=list(ensemble_result["selected_model_weights"]),
            threshold=args.pseudo_label_threshold,
            max_per_class=args.max_pseudo_per_class,
        )
    submission = fit_ensemble_and_predict(
        train_df=final_train_df,
        test_df=test_df,
        candidates=candidates,
        selected_model_names=list(ensemble_result["selected_models"]),
        selected_model_weights=list(ensemble_result["selected_model_weights"]),
        decision_threshold=float(ensemble_result["decision_threshold"]),
    )

    metrics = {
        "validation_scheme": f"GroupKFold({args.cv_splits}) grouped by id prefix before underscore",
        "search_configuration": {
            "weight_search_enabled": not args.disable_weight_search,
            "weight_search_step": args.weight_search_step,
            "threshold_search_enabled": not args.disable_threshold_search,
            "threshold_search_start": args.threshold_search_start,
            "threshold_search_end": args.threshold_search_end,
            "threshold_search_step": args.threshold_search_step,
        },
        "train_samples": int(len(train_df)),
        "final_training_samples": int(len(final_train_df)),
        "test_samples": int(len(test_df)),
        "candidate_results": candidate_results,
        "ensemble_result": ensemble_result,
        "fixed_combination_result": fixed_combination_result,
        "pseudo_labeling": pseudo_labeling,
    }

    args.submission_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.submission_path, index=False)

    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "submission_path": str(args.submission_path),
                "metrics_path": str(args.metrics_path),
                "best_single_model": candidate_results[0]["name"] if candidate_results else None,
                "best_single_auc": candidate_results[0]["mean_auc"] if candidate_results else None,
                "ensemble_auc": ensemble_result["auc"],
                "ensemble_accuracy": ensemble_result["accuracy"],
                "selected_models": ensemble_result["selected_models"],
                "selected_model_weights": ensemble_result["selected_model_weights"],
                "decision_threshold": ensemble_result["decision_threshold"],
                "final_training_samples": len(final_train_df),
                "pseudo_labels_added": pseudo_labeling["selected_total"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
