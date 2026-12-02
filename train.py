"""So sánh mô hình bằng CV và xuất mô hình được chọn."""

from pathlib import Path
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from baseline import fit_baseline, predict_baseline
from mushroom_data import DATA_DIR, FEATURES, ROOT, SEED, clean_data, load_dataset, stratified_split


MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
EVALUATION_PATH = MODELS_DIR / "evaluation.json"
N_FOLDS = 5


def count_false_edible(y_true, prediction) -> int:
    actual = np.asarray(y_true)
    predicted = np.asarray(prediction)
    return int(((actual == 0) & (predicted == 1)).sum())


def classification_metrics(y_true, prediction) -> dict:
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y_true, prediction, labels=[0, 1]).ravel())
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy_score(y_true, prediction),
        "fpr": fp / (tn + fp),
        "recall_p": tn / (tn + fp),
        "precision_e": tp / (tp + fp) if tp + fp else 0.0,
        "recall_e": tp / (tp + fn),
        "f1_e": f1_score(y_true, prediction, pos_label=1, zero_division=0),
    }


def cv_rank(results, index):
    """Ưu tiên ít FP, rồi recall nhóm e và Accuracy cao hơn."""
    return (
        -results["mean_test_fp"][index],
        -results["mean_test_recall_e"][index],
        -results["mean_test_accuracy"][index],
        index,
    )


def choose_model(results):
    return min(range(len(results["params"])), key=lambda index: cv_rank(results, index))


def tune_models(x_train, y_train):
    estimator = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ("classifier", DecisionTreeClassifier(random_state=SEED)),
    ])
    grid = [
        {
            "classifier": [DecisionTreeClassifier(random_state=SEED)],
            "classifier__max_depth": [4, 6, 8, 12, None],
            "classifier__min_samples_leaf": [1, 2],
        },
        {
            "classifier": [RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)],
            "classifier__max_depth": [8, 12, None],
            "classifier__min_samples_leaf": [1, 2],
        },
        {
            "classifier": [LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED)],
            "classifier__C": [0.1, 1.0, 10.0],
        },
    ]
    search = GridSearchCV(
        estimator=estimator,
        param_grid=grid,
        scoring={
            "fp": make_scorer(count_false_edible, greater_is_better=False),
            "recall_e": make_scorer(recall_score, pos_label=1, zero_division=0),
            "accuracy": "accuracy",
        },
        refit=choose_model,
        cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED),
        error_score="raise",
        n_jobs=1,
    )
    return search.fit(x_train, y_train)


def summarize_search(search) -> list[dict]:
    results = search.cv_results_
    candidates = []
    for index in sorted(range(len(results["params"])), key=lambda index: cv_rank(results, index)):
        params = results["params"][index]
        candidates.append({
            "model": type(params["classifier"]).__name__,
            "params": {
                key.removeprefix("classifier__"): value
                for key, value in params.items() if key.startswith("classifier__")
            },
            "cv_fp_total": round(-float(results["mean_test_fp"][index]) * N_FOLDS),
            "cv_recall_e": float(results["mean_test_recall_e"][index]),
            "cv_accuracy": float(results["mean_test_accuracy"][index]),
        })
    return candidates


def evaluate_search(search, x_train, x_test, y_train, y_test) -> dict:
    candidates = summarize_search(search)
    baseline = fit_baseline(x_train, y_train)
    best = candidates[0]
    return {
        "seed": SEED,
        "validation_folds": N_FOLDS,
        "train_size": len(y_train),
        "test_size": len(y_test),
        "selected_model": best["model"],
        "selected_params": best["params"],
        "candidates_cv": candidates,
        "baseline_test": classification_metrics(y_test, predict_baseline(baseline, x_test)),
        "selected_test": classification_metrics(y_test, search.predict(x_test)),
    }


def write_json(value, path: Path) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_artifacts(search, x_train, x_test, evaluation, raw):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": search.best_estimator_,
        "model_name": evaluation["selected_model"],
        "features": tuple(x_train.columns),
        "categories": {
            column: tuple(sorted(x_train[column].unique())) for column in x_train
        },
        "test_indices": [int(index) for index in x_test.index],
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    write_json(evaluation, EVALUATION_PATH)

    example = {column: raw.loc[x_test.index[0], column] for column in FEATURES}
    write_json(example, DATA_DIR / "example_input.json")


def main():
    raw = load_dataset()
    x_train, x_test, y_train, y_test = stratified_split(*clean_data(raw))
    search = tune_models(x_train, y_train)
    result = evaluate_search(search, x_train, x_test, y_train, y_test)
    save_artifacts(search, x_train, x_test, result, raw)
    print(f"Mô hình được chọn qua CV: {result['selected_model']} {result['selected_params']}")
    for name, metrics in (("Baseline", result["baseline_test"]), ("Mô hình chọn", result["selected_test"])):
        print(f"{name}: Accuracy = {metrics['accuracy']:.2%}, FP = {metrics['fp']}, FN = {metrics['fn']}")


if __name__ == "__main__":
    main()
