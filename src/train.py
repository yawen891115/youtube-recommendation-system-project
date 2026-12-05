"""Chronological training: like classifier, pre-watch ranker, reports and serving artifacts.

Data: 100,000 real Kuaishou plays from KuaiRand-Pure (see data/README.md).
1. Post-watch like classifier: LR, RF, GB and LightGBM (+ Optuna), compared by validation AUC.
2. Pre-watch video ranker: candidate lists, NDCG@10 benchmark, LightGBM LambdaRank (+ Optuna),
   paired bootstrap test against the best baseline.
Both use the same chronological 64K / 16K / 20K split and the same point-in-time features.
"""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data_validation import chronological_split, describe_data, load_data
from .feature_engineering import FeatureEngineer
from .reports import generate_ranking_report, generate_reports
from .train_ranker import FINAL_MODEL, log_ranking_runs, run_ranking_benchmark

logger = logging.getLogger(__name__)
CLASSIFIER_EXPERIMENT = "like-classifier"


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_model(model, X, y):
    probabilities = np.clip(model.predict_proba(X)[:, 1], 0, 1)
    predictions = probabilities >= 0.5
    return {
        "auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "brier_score": float(brier_score_loss(y, probabilities)),
    }


def fit_lightgbm(model, X_train, y_train, X_validation, y_validation):
    return model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(25, first_metric_only=True, verbose=False)],
    )


def data_diagnostics(dataset, splits):
    """What structure can a pre-watch ranker exploit? Training split unless noted."""
    train, test = splits["train"], splits["test"]
    plays = train.video_id.value_counts()
    top = max(1, int(len(plays) * 0.01))
    half = len(train) // 2
    early, late = (
        train.iloc[:half].video_id.value_counts(),
        train.iloc[half:].video_id.value_counts(),
    )
    both = pd.concat([early, late], axis=1).fillna(0)
    creators = train.merge(dataset.videos[["video_id", "creator_id", "category"]], on="video_id")
    repeat_creator = creators.duplicated(["user_id", "creator_id"]).mean()
    per_user = creators.groupby("user_id").category.agg(lambda s: s.value_counts().iloc[0] / len(s))
    active = creators.groupby("user_id").size() >= 5
    return {
        "top_1pct_videos_share_of_plays": float(plays.iloc[:top].sum() / plays.sum()),
        "popularity_rank_correlation_first_vs_second_half": float(
            both.corr(method="spearman").iloc[0, 1]
        ),
        "plays_repeating_a_creator_already_played": float(repeat_creator),
        "mean_top_category_share_users_with_5_plays": float(per_user[active].mean()),
        "test_users_seen_in_training": float(test.user_id.isin(train.user_id).mean()),
        "test_videos_seen_in_training": float(test.video_id.isin(train.video_id).mean()),
    }


# ----------------------------------------------------------------- data and features
def prepare_splits(data_dir, sample_size):
    """Load and validate the data, then split it chronologically."""
    dataset = load_data(data_dir)
    statistics = describe_data(dataset)
    frame = dataset.interactions
    if sample_size is not None:
        frame = frame.iloc[:sample_size].copy()
    splits = chronological_split(frame)
    statistics["signal"] = data_diagnostics(dataset, splits)
    return dataset, frame, splits, statistics


def build_features(dataset, frame, splits, seed):
    """Fit the point-in-time feature pipeline on training plays and transform every split."""
    logger.info("Fitting point-in-time features on %d training events", len(splits["train"]))
    # Features read the whole play log up to each request; learned inputs use training plays only.
    engineer = FeatureEngineer(seed=seed).fit(
        splits["train"], dataset.users, dataset.videos, history=frame
    )
    features = {name: engineer.transform(part) for name, part in splits.items()}
    labels = {name: part.liked.to_numpy(int) for name, part in splits.items()}
    return engineer, features, labels


# ------------------------------------------------------------- part 1: like classifier
@dataclass
class ClassifierOutcome:
    best_name: str
    best: object
    validation: dict  # metrics of every candidate on the validation split
    test: dict  # metrics of the selected model on the test split
    runs: list  # MLflow run summaries
    study: optuna.Study


def lightgbm_classifier(seed, **params):
    return lgb.LGBMClassifier(
        n_estimators=400, is_unbalance=True, n_jobs=2, random_state=seed, verbosity=-1, **params
    )


def baseline_classifiers(seed):
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=400, solver="lbfgs", random_state=seed
            ),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=80,
            max_depth=14,
            min_samples_leaf=8,
            class_weight="balanced",
            n_jobs=2,
            random_state=seed,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=80, max_depth=2, subsample=0.6, max_features="sqrt", random_state=seed
        ),
        "lightgbm": lightgbm_classifier(seed, learning_rate=0.04, num_leaves=31),
    }


def tune_lightgbm(X, y, V, vy, seed, trials):
    """Optuna search over LightGBM parameters, scored by validation AUC."""

    def objective(trial):
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
        }
        model = fit_lightgbm(lightgbm_classifier(seed, **params), X, y, V, vy)
        trial.set_user_attr("best_iteration", int(model.best_iteration_))
        return roc_auc_score(vy, model.predict_proba(V)[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study


def log_validation_run(name, params, metrics):
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({f"validation_{key}": value for key, value in metrics.items()})
    return {"run_id": run.info.run_id, "model": name, "validation": metrics}


def train_like_classifiers(features, labels, seed, trials):
    """Fit the four classifiers, tune LightGBM, and pick the best by validation AUC."""
    X, V, T = features["train"], features["validation"], features["test"]
    y, vy, ty = labels["train"], labels["validation"], labels["test"]
    models = baseline_classifiers(seed)
    validation, runs = {}, []
    for name, model in models.items():
        start = time.perf_counter()
        logger.info("Training %s", name)
        if name == "lightgbm":
            fit_lightgbm(model, X, y, V, vy)
        else:
            model.fit(X, y)
        metrics = evaluate_model(model, V, vy)
        metrics["training_seconds"] = time.perf_counter() - start
        validation[name] = metrics
        params = {
            "model": name,
            "seed": seed,
            "train_samples": len(X),
            "validation_samples": len(V),
            "feature_count": X.shape[1],
        }
        runs.append(log_validation_run(name, params, metrics))

    study = tune_lightgbm(X, y, V, vy, seed, trials)
    tuned = fit_lightgbm(lightgbm_classifier(seed, **study.best_params), X, y, V, vy)
    models["lightgbm_optuna"] = tuned
    validation["lightgbm_optuna"] = evaluate_model(tuned, V, vy)
    tuned_run = log_validation_run(
        "lightgbm_optuna", study.best_params, validation["lightgbm_optuna"]
    )
    runs.append(tuned_run | {"params": study.best_params})

    best_name = max(validation, key=lambda name: validation[name]["auc"])
    best = models[best_name]
    return ClassifierOutcome(best_name, best, validation, evaluate_model(best, T, ty), runs, study)


def log_held_out_run(outcome):
    with mlflow.start_run(run_name="held_out_evaluation") as run:
        mlflow.log_param("selected_model", outcome.best_name)
        mlflow.log_metrics({f"test_{key}": value for key, value in outcome.test.items()})
    return {"run_id": run.info.run_id, "model": outcome.best_name, "test": outcome.test}


def classifier_importance(model, columns):
    if hasattr(model, "named_steps"):
        weights = model.named_steps["logisticregression"].coef_[0]
    else:
        weights = model.feature_importances_
    rows = [
        {"feature": feature, "importance": float(abs(weight))}
        for feature, weight in zip(columns, weights)
    ]
    return sorted(rows, key=lambda row: -row["importance"])


# ---------------------------------------------------------------- artifacts and results
def ranking_benchmark_table(ranking):
    return [
        {
            "model": name,
            "family": entry["family"],
            "description": entry["description"],
            "validation_ndcg@10": entry["validation"]["ndcg@10"],
            "test_ndcg@10": entry["test"]["ndcg@10"],
            "test_ndcg@10_low": entry["test_ci"]["ndcg@10"]["low"],
            "test_ndcg@10_high": entry["test_ci"]["ndcg@10"]["high"],
            "test_hr@10": entry["test"]["hr@10"],
        }
        for name, entry in ranking["models"].items()
    ]


def save_models(outcome, ranker, root):
    """Write the selected classifier and the ranker; returns the classifier's path."""
    model_file = root / f"best_model_{outcome.best_name}.pkl"
    joblib.dump(outcome.best, model_file, compress=3)
    joblib.dump(ranker, root / "ranking_model.pkl", compress=3)
    return model_file


def build_metadata(outcome, ranking, ranking_columns, engineer, columns, root, model_file):
    """What the API needs to load, verify and describe the models."""
    final = ranking["models"][FINAL_MODEL]
    best_baseline = ranking["best_baseline"]
    version_bytes = b"".join(
        path.read_bytes()
        for path in (model_file, root / "ranking_model.pkl", root / "feature_engineer.joblib")
    )
    checksums = {path.name: file_sha256(path) for path in root.glob("*.pkl")}
    checksums["feature_engineer.joblib"] = file_sha256(root / "feature_engineer.joblib")
    return {
        "model_version": hashlib.sha256(version_bytes).hexdigest()[:12],
        "model_file": model_file.name,
        "model_name": outcome.best_name,
        "feature_columns": list(columns),
        "ranking_feature_columns": ranking_columns,
        "ranking_model": {
            "name": FINAL_MODEL,
            "type": "lightgbm.LGBMRanker (objective=lambdarank)",
            "params": final["params"],
            "test_metrics": final["test"],
            "test_ci": final["test_ci"],
            "validation_metrics": final["validation"],
            "best_baseline": best_baseline,
            "best_baseline_test_metrics": ranking["models"][best_baseline]["test"],
            "significance_vs_best_baseline": ranking["significance_vs_best_baseline"],
            "protocol": ranking["protocol"],
        },
        "ranking_benchmark": ranking_benchmark_table(ranking),
        "ranking_ablations": ranking["ablations"],
        "ranking_feature_importance": ranking["feature_importance"][:40],
        "ranking_feature_group_importance": ranking["feature_group_importance"],
        "training_cutoff": engineer.training_cutoff.isoformat(),
        "embedding_cutoff": engineer.embedding_cutoff.isoformat(),
        "feature_importance": classifier_importance(outcome.best, columns),
        "validation_metrics": outcome.validation[outcome.best_name],
        "test_metrics": outcome.test,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scikit-learn", "lightgbm", "joblib"]
        },
        "artifact_sha256": checksums,
    }


def build_result(outcome, ranking, statistics, splits, n_features, trials, seed, data_dir):
    """Headline numbers written to reports/training_results.json."""
    final = ranking["models"][FINAL_MODEL]
    best_baseline = ranking["best_baseline"]
    return {
        "seed": seed,
        "data": statistics,
        "split": {
            name: {
                "rows": len(part),
                "positive_rate": float(part.liked.mean()),
                "start": part.timestamp.min().isoformat(),
                "end": part.timestamp.max().isoformat(),
            }
            for name, part in splits.items()
        },
        "features": n_features,
        "validation_models": outcome.validation,
        "selected_model": outcome.best_name,
        "test": outcome.test,
        "ranking_test": {
            "model": FINAL_MODEL,
            "ndcg@10": final["test"]["ndcg@10"],
            "hr@10": final["test"]["hr@10"],
            "best_baseline": best_baseline,
            "best_baseline_ndcg@10": ranking["models"][best_baseline]["test"]["ndcg@10"],
            "paired_bootstrap_p_value": ranking["significance_vs_best_baseline"]["p_value"],
        },
        "optuna": {
            "trials": trials,
            "best_params": outcome.study.best_params,
            "best_validation_auc": outcome.study.best_value,
        },
        "data_sha256": {path.name: file_sha256(path) for path in Path(data_dir).glob("*.csv")},
    }


def run_training(
    data_dir="data",
    model_dir="models",
    report_dir="reports",
    trials=5,
    ranker_trials=12,
    train_negatives=10,
    seed=42,
    sample_size=None,
    tracking_uri=None,
):
    if trials < 1 or ranker_trials < 1:
        raise ValueError("At least one optimization trial is required")
    root, reports = Path(model_dir), Path(report_dir)
    root.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    dataset, frame, splits, statistics = prepare_splits(data_dir, sample_size)
    engineer, features, labels = build_features(dataset, frame, splits, seed)
    engineer.save_artifacts(root)

    Path("experiments").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri or "sqlite:///experiments/mlflow.db")
    mlflow.set_experiment(CLASSIFIER_EXPERIMENT)
    outcome = train_like_classifiers(features, labels, seed, trials)

    ranker, ranking_columns, ranking = run_ranking_benchmark(
        dataset,
        splits,
        engineer,
        trials=ranker_trials,
        train_negatives=train_negatives,
        seed=seed,
        frozen_engineer=FeatureEngineer(seed=seed).fit(
            splits["train"], dataset.users, dataset.videos
        ),
    )
    runs = [*outcome.runs, log_held_out_run(outcome), *log_ranking_runs(ranking)]
    mlflow.set_experiment(CLASSIFIER_EXPERIMENT)

    model_file = save_models(outcome, ranker, root)
    columns = features["train"].columns
    metadata = build_metadata(
        outcome, ranking, ranking_columns, engineer, columns, root, model_file
    )
    write_json(root / "metadata.json", metadata)
    result = build_result(
        outcome, ranking, statistics, splits, len(columns), trials, seed, data_dir
    )

    write_json(reports / "training_results.json", result)
    write_json(reports / "ranking_results.json", ranking)
    write_json(reports / "mlflow_runs.json", runs)
    outcome.study.trials_dataframe().to_csv(reports / "optuna_trials.csv", index=False)
    pd.DataFrame(ranking["optuna"]["trial_log"]).to_csv(
        reports / "ranker_optuna_trials.csv", index=False
    )
    generate_reports(result, reports)
    generate_ranking_report(ranking, statistics["signal"], reports)
    return result, ranking


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--trials", type=int, default=5, help="Optuna trials, like classifier")
    parser.add_argument("--ranker-trials", type=int, default=12, help="Optuna trials, ranker")
    parser.add_argument("--train-negatives", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--tracking-uri")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # lightgbm>=4.6 renamed eval_set; the old name keeps compatibility with lightgbm 4.3-4.5.
    warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
    with threadpool_limits(limits=2):
        result, ranking = run_training(**vars(args))
    final = ranking["final_model"]
    best_baseline = ranking["best_baseline"]
    summary = {
        "selected_classifier": result["selected_model"],
        "classifier_test_auc": result["test"]["auc"],
        "ranker": final,
        "ranker_test": ranking["models"][final]["test"],
        "best_baseline": best_baseline,
        "best_baseline_test": ranking["models"][best_baseline]["test"],
        "paired_bootstrap": ranking["significance_vs_best_baseline"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
