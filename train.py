import json

import joblib
from matplotlib.figure import Figure
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from dataset import FEATURES, ROOT, TARGET, load_data
from model import predict


SEED = 42



def measure(actual, predicted):
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": root_mean_squared_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }


def candidate_models():
    return {
        "Ridge regression": Ridge(alpha=1),
        "Random forest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=5, random_state=SEED, n_jobs=2
        ),
        "Histogram gradient boosting": HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=12, random_state=SEED
        ),
    }


def compare_models(candidates, x_train, y_train):
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_mae = {
        name: float(-cross_val_score(estimator, x_train, y_train, cv=folds,
                                     scoring="neg_mean_absolute_error").mean())
        for name, estimator in candidates.items()
    }
    return cv_mae


def main():
    grades, duplicates = load_data()
    train, test = train_test_split(grades, test_size=0.20, random_state=SEED)
    features = list(FEATURES)
    x_train, y_train = train[features], train[TARGET]
    candidates = candidate_models()
    cv_mae = compare_models(candidates, x_train, y_train)
    winner = min(cv_mae, key=cv_mae.get)
    model = candidates[winner].fit(x_train, y_train)
    actual = test[TARGET]
    predicted = predict(model, test)
    save_evaluation(grades, duplicates, train, test, cv_mae, winner, model, actual, predicted, x_train, y_train)


def save_evaluation(grades, duplicates, train, test, cv_mae, winner, model, actual, predicted, x_train, y_train):
    """Save the fitted model and its held-out evaluation for the app."""
    features = list(FEATURES)
    mean_baseline = DummyRegressor().fit(x_train, y_train).predict(test[features])
    summary = {
        "dataset": "UCI Student Performance, Portuguese language course",
        "target": TARGET,
        "features": features,
        "rows": len(grades),
        "exact_duplicate_rows_removed": duplicates,
        "train_rows": len(train),
        "test_rows": len(test),
        "seed": SEED,
        "model": winner,
        "training_cross_validation_mae": cv_mae,
        "test": measure(actual, predicted),
        "test_baselines": {
            "Training mean grade": measure(actual, mean_baseline),
            "Second period grade": measure(actual, test["Second Period Grade"]),
        },
    }
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    joblib.dump(model, artifacts / "model.joblib")
    (artifacts / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    test.assign(**{"Predicted Final Grade": predicted, "Absolute Error": abs(actual - predicted)}).to_csv(
        artifacts / "test_predictions.csv", index_label="Dataset Row Index"
    )

    fig = Figure(figsize=(6.4, 5), layout="constrained")
    ax = fig.subplots()
    ax.scatter(actual, predicted, color="#096b70", alpha=0.55)
    ax.plot([0, 20], [0, 20], "--", label="Perfect prediction", color="#6c7483")
    ax.set(xlim=(-0.5, 20.5), ylim=(-0.5, 20.5), xlabel="Actual final grade",
           ylabel="Predicted final grade", title="Portuguese final grade on held-out students")
    ax.legend()
    fig.savefig(artifacts / "actual_vs_predicted.png", dpi=150)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
