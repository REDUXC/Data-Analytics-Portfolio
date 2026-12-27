# Run this after prepare.py, or use the two CSV files from the study.
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error

folder = Path(__file__).resolve().parent.parent / "ten_private"
practice = pd.read_csv(folder / "practice.csv", index_col="row")
post = pd.read_csv(folder / "outcomes.csv", index_col="row")
assert practice.index.equals(post.index) and practice.index.is_unique

# Each line gives the outcome and any extra practice measures.
base = ["click_rate", "answer_rate"]
models = [
    ("passed", []),
    ("group", []),
    ("seconds", []),
    ("first_edit", []),
    ("regression", []),
    ("group", ["first_seconds", "retry_seconds"]),
    ("group", ["word_count", "code_cue"]),
    ("group", ["slider_use", "early_slider"]),
    ("group", ["recovery", "repeat_choice"]),
    ("group", ["early_first", "late_first"])
]


def score(actual, predicted, timing):
    if timing:
        return mean_absolute_error(actual, predicted)
    return 100 * np.mean(actual == predicted)


def shuffle_check(forest, test, actual, columns, rng, timing):
    # Mix up one practice measure and see how much the predictions change.
    # I put the 20 copies together so I only need one call to predict().
    copies = []
    for i in range(20):
        mixed = test.copy()
        order = rng.permutation(len(test))
        mixed[:, columns] = test[order][:, columns]
        copies.append(mixed)
    predicted = forest.predict(np.vstack(copies))
    return score(np.tile(actual, 20), predicted, timing)


predictions = []
runs = []
changes = []

for number, (target, extra) in enumerate(models, 1):
    y = post[target].dropna()
    names = base + extra
    x = practice.loc[y.index, names]
    timing = target == "seconds"
    groups = [[name] for name in names]
    if extra:
        groups.append(extra)  # Also try mixing both new measures together.

    for seed in range(5):
        if timing:
            folds = KFold(5, shuffle=True, random_state=seed)
        else:
            folds = StratifiedKFold(5, shuffle=True, random_state=seed)

        guesses = np.zeros(len(y))
        baseline = np.zeros(len(y))
        mixed_scores = {"+".join(g): 0 for g in groups}

        for fold, (train, test) in enumerate(folds.split(x, y), 1):
            # Get missing values from the training group only.
            medians = x.iloc[train].median().fillna(0)
            train_x = x.iloc[train].fillna(medians).to_numpy()
            test_x = x.iloc[test].fillna(medians).to_numpy()
            train_y = y.iloc[train]
            fold_seed = 10 * seed + fold

            if timing:
                forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                               random_state=fold_seed)
                baseline[test] = train_y.median()
            else:
                forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                                random_state=fold_seed)
                baseline[test] = train_y.mode().iloc[0]

            forest.fit(train_x, train_y)
            guesses[test] = forest.predict(test_x)
            for i in test:
                predictions.append([number, seed, fold, y.index[i], y.iloc[i],
                                    guesses[i], baseline[i]])

            rng = np.random.default_rng(fold_seed)
            for g in groups:
                columns = [names.index(name) for name in g]
                value = shuffle_check(forest, test_x, y.iloc[test], columns, rng, timing)
                mixed_scores["+".join(g)] += value * len(test) / len(y)

        result = score(y, guesses, timing)
        reference = score(y, baseline, timing)
        if timing:
            metric = "MAE seconds"
            balanced = np.nan
        else:
            metric = "accuracy pct"
            balanced = 100 * balanced_accuracy_score(y, guesses)
        runs.append([number, target, seed, len(y), metric, result, reference, balanced])

        for name, value in mixed_scores.items():
            # A positive change means mixing the values made predictions worse.
            change = value - result if timing else result - value
            changes.append([number, seed, name, change])

results = folder / "results"
results.mkdir(exist_ok=True)
runs = pd.DataFrame(runs, columns=["model", "target", "seed", "n", "metric",
                                   "score", "baseline", "balanced_pct"])
summary = runs.groupby(["model", "target", "n", "metric"])[["score", "baseline", "balanced_pct"]].mean()
print(summary.round(2))
summary.to_csv(results / "metrics.csv")
runs.to_csv(results / "runs.csv", index=False)
predictions = pd.DataFrame(predictions, columns=["model", "seed", "fold", "row",
                                                 "actual", "predicted", "baseline"])
predictions.to_csv(results / "predictions.csv", index=False)
changes = pd.DataFrame(changes, columns=["model", "seed", "practice_feature", "drop"])
changes.to_csv(results / "shuffle.csv", index=False)
print(changes.groupby(["model", "practice_feature"])["drop"].mean().round(2))

