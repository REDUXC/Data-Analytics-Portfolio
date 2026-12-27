# A few numbers I used in the report. Run this after models.py.
from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent.parent / "ten_private"
practice = pd.read_csv(folder / "practice.csv")
post = pd.read_csv(folder / "outcomes.csv")
data = practice.merge(post, on="row", validate="one_to_one")

print("Average practice rates by post-test group")
print(data.groupby("group")[["answer_rate", "click_rate", "recovery"]].mean())
print("Post-test groups, including missing values")
print(post["group"].value_counts(dropna=False))
print("Median practice times and number of available students")
print(data.groupby("group")[["first_seconds","retry_seconds"]].agg(["median","count"]))

print("Practice answer acceptance by first edit (1 means the selected lines changed)")
print(data.groupby("first_edit")["answer_rate"].agg(["count", "mean"]))
print(data.groupby(["task", "first_edit"])["answer_rate"].mean())
print("Students who used the slider early:", (data.early_slider > 0).sum())

results = folder / "results"
runs = pd.read_csv(results / "runs.csv")
print("Range across five runs")
print(runs.groupby("model")["score"].agg(["min", "max"]))

predictions = pd.read_csv(results / "predictions.csv")
for model in [1, 2, 4, 5, 6, 7, 8, 9, 10]:
    rows = predictions[predictions.model == model].copy()
    rows["correct"] = rows.predicted == rows.actual
    print("Model", model, "accuracy for each outcome")
    print(rows.groupby("actual")["correct"].mean())

