import pandas as pd

path = "/home/preist/Documents/tubby/scentspace/reports/dataset_audit/label_distribution.csv"
df = pd.read_csv(path)

pivot = df.pivot(index="label", columns="split", values="positive_count")

print("\n 15 Rare Labels (Training) ")
print(pivot.sort_values("train").head(15).to_string())

print("\n Common Labels")
print(pivot.sort_values("train", ascending=False).head(15).to_string())

print("\n Labels with < 20 training postives")
print(pivot[pivot["train"] < 20].to_string())

print("\n Summary")
print("Minimum Positives:", pivot["train"].min())
print("Maximum Positives:", pivot["train"].max())
print("Median Positives:", pivot["train"].median())
