import json
from pathlib import Path

split_path = Path("data/splits/kvasir_split.json")

with open(split_path, "r", encoding="utf-8") as f:
    splits = json.load(f)

train = set(splits["train"])
val = set(splits["val"])
test = set(splits["test"])

print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))

print("Train-Val overlap:", len(train & val))
print("Train-Test overlap:", len(train & test))
print("Val-Test overlap:", len(val & test))

print("Total unique samples:", len(train | val | test))