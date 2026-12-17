
import csv
import json
from pathlib import Path
import numpy as np

# File generati dall'audit precedente
PALM_CSV = Path("audit_palm.csv")
DORSAL_CSV = Path("audit_dorsal.csv")

# File dello split held-out
SPLIT_JSON = Path("D:\\Users\\Patrizio\\Desktop\\Tesi\\AdvancedHandsBasedRecognition\\splits\\subject_split_new.json")

def load_subjects_from_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["subject"]
            for row in csv.DictReader(f)
        }

palm_subjects = load_subjects_from_csv(PALM_CSV)
dorsal_subjects = load_subjects_from_csv(DORSAL_CSV)

with open(SPLIT_JSON, encoding="utf-8") as f:
    split = json.load(f)

partitions = {
    "Training": set(split["train_subjects"]),
    "Validation": set(split["val_subjects"]),
    "Held-out": set(split["heldout_subjects"]),
}

print("========== HELD-OUT: IDENTITÀ EFFETTIVE ==========")
print("Soggetti nominali:", split["n_subjects_total"])
print()

for name, subjects in partitions.items():
    palm = subjects & palm_subjects
    dorsal = subjects & dorsal_subjects
    common = palm & dorsal

    print(name)
    print("  Nominali:", len(subjects))
    print("  Palmo:", len(palm))
    print("  Dorso:", len(dorsal))
    print("  Comuni:", len(common))
    print("  Solo palmo:", sorted(palm - dorsal))
    print("  Solo dorso:", sorted(dorsal - palm))
    print()

# Ricostruzione dei quattro fold Nested K-Fold
# La funzione del repository usa RandomState e seed 42.
all_subjects = sorted(set().union(*partitions.values()))
rng = np.random.RandomState(42)
shuffled = np.array(all_subjects, dtype=object)
rng.shuffle(shuffled)

n_splits = 4
fold_sizes = np.full(n_splits, len(shuffled) // n_splits)
fold_sizes[:len(shuffled) % n_splits] += 1

print("========== NESTED K-FOLD: 4 FOLD ==========")
current = 0

for fold_idx, fold_size in enumerate(fold_sizes, start=1):
    test = set(shuffled[current:current + fold_size].tolist())
    train = set(shuffled.tolist()) - test
    current += fold_size

    print(f"\nOUTER FOLD {fold_idx}")
    print("  Nominali train/test:", len(train), "/", len(test))

    for name, valid_subjects in [
        ("Palmo", palm_subjects),
        ("Dorso", dorsal_subjects),
    ]:
        n_train = len(train & valid_subjects)
        n_test = len(test & valid_subjects)
        print(f"  {name}: train={n_train}, test={n_test}")

print("\nSoggetti nel file split:", len(all_subjects))
print("Identità palmari:", len(palm_subjects))
print("Identità dorsali:", len(dorsal_subjects))
