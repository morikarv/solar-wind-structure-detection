"""Reproduce the RF row of Table 3, Li et al. 2020, DOI 10.1029/2019EA000997.

Run offline with the author's normalized SW_reference_std.txt as the argument.
No Wind samples, event times, or local catalogs are used in this experiment.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import ShuffleSplit

SOURCE = "https://www.swl.ac.cn/~hli/sw_classification/SW_reference_std.txt"
REFERENCE = "https://doi.org/10.1029/2019EA000997"
COLUMNS = ["Bt", "Np", "Tp(K)", "Vp", "Na/Np", "Tex/Tp", "Sp", "Mf"]
CLASSES = ["CHOP", "SBP", "SRRP", "EJECT"]
RUNS = 100
TREES = 100
SEED = 42
PUBLISHED = {
    "accuracy": 0.923,
    "hkss": 0.895,
    "per_class": dict(zip(CLASSES, [0.993, 0.902, 0.816, 0.941])),
}


def read_reference(path):
    header = path.read_text().splitlines()[4].split()
    data = np.loadtxt(path, skiprows=6)
    x = data[:, [header.index(name) for name in COLUMNS]]
    y = data[:, header.index("flag")].astype(int)
    if not np.isfinite(x).all() or np.bincount(y).tolist() != [
        0,
        2881,
        2215,
        1694,
        1835,
    ]:
        raise ValueError("Reference data differ from the 8,625 samples in Li et al.")
    return x, y


def scores(matrix):
    # Equation (1) uses the observed marginals in the denominator.
    frequencies = matrix / matrix.sum()
    observed = frequencies.sum(axis=1)
    predicted = frequencies.sum(axis=0)
    accuracy = frequencies.trace()
    hkss = (accuracy - observed @ predicted) / (1 - observed @ observed)
    return np.r_[accuracy, hkss, frequencies.diagonal() / observed]


def evaluate(path):
    x, y = read_reference(path)
    splits = ShuffleSplit(n_splits=RUNS, test_size=0.25, random_state=SEED)
    values = []
    for i, (train, test) in enumerate(splits.split(x)):
        # sklearn defaults apart from execution, fixed tree count and random seed.
        model = RandomForestClassifier(
            n_estimators=TREES, random_state=SEED + i, n_jobs=4
        )
        model.fit(x[train], y[train])
        prediction = model.predict(x[test])
        values.append(
            scores(confusion_matrix(y[test], prediction, labels=[1, 2, 3, 4]))
        )

    def metrics(v):
        return {"accuracy": v[0], "hkss": v[1], "per_class": dict(zip(CLASSES, v[2:]))}

    return {
        "article": REFERENCE,
        "data": SOURCE,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "features": COLUMNS,
        "class_counts": dict(zip(CLASSES, np.bincount(y)[1:].tolist())),
        "sample_count": len(y),
        "test_count": len(test),
        "runs": RUNS,
        "train_fraction": 0.75,
        "sklearn": sklearn.__version__,
        "trees": TREES,
        "seed": SEED,
        "published": PUBLISHED,
        "reproduced": metrics(np.mean(values, axis=0)),
        "std": metrics(np.std(values, axis=0)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help=SOURCE)
    result = evaluate(parser.parse_args().reference)
    out = Path(__file__).parent / "assets/li2020.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out.read_text())
