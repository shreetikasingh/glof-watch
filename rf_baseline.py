# rf_baseline.py - Random Forest baseline for the cross-validation, on your own laptop
#
# Question it answers: is the U-Net's gain really from understanding SHAPE, or would any
# machine-learning model do? The Random Forest gets the same 7 values per pixel as the U-Net
# (5 bands + NDWI + MNDWI), is trained on the same lakes in each fold, but looks at one
# pixel at a time, with no shape or context.
#
# Needs: dataset/ (from build_dataset.py) and results/all_folds_results.csv (from Colab),
# which says which fold each image belongs to and holds the NDWI / MNDWI / U-Net scores.
#
# Run:  pip install scikit-learn
#       python rf_baseline.py
# Each fold is saved when it finishes, so if you stop it, running again continues.

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier

DATA = Path("dataset")
RESULTS = Path("results")
CV_FILE = RESULTS / "all_folds_results.csv"
OUT = RESULTS / "rf_folds"
SAMPLES_PER_IMAGE = 400  # random training pixels from each training image


def features(image):
    """uint8 (H, W, 5) -> float (H*W, 7): 5 bands + NDWI + MNDWI, exactly like the U-Net's input."""
    x = image.astype("float32") / 255
    green, nir, swir = x[..., 1], x[..., 3], x[..., 4]
    ndwi = (green - nir) / (green + nir + 1e-6)
    mndwi = (green - swir) / (green + swir + 1e-6)
    return np.dstack([x, ndwi, mndwi]).reshape(-1, 7)


def load(file):
    d = np.load(DATA / file)
    return d["image"], d["label"].astype(bool)


def keep_lake_near_centre(mask):
    """Keep only the water body nearest the middle of the crop, where the lake is."""
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    ys, xs = np.nonzero(labels)
    c = (mask.shape[0] - 1) / 2
    k = np.argmin(np.hypot(ys - c, xs - c))
    return labels == labels[ys[k], xs[k]]


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def run_fold(k, cv):
    out_file = OUT / f"fold{k}_rf.csv"
    if out_file.exists():
        print(f"fold {k}: already done")
        return pd.read_csv(out_file)
    t0 = time.time()
    train_files = cv.loc[cv["fold"] != k, "file"].tolist()
    test_files = cv.loc[cv["fold"] == k, "file"].tolist()
    rng = np.random.default_rng(k)

    # 1. Training pixels: a random sample from every training image
    X, y = [], []
    for f in train_files:
        image, label = load(f)
        pick = rng.choice(label.size, SAMPLES_PER_IMAGE, replace=False)
        X.append(features(image)[pick])
        y.append(label.reshape(-1)[pick])
    rf = RandomForestClassifier(n_estimators=50, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=k)
    rf.fit(np.concatenate(X), np.concatenate(y))
    print(f"fold {k}: trained on {len(train_files)} images ({time.time() - t0:.0f}s), predicting "
          f"{len(test_files)} test images...", flush=True)

    # 2. Predict every pixel of the test lakes' images
    scores = []
    for n, f in enumerate(test_files, start=1):
        image, label = load(f)
        pred = rf.predict(features(image)).reshape(label.shape).astype(bool)
        scores.append(iou(keep_lake_near_centre(pred), keep_lake_near_centre(label)))
        if n % 50 == 0:
            print(f"    {n}/{len(test_files)}", flush=True)
    rows = pd.DataFrame({"file": test_files, "rf": scores})
    rows.to_csv(out_file, index=False)
    print(f"fold {k}: done, mean IoU {np.mean(scores):.3f} ({time.time() - t0:.0f}s)", flush=True)
    return rows


if __name__ == "__main__":
    if not CV_FILE.exists():
        sys.exit(f"Missing {CV_FILE}: download all_folds_results.csv from Google Drive "
                 "(glof_results/cross_validation) into the results folder first.")
    OUT.mkdir(exist_ok=True)
    cv = pd.read_csv(CV_FILE)
    cv = cv.drop(columns=[c for c in ("rf",) if c in cv.columns])
    folds = sorted(cv["fold"].unique())

    rf_scores = pd.concat([run_fold(k, cv) for k in folds], ignore_index=True)
    merged = cv.merge(rf_scores, on="file")
    merged.to_csv(RESULTS / "all_folds_results_with_rf.csv", index=False)

    methods = ["ndwi", "mndwi", "rf", "unet"]
    names = {"ndwi": "NDWI", "mndwi": "MNDWI", "rf": "RandomForest", "unet": "UNet"}
    table = merged.groupby("group")[methods].mean()
    table.loc["ALL"] = merged[methods].mean()
    print("\nA. Mean IoU of the lake itself, every lake tested by a model that never saw it")
    print(table.round(3).rename(columns=names))

    per_lake = merged[merged["group"] == "3. winter, NDWI fails"].groupby("name")[methods].mean()
    wins = (per_lake["unet"] > per_lake["rf"]).sum()
    print(f"\nHard winter images: U-Net beats Random Forest on {wins} of {len(per_lake)} lakes")
    print("Wilcoxon test, U-Net vs Random Forest (per lake):", wilcoxon(per_lake["unet"], per_lake["rf"]))
    print(f"\nSaved {RESULTS / 'all_folds_results_with_rf.csv'}")
