"""
EchoShield Voice Classification Model Training & Calibration Pipeline.

Uses strict speaker- and source-disjoint splits (`dataset_splits.py`) and the
exact same preprocessing + 3.0s overlapping window feature extraction as
production inference (`app.ml.preprocessing` & `app.ml.feature_extractor`):

  1. Partitions audio into disjoint Train / Val / Test sets (no speaker or corpus leakage).
  2. Decodes & normalizes audio via `app.ml.preprocessing.load_audio(..., normalize=True)`.
  3. Extracts 91-dimensional acoustic features over 3.0s overlapping windows (`hop=1.5s`).
  4. Caches extracted windows in `data/extracted_window_features_v2.npz` (gitignored).
  5. Evaluates candidate models via GroupKFold (speaker/source-disjoint CV on Train)
     plus unseen Validation speaker (`cmu_rms`) performance.
  6. Calibrates probabilities with 5-fold Platt scaling (`CalibratedClassifierCV`) on Train.
  7. Determines optimal binary spoof threshold on Validation set via EER / F1 optimization.
  8. Evaluates on the completely unseen Held-Out Test set and saves artifacts & honest metrics.
"""

from __future__ import annotations

import os
import sys
import json
import time
import pickle
import logging
from typing import Dict, Any, List, Tuple

import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
for p in (BASE_DIR, BACKEND_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.ml.preprocessing import TARGET_SAMPLE_RATE, WINDOW_SECONDS, HOP_SECONDS, load_audio, segment_audio  # noqa: E402
from app.ml.feature_extractor import extract_features_from_audio, FEATURE_NAMES, NUM_FEATURES  # noqa: E402
from dataset_splits import CLASS_NAMES, build_disjoint_splits  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
WINDOW_CACHE = os.path.join(BASE_DIR, "data", "extracted_window_features_v2.npz")
MODEL_OUT = os.path.join(BASE_DIR, "voice_classifier.pkl")
SCALER_OUT = os.path.join(BASE_DIR, "voice_scaler.pkl")
METADATA_OUT = os.path.join(BASE_DIR, "model_metadata.json")


def _extract_split_windows(records: List[Dict[str, object]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Extract window-level feature vectors, groups, and file-level metadata."""
    X_win: List[np.ndarray] = []
    y_win: List[int] = []
    g_win: List[str] = []
    file_records: List[Dict[str, Any]] = []

    for rec in records:
        path = str(rec["path"])
        y, sr, info = load_audio(file_path=path, target_sr=TARGET_SAMPLE_RATE, normalize=True)
        if y is None or not info.get("is_valid") or info.get("is_silent"):
            continue

        segments = segment_audio(y, sr=sr, segment_duration=WINDOW_SECONDS, hop_duration=HOP_SECONDS)
        win_indices: List[int] = []
        win_weights: List[float] = []

        for seg_y, _, _ in segments:
            feats = extract_features_from_audio(seg_y, sr=sr)
            if not np.any(np.abs(feats) > 1e-6):
                continue
            seg_rms = float(np.sqrt(np.mean(seg_y ** 2)))
            seg_weight = max(0.05, min(1.0, seg_rms / 0.025))
            win_indices.append(len(X_win))
            win_weights.append(seg_weight)
            X_win.append(feats)
            y_win.append(int(rec["label_idx"]))
            g_win.append(str(rec["group"]))

        if win_indices:
            file_records.append({
                "filename": rec["filename"],
                "label_idx": int(rec["label_idx"]),
                "is_ai": int(rec["is_ai"]),
                "group": str(rec["group"]),
                "win_indices": win_indices,
                "win_weights": win_weights,
            })

    return (
        np.asarray(X_win, dtype=np.float32),
        np.asarray(y_win, dtype=np.int64),
        np.asarray(g_win),
        file_records,
    )


def _load_or_extract_all(splits: Dict[str, List[Dict[str, object]]]) -> Dict[str, Any]:
    """Load cached window features if available, else extract using unified preprocessing."""
    if os.path.exists(WINDOW_CACHE):
        logger.info(f"Loading cached window features from {WINDOW_CACHE}...")
        d = np.load(WINDOW_CACHE, allow_pickle=True)
        return {
            "X_train": d["X_train"], "y_train": d["y_train"], "g_train": d["g_train"],
            "train_files": d["train_files"].tolist(),
            "X_val": d["X_val"], "y_val": d["y_val"], "g_val": d["g_val"],
            "val_files": d["val_files"].tolist(),
            "X_test": d["X_test"], "y_test": d["y_test"], "g_test": d["g_test"],
            "test_files": d["test_files"].tolist(),
        }

    X_train, y_train, g_train, train_files = _extract_split_windows(splits["train"])
    X_val, y_val, g_val, val_files = _extract_split_windows(splits["val"])
    X_test, y_test, g_test, test_files = _extract_split_windows(splits["test"])

    os.makedirs(os.path.dirname(WINDOW_CACHE), exist_ok=True)
    np.savez_compressed(
        WINDOW_CACHE,
        X_train=X_train, y_train=y_train, g_train=g_train,
        train_files=np.array(train_files, dtype=object),
        X_val=X_val, y_val=y_val, g_val=g_val,
        val_files=np.array(val_files, dtype=object),
        X_test=X_test, y_test=y_test, g_test=g_test,
        test_files=np.array(test_files, dtype=object),
    )
    return {
        "X_train": X_train, "y_train": y_train, "g_train": g_train, "train_files": train_files,
        "X_val": X_val, "y_val": y_val, "g_val": g_val, "val_files": val_files,
        "X_test": X_test, "y_test": y_test, "g_test": g_test, "test_files": test_files,
    }


def _aggregate_file_probs(
    clf: Any,
    X_scaled: np.ndarray,
    file_records: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute speech-energy-weighted file-level class probabilities."""
    win_probs = clf.predict_proba(X_scaled)
    file_probs = []
    y_true_3cls = []
    y_true_ai = []

    for f in file_records:
        idxs = f["win_indices"]
        weights = np.asarray(f["win_weights"], dtype=np.float32)
        p_mat = win_probs[idxs]
        w_sum = float(np.sum(weights))
        agg = np.sum(p_mat * weights[:, None], axis=0) / w_sum if w_sum > 0 else np.mean(p_mat, axis=0)
        file_probs.append(agg)
        y_true_3cls.append(f["label_idx"])
        y_true_ai.append(f["is_ai"])

    return np.asarray(file_probs, dtype=np.float32), np.asarray(y_true_3cls, dtype=int), np.asarray(y_true_ai, dtype=int)


def _find_eer_and_f1_thresholds(y_true_bin: np.ndarray, ai_scores: np.ndarray) -> Tuple[float, float, float]:
    """Determine EER, EER threshold, and max-margin F1-optimal threshold on validation scores."""
    fpr, tpr, thresholds = roc_curve(y_true_bin, ai_scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)

    # When classes are cleanly separated on Val, choose max-margin midpoint between neg max and pos min
    neg_scores = ai_scores[y_true_bin == 0]
    pos_scores = ai_scores[y_true_bin == 1]
    if eer == 0.0 and len(neg_scores) > 0 and len(pos_scores) > 0 and np.max(neg_scores) < np.min(pos_scores):
        eer_thresh = float(0.5 * (np.max(neg_scores) + np.min(pos_scores)))
    else:
        eer_thresh = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 0.5

    cand_ts = np.linspace(0.15, 0.85, 71)
    f1_vals = [float(f1_score(y_true_bin, (ai_scores >= t).astype(int), zero_division=0)) for t in cand_ts]
    best_f1 = max(f1_vals)
    best_ts = [t for t, s in zip(cand_ts, f1_vals) if s >= best_f1 - 1e-9]
    best_t = float(np.median(best_ts)) if best_ts else 0.5

    return round(eer, 4), round(max(0.0, min(1.0, eer_thresh)), 4), round(best_t, 4)


def train_and_evaluate() -> Dict[str, Any]:
    splits = build_disjoint_splits(DATA_RAW)
    logger.info(
        f"Disjoint file counts -> Train={len(splits['train'])}, "
        f"Val={len(splits['val'])}, Test={len(splits['test'])}"
    )

    bundle = _load_or_extract_all(splits)
    X_train, y_train, g_train, train_files = bundle["X_train"], bundle["y_train"], bundle["g_train"], bundle["train_files"]
    X_val, y_val, val_files = bundle["X_val"], bundle["y_val"], bundle["val_files"]
    X_test, y_test, test_files = bundle["X_test"], bundle["y_test"], bundle["test_files"]

    logger.info(
        f"Loaded 3s windows -> Train={len(y_train)} ({len(train_files)} files), "
        f"Val={len(y_val)} ({len(val_files)} files), "
        f"Test={len(y_test)} ({len(test_files)} files)"
    )

    # Fit RobustScaler ONLY on training windows
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    candidate_builders = {
        "LogisticRegression_L2": lambda: LogisticRegression(
            C=0.25,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=15,
            l2_regularization=5.0,
            random_state=42,
        ),
        "ExtraTrees": lambda: ExtraTreesClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "MLP_NeuralNet": lambda: MLPClassifier(
            hidden_layer_sizes=(96, 48),
            activation="relu",
            alpha=0.5,
            max_iter=300,
            early_stopping=True,
            random_state=42,
        ),
    }

    # Evaluate speaker/source generalization using StratifiedGroupKFold OOF on Train + unseen Val
    comparison_results: Dict[str, Dict[str, Any]] = {}
    best_model_name = "HistGradientBoosting"
    best_selection_score = -1.0

    sgkf = StratifiedGroupKFold(n_splits=3)

    logger.info("--- Comparing Candidate Models (StratifiedGroupKFold OOF on Train + Unseen Val) ---")
    for name, builder in candidate_builders.items():
        oof_probs = np.zeros(len(y_train), dtype=np.float32)
        oof_mask = np.zeros(len(y_train), dtype=bool)
        for tr_idx, va_idx in sgkf.split(X_train_s, y_train, groups=g_train):
            if len(np.unique(y_train[tr_idx])) < 3:
                continue
            fold_clf = builder()
            fold_clf.fit(X_train_s[tr_idx], y_train[tr_idx])
            oof_probs[va_idx] = fold_clf.predict_proba(X_train_s[va_idx])[:, 0]
            oof_mask[va_idx] = True

        mean_gkf_auc = (
            float(roc_auc_score((y_train[oof_mask] == 0).astype(int), oof_probs[oof_mask]))
            if np.any(oof_mask) and len(np.unique((y_train[oof_mask] == 0).astype(int))) >= 2
            else 0.5
        )

        clf = builder()
        t0 = time.time()
        clf.fit(X_train_s, y_train)
        train_time = time.time() - t0

        val_probs, val_y3, val_yai = _aggregate_file_probs(clf, X_val_s, val_files)
        val_preds = np.argmax(val_probs, axis=1)
        val_acc = accuracy_score(val_y3, val_preds)
        val_p, val_r, val_f1, _ = precision_recall_fscore_support(val_y3, val_preds, average="macro", zero_division=0)
        val_ai_auc = roc_auc_score(val_yai, val_probs[:, 0])

        selection_score = 0.5 * mean_gkf_auc + 0.5 * val_ai_auc

        comparison_results[name] = {
            "train_group_cv_auc": round(mean_gkf_auc, 4),
            "val_accuracy": round(float(val_acc), 4),
            "val_precision_macro": round(float(val_p), 4),
            "val_recall_macro": round(float(val_r), 4),
            "val_f1_macro": round(float(val_f1), 4),
            "val_ai_roc_auc": round(float(val_ai_auc), 4),
            "selection_score": round(float(selection_score), 4),
            "train_time_sec": round(float(train_time), 3),
        }
        logger.info(
            f"Model [{name}]: GroupCV AUC={mean_gkf_auc:.4f}, Val Acc={val_acc*100:.2f}%, "
            f"Val AI AUC={val_ai_auc:.4f}, Selection={selection_score:.4f}, Time={train_time:.2f}s"
        )

        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_model_name = name

    logger.info(f"Selected Model: {best_model_name} (Selection={best_selection_score:.4f})")

    # Calibrate probabilities strictly on Training windows (5-fold CV) so Val remains leak-free for threshold tuning
    calibrated_clf = CalibratedClassifierCV(
        estimator=candidate_builders[best_model_name](),
        method="sigmoid",
        cv=5,
    )
    calibrated_clf.fit(X_train_s, y_train)

    # Validation threshold selection (EER and max-margin F1 optimization on unseen Val split)
    val_probs, _, val_yai = _aggregate_file_probs(calibrated_clf, X_val_s, val_files)
    val_eer, eer_thresh, f1_thresh = _find_eer_and_f1_thresholds(val_yai, val_probs[:, 0])
    optimal_threshold = eer_thresh
    logger.info(
        f"Validation Threshold Calibration -> EER={val_eer*100:.2f}% @ {eer_thresh:.4f}, "
        f"F1-optimal={f1_thresh:.4f}, Selected={optimal_threshold:.4f}"
    )

    # Final Held-Out Test Set Evaluation (completely unseen speakers & unseen spoof corpus)
    test_probs, test_y3, test_yai = _aggregate_file_probs(calibrated_clf, X_test_s, test_files)
    test_preds_3 = np.argmax(test_probs, axis=1)
    test_acc_3 = accuracy_score(test_y3, test_preds_3)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(test_y3, test_preds_3, average="macro", zero_division=0)
    cm_3 = confusion_matrix(test_y3, test_preds_3)

    test_ai_scores = test_probs[:, 0]
    test_ai_preds = (test_ai_scores >= optimal_threshold).astype(int)
    bin_acc = accuracy_score(test_yai, test_ai_preds)
    bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(test_yai, test_ai_preds, average="binary", zero_division=0)
    bin_auc = roc_auc_score(test_yai, test_ai_scores)
    bin_cm = confusion_matrix(test_yai, test_ai_preds, labels=[0, 1])
    tn, fp, fn, tp = (int(bin_cm[0, 0]), int(bin_cm[0, 1]), int(bin_cm[1, 0]), int(bin_cm[1, 1]))
    test_eer, test_eer_t = _find_eer_and_f1_thresholds(test_yai, test_ai_scores)[:2]

    logger.info("--- Held-Out Disjoint Test Set Results ---")
    logger.info(f"3-Class Macro Accuracy={test_acc_3*100:.2f}%, Macro F1={f1_macro*100:.2f}%")
    logger.info(
        f"Binary AI Spoof Detection @ thr={optimal_threshold:.4f}: "
        f"Acc={bin_acc*100:.2f}%, P={bin_p*100:.2f}%, R={bin_r*100:.2f}%, "
        f"F1={bin_f1*100:.2f}%, AUC={bin_auc:.4f}, EER={test_eer*100:.2f}%"
    )
    logger.info(f"Binary Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Save artifacts
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(calibrated_clf, f)
    with open(SCALER_OUT, "wb") as f:
        pickle.dump(scaler, f)

    app_ml_dir = os.path.join(BACKEND_DIR, "app", "ml")
    os.makedirs(app_ml_dir, exist_ok=True)
    with open(os.path.join(app_ml_dir, "voice_classifier.pkl"), "wb") as f:
        pickle.dump(calibrated_clf, f)
    with open(os.path.join(app_ml_dir, "voice_scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    metadata = {
        "model_name": best_model_name,
        "calibrated": True,
        "calibration_method": "Platt Scaling (Sigmoid, 5-fold CV on Train)",
        "split_strategy": "speaker_and_corpus_disjoint",
        "optimal_threshold": optimal_threshold,
        "threshold_selection": {
            "method": "Validation EER / F1 calibration",
            "val_eer": val_eer,
            "val_eer_threshold": eer_thresh,
            "val_f1_optimal_threshold": f1_thresh,
        },
        "feature_count": NUM_FEATURES,
        "feature_names": FEATURE_NAMES,
        "classes": CLASS_NAMES,
        "test_metrics": {
            "accuracy_3class": round(float(test_acc_3), 4),
            "macro_precision_3class": round(float(p_macro), 4),
            "macro_recall_3class": round(float(r_macro), 4),
            "macro_f1_3class": round(float(f1_macro), 4),
            "confusion_matrix_3class": cm_3.tolist(),
            "binary_ai_detection": {
                "threshold": optimal_threshold,
                "accuracy": round(float(bin_acc), 4),
                "precision": round(float(bin_p), 4),
                "recall": round(float(bin_r), 4),
                "f1_score": round(float(bin_f1), 4),
                "roc_auc": round(float(bin_auc), 4),
                "eer": test_eer,
                "eer_threshold": test_eer_t,
                "fpr": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
                "fnr": round(float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0, 4),
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            },
        },
        "model_comparison": comparison_results,
        "dataset_summary": {
            "train_files": len(train_files),
            "val_files": len(val_files),
            "test_files": len(test_files),
            "train_windows": int(len(y_train)),
            "val_windows": int(len(y_val)),
            "test_windows": int(len(y_test)),
        },
        "training_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    with open(METADATA_OUT, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(os.path.join(app_ml_dir, "voice_model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved calibrated model & metadata to {app_ml_dir}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
