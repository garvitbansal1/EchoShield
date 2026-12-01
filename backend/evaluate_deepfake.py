"""
EchoShield Deepfake Detector Evaluation Script.

Evaluates the configured deepfake detector on a labeled held-out dataset
containing REAL/bonafide audio and AI-generated/spoof audio using the exact
production inference pipeline (`deepfake_detector._deepfake_detection_sync`).

Computes and saves:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC-AUC
  - Confusion Matrix (TN, FP, FN, TP)
  - False-Positive Rate (FPR)
  - False-Negative Rate (FNR)
  - Equal Error Rate (EER) and EER threshold
  - Per-source / per-speaker group breakdown

Usage:
  python backend/evaluate_deepfake.py
  python backend/evaluate_deepfake.py --split test --model-path backend/app/ml/voice_classifier.pkl
  python backend/evaluate_deepfake.py --split val --tune-threshold
"""

from __future__ import annotations

import os
import sys
import json
import time
import argparse
import logging
from typing import Dict, Any, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_TRAIN_DIR = os.path.join(_THIS_DIR, "ml_training")
for p in (_THIS_DIR, _TRAIN_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_splits import build_disjoint_splits  # noqa: E402
import app.services.deepfake_detector as df_detector  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER) and corresponding score threshold from ROC curve.
    EER is the point where False Positive Rate (FPR) == False Negative Rate (FNR = 1 - TPR).
    """
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    diff = np.abs(fpr - fnr)
    idx = int(np.argmin(diff))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    eer_thresh = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 0.5
    return round(eer, 4), round(max(0.0, min(1.0, eer_thresh)), 4)


def find_optimal_f1_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float]:
    """Sweep candidate thresholds on validation scores to maximize binary F1-score."""
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.10, 0.90, 81):
        preds = (y_scores >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return round(best_t, 4), round(best_f1, 4)


def compute_binary_metrics(y_true: np.ndarray, y_scores: np.ndarray, threshold: float) -> Dict[str, Any]:
    """Compute full suite of binary spoof-detection metrics at a fixed threshold."""
    preds = (y_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_scores)) if len(np.unique(y_true)) >= 2 else 0.0
    eer, eer_threshold = compute_eer(y_true, y_scores)

    return {
        "threshold": round(float(threshold), 4),
        "samples": int(len(y_true)),
        "positive_spoof_samples": int(np.sum(y_true == 1)),
        "negative_bonafide_samples": int(np.sum(y_true == 0)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": {
            "labels": ["BONAFIDE_OR_NON_AI (0)", "AI_SPOOF (1)"],
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def evaluate_split(
    model_path: str,
    data_raw_dir: str,
    split: str = "test",
    threshold_override: float | None = None,
    include_ivr_as_negative: bool = False,
) -> Dict[str, Any]:
    """Run end-to-end inference evaluation on a speaker/source-disjoint split."""
    if model_path:
        os.environ["DEEPFAKE_MODEL_PATH"] = model_path
    elif "DEEPFAKE_MODEL_PATH" in os.environ:
        del os.environ["DEEPFAKE_MODEL_PATH"]

    if threshold_override is not None:
        os.environ["DEEPFAKE_THRESHOLD"] = str(threshold_override)
    elif "DEEPFAKE_THRESHOLD" in os.environ:
        del os.environ["DEEPFAKE_THRESHOLD"]

    df_detector.reset_detector_cache()
    _, is_verified = df_detector._get_model_status()
    if not is_verified:
        raise RuntimeError(
            f"Deepfake detector is UNVERIFIED (model_path='{model_path}'). "
            "Provide a valid trained checkpoint to run evaluation."
        )

    active_threshold = df_detector.get_deepfake_threshold(df_detector._MODEL_META)
    splits = build_disjoint_splits(data_raw_dir)
    records = splits.get(split, [])
    if not include_ivr_as_negative:
        records = [r for r in records if r["label_name"] in ("AI_GENERATED", "NATURAL_HUMAN")]

    if not records:
        raise RuntimeError(f"No evaluation records found in split='{split}' at {data_raw_dir}")

    y_true: List[int] = []
    y_scores: List[float] = []
    groups: List[str] = []
    skipped = 0

    for item in records:
        path = str(item["path"])
        try:
            with open(path, "rb") as f:
                audio_bytes = f.read()
            res = df_detector._deepfake_detection_sync(path, audio_bytes)
            if res.get("status") in ("invalid_audio", "silent_audio", "error"):
                skipped += 1
                continue
            y_true.append(int(item["is_ai"]))
            y_scores.append(float(res["deepfake_confidence"]))
            groups.append(str(item["group"]))
        except Exception as e:
            logger.warning(f"Skipping {path}: {e}")
            skipped += 1

    y_true_arr = np.asarray(y_true, dtype=int)
    y_scores_arr = np.asarray(y_scores, dtype=float)
    groups_arr = np.asarray(groups)

    metrics = compute_binary_metrics(y_true_arr, y_scores_arr, threshold=active_threshold)
    f1_opt_t, f1_opt_val = find_optimal_f1_threshold(y_true_arr, y_scores_arr)

    group_breakdown: Dict[str, Dict[str, Any]] = {}
    for g in sorted(set(groups)):
        m = groups_arr == g
        g_true = y_true_arr[m]
        g_scores = y_scores_arr[m]
        g_preds = (g_scores >= active_threshold).astype(int)
        group_breakdown[g] = {
            "samples": int(np.sum(m)),
            "true_label": int(g_true[0]) if len(np.unique(g_true)) == 1 else "mixed",
            "mean_spoof_score": round(float(np.mean(g_scores)), 4),
            "accuracy_at_threshold": round(float(accuracy_score(g_true, g_preds)), 4),
        }

    return {
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": split,
        "include_ivr_as_negative": include_ivr_as_negative,
        "model_name": df_detector._MODEL_NAME,
        "model_backend": df_detector._MODEL_BACKEND,
        "model_path": os.path.relpath(model_path, os.path.abspath(os.path.join(_THIS_DIR, ".."))) if model_path else "none",
        "detector_status": "verified",
        "skipped_samples": skipped,
        "metrics": metrics,
        "threshold_analysis": {
            "active_threshold": active_threshold,
            "eer_threshold": metrics["eer_threshold"],
            "f1_optimal_threshold_on_split": f1_opt_t,
            "f1_at_optimal_threshold": f1_opt_val,
        },
        "group_breakdown": group_breakdown,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate EchoShield Deepfake Detector")
    parser.add_argument(
        "--model-path",
        default=os.path.join(_THIS_DIR, "app", "ml", "voice_classifier.pkl"),
        help="Path to trained deepfake model checkpoint (.pkl, .pt, .pth)",
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.join(_THIS_DIR, "ml_training", "data", "raw"),
        help="Path to raw labeled audio directory",
    )
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Disjoint split to evaluate")
    parser.add_argument("--threshold", type=float, default=None, help="Optional threshold override")
    parser.add_argument("--include-ivr", action="store_true", help="Include robocall_ivr as negative (0) samples")
    parser.add_argument(
        "--output",
        default=os.path.join(_THIS_DIR, "evaluation_results.json"),
        help="Output JSON path for reproducible evaluation report",
    )
    args = parser.parse_args()

    report = evaluate_split(
        model_path=args.model_path,
        data_raw_dir=args.data_dir,
        split=args.split,
        threshold_override=args.threshold,
        include_ivr_as_negative=args.include_ivr,
    )

    m = report["metrics"]
    cm = m["confusion_matrix"]
    print("\n" + "=" * 64)
    print(f"EchoShield Deepfake Evaluation ({report['split'].upper()} split - Speaker/Source Disjoint)")
    print("=" * 64)
    print(f"Model:              {report['model_name']} ({report['model_backend']})")
    print(f"Samples:            {m['samples']} (Spoof={m['positive_spoof_samples']}, Bonafide={m['negative_bonafide_samples']})")
    print(f"Threshold:          {m['threshold']:.4f}")
    print(f"Accuracy:           {m['accuracy']*100:.2f}%")
    print(f"Precision:          {m['precision']*100:.2f}%")
    print(f"Recall:             {m['recall']*100:.2f}%")
    print(f"F1-Score:           {m['f1_score']*100:.2f}%")
    print(f"ROC-AUC:            {m['roc_auc']:.4f}")
    print(f"EER:                {m['eer']*100:.2f}% (at threshold {m['eer_threshold']:.4f})")
    print(f"False Positive Rate:{m['false_positive_rate']*100:.2f}%")
    print(f"False Negative Rate:{m['false_negative_rate']*100:.2f}%")
    print(f"Confusion Matrix:   TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}")
    print("\nPer-Source / Per-Speaker Breakdown:")
    for g, g_info in report["group_breakdown"].items():
        print(
            f"  - {g:<18} n={g_info['samples']:<4} label={g_info['true_label']} "
            f"mean_score={g_info['mean_spoof_score']:.4f} acc={g_info['accuracy_at_threshold']*100:.1f}%"
        )
    print("=" * 64)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
