"""
Speaker- and Source-Disjoint Dataset Partitioning for EchoShield.

Prevents speaker memorization and corpus/data leakage between Train, Validation,
and Held-Out Test splits:
  - Human speech is partitioned strictly by speaker/corpus:
      Train: cmu_bdl, cmu_jmk, cmu_clb, asv15_auth
      Val:   cmu_rms
      Test:  cmu_slt, cmu_awb, asv17_auth
  - AI/Spoof speech is partitioned by corpus & TTS index:
      Train: asv15_spoof (first 140), gtts_neural (0..69)
      Val:   asv15_spoof (remaining 49), gtts_neural (70..84)
      Test:  asv17_spoof (all 183 unseen corpus), gtts_neural (85..99)
  - Robocall/IVR is partitioned deterministically by file index:
      Train: 0..179, Val: 180..239, Test: 240..299
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

CLASS_NAMES = ["AI_GENERATED", "ROBOCALL_IVR", "NATURAL_HUMAN"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def assign_sample_metadata(sub_dir: str, filename: str, ivr_index: int = 0) -> Tuple[str, str]:
    """
    Return `(split, speaker_or_source_group)` for a raw audio filename.
    `split` is one of `"train"`, `"val"`, `"test"`.
    """
    if sub_dir == "natural_human":
        if filename.startswith("human_cmu_bdl_") or filename.startswith("human_exp_bdl_"):
            return "train", "cmu_bdl"
        if filename.startswith("human_cmu_jmk_"):
            return "train", "cmu_jmk"
        if filename.startswith("human_cmu_clb_"):
            return "train", "cmu_clb"
        if filename.startswith("human_asv15_"):
            return "train", "asv15_auth"
        if filename.startswith("human_cmu_rms_"):
            return "val", "cmu_rms"
        if filename.startswith("human_cmu_slt_") or filename.startswith("human_exp_slt_"):
            return "test", "cmu_slt"
        if filename.startswith("human_cmu_awb_"):
            return "test", "cmu_awb"
        if filename.startswith("human_asv_"):
            return "test", "asv17_auth"
        return "test", "human_other"

    if sub_dir == "ai_generated":
        if filename.startswith("ai_neural_"):
            try:
                idx = int(filename.split("_")[2])
            except (IndexError, ValueError):
                idx = 0
            if idx < 70:
                return "train", "gtts_train"
            if idx < 85:
                return "val", "gtts_val"
            return "test", "gtts_test"
        if filename.startswith("ai_E10"):
            # ASVspoof 2015 spoofed utterances: deterministic index split via hash-free sorted position handled in caller
            return "asv15_spoof", "asv15_spoof"
        if filename.startswith("ai_E_"):
            return "test", "asv17_spoof"
        return "test", "ai_other"

    if sub_dir == "robocall_ivr":
        if ivr_index < 180:
            return "train", "freeswitch_ivr"
        if ivr_index < 240:
            return "val", "freeswitch_ivr"
        return "test", "freeswitch_ivr"

    return "test", "unknown"


def build_disjoint_splits(data_raw_dir: str) -> Dict[str, List[Dict[str, object]]]:
    """
    Scan `data_raw_dir` and return deterministic speaker/source-disjoint splits:
        {"train": [...], "val": [...], "test": [...]}
    Each entry is:
        {"path": str, "filename": str, "label_idx": int, "label_name": str, "is_ai": int, "group": str}
    """
    splits: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}

    dir_specs = [
        ("ai_generated", "AI_GENERATED", 1),
        ("robocall_ivr", "ROBOCALL_IVR", 0),
        ("natural_human", "NATURAL_HUMAN", 0),
    ]

    for sub_dir, label_name, is_ai in dir_specs:
        dir_path = os.path.join(data_raw_dir, sub_dir)
        if not os.path.exists(dir_path):
            continue

        files = sorted(f for f in os.listdir(dir_path) if f.lower().endswith(".wav"))
        asv15_counter = 0

        for idx, fname in enumerate(files):
            split, group = assign_sample_metadata(sub_dir, fname, ivr_index=idx)
            if split == "asv15_spoof":
                split = "train" if asv15_counter < 140 else "val"
                asv15_counter += 1

            splits[split].append({
                "path": os.path.join(dir_path, fname),
                "filename": fname,
                "label_idx": CLASS_TO_IDX[label_name],
                "label_name": label_name,
                "is_ai": is_ai,
                "group": group,
            })

    return splits
