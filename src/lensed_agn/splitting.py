"""Deterministic object-level splitting with persistable split manifests."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def object_train_test_split(frame: pd.DataFrame, *, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one-row-per-object data after canonical ID sorting, never by bands."""
    if frame["object_id"].duplicated().any():
        raise ValueError("Object split requires exactly one row per object_id")
    ordered = frame.sort_values("object_id", kind="mergesort").reset_index(drop=True)
    train, test = train_test_split(ordered, test_size=test_size, random_state=seed, stratify=ordered["target"])
    if set(train["object_id"]) & set(test["object_id"]):
        raise RuntimeError("Object leakage detected between train and test splits")
    return train.copy(), test.copy()


def split_manifest(train: pd.DataFrame, test: pd.DataFrame, *, validation: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a portable list of object IDs, target, and partition."""
    pieces = [train.loc[:, ["object_id", "target"]].assign(split="train"), test.loc[:, ["object_id", "target"]].assign(split="test")]
    if validation is not None:
        pieces.insert(1, validation.loc[:, ["object_id", "target"]].assign(split="validation"))
    result = pd.concat(pieces, ignore_index=True).sort_values(["split", "object_id"], kind="mergesort")
    if result["object_id"].duplicated().any():
        raise RuntimeError("Split manifest contains an object in multiple partitions")
    return result
