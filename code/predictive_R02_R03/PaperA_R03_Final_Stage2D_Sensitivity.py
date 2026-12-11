#!/usr/bin/env python3
"""Paper A R03 final Stage2D integrity sensitivity.

This is a separately versioned post-audit sensitivity. It does NOT replace or
modify the frozen R02 Stage2D inference or prediction-interval results.

Inputs:
  * Frozen Stage2B pair records and Stage2C saved OOF predictions (15 cells).
  * P2 SHA256-grouped corrected OOF predictions (8 affected cells).
  * Frozen SHA256 dataset manifest, Stage2D scripts, locks, results and arrays.

Six sensitivity combinations:
  * record_weighted x image_id bootstrap
  * record_weighted x sha256 bootstrap       [principal corrected sensitivity]
  * inverse_multiplicity x image_id bootstrap
  * inverse_multiplicity x sha256 bootstrap
  * equal_sha x image_id bootstrap
  * equal_sha x sha256 bootstrap

The image-ID bootstrap is a historical/non-hash-aware comparator. The
SHA256 bootstrap is the dependence-aware primary sensitivity. The equal-SHA
LOW25 estimand is the unweighted mean of within-hash LOW25 record means among
hashes with at least one frozen LOW25 record. The inverse-multiplicity
estimand uses the P2 rule w=1/(number of image IDs sharing the SHA256 hash),
which is not the same as equal-SHA weighting for LOW25.

All analyses are CPU-only and write only to a new output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import t

PACKAGE = "PAPER_A_EVIDENCE_PACKAGE_V2"
P2_REL = Path("PAPER_A_DERIVED_WORKSPACE/R03_P2_BATCH_CLOSURE_20261115_01")
P2_RUNNER = Path("PaperA_R03_P2_Batch_Closure.py")
P2_EXPECTED_SHA = "8ce586b2d9a8daef88b7e2cb5817918d49ca1adc29a37e53b7fa372ab3ffbbf6"
STAGE2D_SCRIPT = Path("scripts/stage2d_cluster_inference.py")
STAGE2D_EXPECTED_SHA = "71cdc1929499445c5c2addab5330f93c34b8817d7038bc989b41e7daaa18c44f"
STAGE2D_LOCK = Path("stage2d_inference_lock_v1.json")
STAGE2D_LOCK_SHA = "deb98cfca0255f85780feae73bc2d9c9175648f9b100593c2957f6b5d974de3c"
PI_SCRIPT = Path("scripts/stage2d_prediction_interval.py")
PI_EXPECTED_SHA = "96e19b16a7900987bb8880560965ecf56b1e5e6ff01890a218f4598527faaf92"
PI_LOCK = Path("stage2d_prediction_interval_lock_v1.json")
PI_LOCK_SHA = "d0146b4a168e4c898e2ebe704f6a796c4026ca5ed69092eeb06766db06eaaeed"

PAIR_REL = Path("01_primary_evidence/02_label_grounded_pair_records/stage2b_label_grounded")
OOF_REL = Path("01_primary_evidence/03_oof_incremental_prediction/stage2c_oof_m0_vs_mcv")
HASH_MANIFEST_REL = Path("03_provenance/dataset_integrity/cross_dataset/cross_dataset_perceptual_hash_manifest.csv")
ROOT_MANIFEST_REL = Path("00_manifest/ROOT_FILE_MANIFEST_SHA256_V2.txt")

CONFIG_TARGETS = {
    "D3FER_AffectNet": ["rafdb", "fer2013", "expw"],
    "FERMam_AffectNet": ["rafdb", "fer2013", "expw"],
    "FERMam_RAF": ["affectnet7", "fer2013", "expw"],
    "POSTERPP_AffectNet": ["rafdb", "fer2013", "expw"],
    "POSTERPP_RAF": ["affectnet7", "fer2013", "expw"],
}
TARGET_META = {
    "rafdb": ("RAF-DB", "test"),
    "fer2013": ("FER2013", "val"),
    "expw": ("ExpW", "test"),
    "affectnet7": ("AffectNet", "val"),
}
AFFECTED_CELLS = {
    "D3FER_AffectNet__fer2013", "D3FER_AffectNet__rafdb",
    "FERMam_AffectNet__fer2013", "FERMam_AffectNet__rafdb",
    "FERMam_RAF__fer2013",
    "POSTERPP_AffectNet__fer2013", "POSTERPP_AffectNet__rafdb",
    "POSTERPP_RAF__fer2013",
}
WEIGHTINGS = ["record_weighted", "inverse_multiplicity", "equal_sha"]
BOOTSTRAPS = ["image_id", "sha256"]
ENDPOINTS = ["all", "low25"]
EPS = 1e-15
ALPHA = 0.05


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_seed(*parts) -> int:
    s = "|".join(str(x) for x in parts)
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:4], "little", signed=False)


def logloss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def parse_sha_manifest(path: Path) -> dict[str, str]:
    entries = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            continue
        entries[parts[1].lstrip("./").replace("\\", "/")] = parts[0].lower()
    return entries


def verify_hash(path: Path, expected: str, label: str) -> dict:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"{label} SHA256 mismatch: expected={expected}, actual={actual}, path={path}")
    return {"label": label, "path": str(path), "sha256": actual, "status": "PASS"}


def verify_p2_checksums(p2_dir: Path) -> list[dict]:
    sums_path = p2_dir / "OUTPUT_SHA256SUMS.txt"
    if not sums_path.is_file():
        raise FileNotFoundError(sums_path)
    rows = []
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+(.+)$", line.strip())
        if not m:
            raise RuntimeError(f"Malformed P2 checksum row: {line!r}")
        expected, rel = m.groups()
        path = p2_dir / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"P2 output checksum mismatch: {rel}; expected={expected}; actual={actual}")
        rows.append({"path": rel, "sha256": actual, "status": "PASS"})
    if len(rows) != 17:
        raise RuntimeError(f"Expected 17 P2 output checksum rows, found {len(rows)}")
    return rows


def verify_root_manifest(pkg: Path, required_relpaths: list[Path]) -> list[dict]:
    entries = parse_sha_manifest(pkg / ROOT_MANIFEST_REL)
    rows = []
    for rel in required_relpaths:
        key = rel.as_posix()
        expected = entries.get(key)
        if expected is None:
            raise RuntimeError(f"Required input is absent from frozen root manifest: {key}")
        path = pkg / rel
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Frozen root-manifest mismatch: {key}; expected={expected}; actual={actual}")
        rows.append({"path": key, "sha256": actual, "status": "ROOT_MANIFEST_MATCH"})
    return rows


def target_manifest(manifest: pd.DataFrame, target: str) -> pd.DataFrame:
    dataset, split = TARGET_META[target]
    x = manifest[
        (manifest["dataset"].astype(str) == dataset)
        & (manifest["split"].astype(str) == split)
        & (manifest["split_role"].astype(str).str.lower() == "eval")
    ].copy()
    if x.empty:
        raise RuntimeError(f"No target-evaluation manifest rows for {target}: {dataset}/{split}")
    x["basename"] = x["absolute_path"].astype(str).map(lambda s: Path(s).name)
    if x["basename"].duplicated().any():
        n = int(x["basename"].duplicated(keep=False).sum())
        raise RuntimeError(f"Non-unique target-evaluation basenames for {target}: {n}")
    if x["sha256"].isna().any():
        raise RuntimeError(f"Missing SHA256 values in target manifest for {target}")
    return x[["basename", "sha256", "label", "absolute_path"]].copy()


def image_hash_fold_audit(frame: pd.DataFrame, fold_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = frame.copy()
    work["low_delta"] = np.where(work["low25"].astype(bool), work["delta_current"], 0.0)
    image = work.groupby("image_id", sort=False, as_index=False).agg(
        sha256=("sha256", "first"),
        fold=(fold_col, "first"),
        n_pair_records=("pair_id", "size"),
        all_sum=("delta_current", "sum"),
        all_n=("delta_current", "size"),
        low_sum=("low_delta", "sum"),
        low_n=("low25", "sum"),
    )
    if image["n_pair_records"].nunique() != 1 or int(image["n_pair_records"].iloc[0]) != 6:
        raise RuntimeError("Expected exactly six pair records per image")
    hash_table = image.groupby("sha256", sort=False, as_index=False).agg(
        n_image_ids=("image_id", "nunique"),
        n_folds=("fold", "nunique"),
        fold_values=("fold", lambda s: ",".join(map(str, sorted(set(map(int, s)))))),
        all_sum=("all_sum", "sum"),
        all_n=("all_n", "sum"),
        low_sum=("low_sum", "sum"),
        low_n=("low_n", "sum"),
    )
    return image, hash_table


def build_cell_frame(root: Path, pkg: Path, manifest: pd.DataFrame, config: str, target: str,
                     p2_dir: Path) -> tuple[pd.DataFrame, dict]:
    stem = f"{config}__{target}"
    pair_path = pkg / PAIR_REL / f"{stem}_label_grounded_pairs.csv.gz"
    oof_path = pkg / OOF_REL / f"{stem}_oof_predictions.csv.gz"
    if not pair_path.is_file() or not oof_path.is_file():
        raise FileNotFoundError(f"Missing Stage2B/Stage2C source for {stem}")

    pair = pd.read_csv(pair_path)
    oof = pd.read_csv(oof_path)
    keys = ["image_id", "pair_id"]
    if pair.duplicated(keys).any() or oof.duplicated(keys).any():
        raise RuntimeError(f"{stem}: image_id/pair_id keys are not unique")
    if len(pair) != len(oof):
        raise RuntimeError(f"{stem}: Stage2B/Stage2C row-count mismatch {len(pair)} != {len(oof)}")

    required_pair = set(keys + ["path", "fold", "pair_error", "low25"])
    required_oof = set(keys + ["path", "fold", "pair_error", "low25", "p_error_m0_oof", "p_error_mcv_oof", "delta_logloss_mcv_minus_m0"])
    if required_pair - set(pair.columns):
        raise RuntimeError(f"{stem}: missing pair columns {sorted(required_pair-set(pair.columns))}")
    if required_oof - set(oof.columns):
        raise RuntimeError(f"{stem}: missing OOF columns {sorted(required_oof-set(oof.columns))}")

    pair["basename"] = pair["path"].astype(str).map(lambda s: Path(s).name)
    em = target_manifest(manifest, target)
    pair = pair.merge(em[["basename", "sha256", "label"]], on="basename", how="left", validate="many_to_one")
    if pair["sha256"].isna().any():
        raise RuntimeError(f"{stem}: {int(pair.sha256.isna().sum())} Stage2B rows did not map to target SHA manifest")

    # Preserve the original Stage2C row order while aligning Stage2B and hash metadata.
    pair_meta = pair[keys + ["path", "fold", "pair_error", "low25", "sha256"]].copy()
    oof = oof.copy()
    oof["_row_order"] = np.arange(len(oof))
    aligned = oof.merge(pair_meta, on=keys, how="left", suffixes=("_oof", "_pair"),
                        validate="one_to_one", indicator=True, sort=False)
    aligned = aligned.sort_values("_row_order", kind="stable").reset_index(drop=True)
    if not aligned["_merge"].eq("both").all():
        raise RuntimeError(f"{stem}: OOF-to-pair keyed alignment incomplete")
    for a, b, label in [
        ("fold_oof", "fold_pair", "fold"),
        ("pair_error_oof", "pair_error_pair", "pair_error"),
        ("low25_oof", "low25_pair", "low25"),
        ("path_oof", "path_pair", "path"),
    ]:
        if label == "low25":
            mismatch = int((aligned[a].astype(bool) != aligned[b].astype(bool)).sum())
        elif label == "pair_error":
            mismatch = int((pd.to_numeric(aligned[a]) != pd.to_numeric(aligned[b])).sum())
        else:
            mismatch = int((aligned[a].astype(str) != aligned[b].astype(str)).sum())
        if mismatch:
            raise RuntimeError(f"{stem}: {mismatch} Stage2B/Stage2C {label} mismatches")

    y = pd.to_numeric(aligned["pair_error_oof"], errors="raise").to_numpy(dtype=np.int64)
    low = aligned["low25_oof"].astype(bool).to_numpy()
    p0_orig = pd.to_numeric(aligned["p_error_m0_oof"], errors="raise").to_numpy(dtype=np.float64)
    p1_orig = pd.to_numeric(aligned["p_error_mcv_oof"], errors="raise").to_numpy(dtype=np.float64)
    if not (np.isfinite(p0_orig).all() and np.isfinite(p1_orig).all()):
        raise RuntimeError(f"{stem}: non-finite original OOF probabilities")
    if ((p0_orig < 0) | (p0_orig > 1) | (p1_orig < 0) | (p1_orig > 1)).any():
        raise RuntimeError(f"{stem}: original OOF probability outside [0,1]")

    original_delta_recalc = logloss_rows(y, p1_orig) - logloss_rows(y, p0_orig)
    original_delta_saved = pd.to_numeric(aligned["delta_logloss_mcv_minus_m0"], errors="raise").to_numpy(dtype=np.float64)
    original_delta_maxdiff = float(np.max(np.abs(original_delta_recalc - original_delta_saved)))
    if original_delta_maxdiff > 1e-12:
        raise RuntimeError(f"{stem}: original saved log-loss delta reconstruction failed: {original_delta_maxdiff}")

    p2_path = p2_dir / "stage2c_corrected_oof" / f"{stem}_sha256_grouped_oof.csv.gz"
    affected = stem in AFFECTED_CELLS
    if affected:
        if not p2_path.is_file():
            raise FileNotFoundError(f"Affected cell lacks P2 corrected OOF: {p2_path}")
        p2 = pd.read_csv(p2_path)
        if p2.duplicated(keys).any() or len(p2) != len(aligned):
            raise RuntimeError(f"{stem}: P2 corrected OOF keys/row count invalid")
        p2_keep = keys + ["sha256", "fold", "pair_error", "low25", "fold_original", "fold_corrected",
                          "p_error_m0_original_saved_oof", "p_error_mcv_original_saved_oof",
                          "p_error_m0_sha256_grouped_oof", "p_error_mcv_sha256_grouped_oof"]
        if set(p2_keep) - set(p2.columns):
            raise RuntimeError(f"{stem}: P2 corrected OOF missing columns {sorted(set(p2_keep)-set(p2.columns))}")
        p2_small = p2[p2_keep].rename(columns={
            "sha256": "sha256_p2", "fold": "fold_p2", "pair_error": "pair_error_p2", "low25": "low25_p2"
        })
        aligned = aligned.merge(p2_small, on=keys, how="left", validate="one_to_one", sort=False)
        if aligned["sha256_p2"].isna().any():
            raise RuntimeError(f"{stem}: missing P2 SHA values after keyed alignment")
        if not aligned["sha256"].astype(str).eq(aligned["sha256_p2"].astype(str)).all():
            raise RuntimeError(f"{stem}: P2 SHA values disagree with frozen target manifest")
        if not np.array_equal(pd.to_numeric(aligned["fold_p2"], errors="raise").to_numpy(),
                              pd.to_numeric(aligned["fold_oof"], errors="raise").to_numpy()):
            raise RuntimeError(f"{stem}: P2 original fold column disagrees with frozen OOF fold")
        if not np.array_equal(pd.to_numeric(aligned["pair_error_p2"], errors="raise").to_numpy(),
                              pd.to_numeric(aligned["pair_error_oof"], errors="raise").to_numpy()):
            raise RuntimeError(f"{stem}: P2 pair_error differs from frozen OOF")
        if not np.array_equal(aligned["low25_p2"].astype(bool).to_numpy(), aligned["low25_oof"].astype(bool).to_numpy()):
            raise RuntimeError(f"{stem}: P2 LOW25 membership differs from frozen Stage2B/Stage2C")
        if not np.array_equal(pd.to_numeric(aligned["fold_original"], errors="raise").to_numpy(),
                              pd.to_numeric(aligned["fold_oof"], errors="raise").to_numpy()):
            raise RuntimeError(f"{stem}: P2 original folds disagree with frozen OOF folds")
        p0_saved = pd.to_numeric(aligned["p_error_m0_original_saved_oof"], errors="raise").to_numpy(float)
        p1_saved = pd.to_numeric(aligned["p_error_mcv_original_saved_oof"], errors="raise").to_numpy(float)
        if max(float(np.max(np.abs(p0_saved-p0_orig))), float(np.max(np.abs(p1_saved-p1_orig)))) > 1e-14:
            raise RuntimeError(f"{stem}: P2 did not preserve frozen original OOF probabilities")
        p0_current = pd.to_numeric(aligned["p_error_m0_sha256_grouped_oof"], errors="raise").to_numpy(float)
        p1_current = pd.to_numeric(aligned["p_error_mcv_sha256_grouped_oof"], errors="raise").to_numpy(float)
        fold_current = pd.to_numeric(aligned["fold_corrected"], errors="raise").to_numpy(dtype=np.int64)
        sha_values = aligned["sha256"].astype(str).to_numpy()
        fold_original = pd.to_numeric(aligned["fold_oof"], errors="raise").to_numpy(dtype=np.int64)
        crossfold_original = int((pd.DataFrame({"sha": sha_values, "fold": fold_original})
                                  .groupby("sha").fold.nunique().gt(1)).sum())
        crossfold_corrected = int((pd.DataFrame({"sha": sha_values, "fold": fold_current})
                                   .groupby("sha").fold.nunique().gt(1)).sum())
        if crossfold_corrected != 0:
            raise RuntimeError(f"{stem}: P2 corrected folds retain {crossfold_corrected} cross-fold SHA groups")
    else:
        p0_current, p1_current = p0_orig.copy(), p1_orig.copy()
        fold_current = pd.to_numeric(aligned["fold_oof"], errors="raise").to_numpy(dtype=np.int64)
        sha_values = aligned["sha256"].astype(str).to_numpy()
        fold_original = fold_current.copy()
        crossfold_original = int((pd.DataFrame({"sha": sha_values, "fold": fold_original})
                                  .groupby("sha").fold.nunique().gt(1)).sum())
        crossfold_corrected = crossfold_original
        if crossfold_original != 0:
            raise RuntimeError(f"{stem}: unaffected cell has {crossfold_original} cross-fold SHA groups; P2 affected-cell set is incomplete")

    if not (np.isfinite(p0_current).all() and np.isfinite(p1_current).all()):
        raise RuntimeError(f"{stem}: non-finite current OOF probabilities")
    delta_current = logloss_rows(y, p1_current) - logloss_rows(y, p0_current)
    current = pd.DataFrame({
        "image_id": aligned["image_id"].astype(str),
        "pair_id": aligned["pair_id"].astype(str),
        "sha256": sha_values,
        "fold_original": fold_original,
        "fold_analysis": fold_current,
        "pair_error": y,
        "low25": low,
        "delta_original": original_delta_recalc,
        "delta_current": delta_current,
    })
    if current.groupby("image_id").sha256.nunique().gt(1).any():
        raise RuntimeError(f"{stem}: image_id maps to multiple SHA256 hashes")
    if current.groupby("image_id").fold_analysis.nunique().gt(1).any():
        raise RuntimeError(f"{stem}: pair records for one image have inconsistent analysis folds")

    image, hash_table = image_hash_fold_audit(current, "fold_analysis")
    if int((hash_table.n_folds > 1).sum()) != 0:
        raise RuntimeError(f"{stem}: analysis folds split a SHA256 group")
    if set(pd.to_numeric(image.fold, errors="raise").astype(int).unique()) - {0, 1, 2, 3, 4}:
        raise RuntimeError(f"{stem}: analysis fold outside 0..4")

    expected_cross = 14 if target == "fer2013" else 1 if target == "rafdb" else 0
    if crossfold_original != expected_cross:
        raise RuntimeError(f"{stem}: original cross-fold SHA groups {crossfold_original}, expected {expected_cross}")
    if stem in AFFECTED_CELLS and crossfold_corrected != 0:
        raise RuntimeError(f"{stem}: corrected cross-fold groups are nonzero")

    audit = {
        "cell": stem,
        "config": config,
        "target": target,
        "records": int(len(current)),
        "images": int(image.image_id.nunique()),
        "unique_sha256": int(hash_table.sha256.nunique()),
        "same_fold_duplicate_sha_groups": int(((hash_table.n_image_ids > 1) & (hash_table.n_folds == 1)).sum()),
        "cross_fold_sha_groups_original": crossfold_original,
        "cross_fold_sha_groups_analysis": crossfold_corrected,
        "affected_by_P2": bool(affected),
        "original_delta_reconstruction_max_abs": original_delta_maxdiff,
        "unmatched_manifest_rows": 0,
        "pair_OOF_key_alignment": "PASS",
        "six_pair_records_per_image": "PASS",
        "LOW25_membership_preserved": "PASS",
        "SHA256_fold_integrity": "PASS",
    }
    return current, audit


def make_tables(frame: pd.DataFrame) -> dict:
    image, hashes = image_hash_fold_audit(frame, "fold_analysis")
    # Keep first-seen image and hash order, matching the frozen file ordering.
    hash_order = hashes["sha256"].astype(str).tolist()
    hash_index = {h: i for i, h in enumerate(hash_order)}
    image_hash_idx = image["sha256"].astype(str).map(hash_index).to_numpy(dtype=np.int64)

    n_ids_by_hash = image.groupby("sha256", sort=False).image_id.nunique().to_dict()
    inv_factor = image["sha256"].map(lambda h: 1.0 / float(n_ids_by_hash[h])).to_numpy(dtype=np.float64)

    image_all_sum = image["all_sum"].to_numpy(dtype=np.float64)
    image_all_n = image["all_n"].to_numpy(dtype=np.float64)
    image_low_sum = image["low_sum"].to_numpy(dtype=np.float64)
    image_low_n = image["low_n"].to_numpy(dtype=np.float64)

    image_inv_all_sum = image_all_sum * inv_factor
    image_inv_all_n = image_all_n * inv_factor
    image_inv_low_sum = image_low_sum * inv_factor
    image_inv_low_n = image_low_n * inv_factor

    hash_all_sum = hashes["all_sum"].to_numpy(dtype=np.float64)
    hash_all_n = hashes["all_n"].to_numpy(dtype=np.float64)
    hash_low_sum = hashes["low_sum"].to_numpy(dtype=np.float64)
    hash_low_n = hashes["low_n"].to_numpy(dtype=np.float64)
    hash_inv_all_sum = hashes["sha256"].map(
        pd.Series(image_inv_all_sum, index=image.sha256).groupby(level=0).sum().to_dict()
    ).to_numpy(dtype=np.float64)
    hash_inv_all_n = hashes["sha256"].map(
        pd.Series(image_inv_all_n, index=image.sha256).groupby(level=0).sum().to_dict()
    ).to_numpy(dtype=np.float64)
    hash_inv_low_sum = hashes["sha256"].map(
        pd.Series(image_inv_low_sum, index=image.sha256).groupby(level=0).sum().to_dict()
    ).to_numpy(dtype=np.float64)
    hash_inv_low_n = hashes["sha256"].map(
        pd.Series(image_inv_low_n, index=image.sha256).groupby(level=0).sum().to_dict()
    ).to_numpy(dtype=np.float64)

    image_all_mean = image_all_sum / image_all_n
    image_low_mean = np.divide(image_low_sum, image_low_n, out=np.full_like(image_low_sum, np.nan), where=image_low_n > 0)
    hash_all_mean = hash_all_sum / hash_all_n
    hash_low_mean = np.divide(hash_low_sum, hash_low_n, out=np.full_like(hash_low_sum, np.nan), where=hash_low_n > 0)

    duplicate_hash_members = [np.asarray(ix, dtype=np.int64)
                              for ix in image.groupby("sha256", sort=False).indices.values()
                              if len(ix) > 1]

    point = {
        "record_weighted": {
            "all": float(image_all_sum.sum() / image_all_n.sum()),
            "low25": float(image_low_sum.sum() / image_low_n.sum()),
        },
        "inverse_multiplicity": {
            "all": float(image_inv_all_sum.sum() / image_inv_all_n.sum()),
            "low25": float(image_inv_low_sum.sum() / image_inv_low_n.sum()),
        },
        "equal_sha": {
            "all": float(hash_all_mean.mean()),
            "low25": float(np.nanmean(hash_low_mean)),
        },
    }
    if image_low_n.sum() <= 0 or hash_low_n.sum() <= 0 or np.isnan(hash_low_mean).all():
        raise RuntimeError("LOW25 endpoint is empty")

    return {
        "image": image,
        "hashes": hashes,
        "image_hash_idx": image_hash_idx,
        "duplicate_hash_members": duplicate_hash_members,
        "image_all_sum": image_all_sum,
        "image_all_n": image_all_n,
        "image_low_sum": image_low_sum,
        "image_low_n": image_low_n,
        "image_inv_all_sum": image_inv_all_sum,
        "image_inv_all_n": image_inv_all_n,
        "image_inv_low_sum": image_inv_low_sum,
        "image_inv_low_n": image_inv_low_n,
        "image_all_mean": image_all_mean,
        "image_low_mean": image_low_mean,
        "hash_all_sum": hash_all_sum,
        "hash_all_n": hash_all_n,
        "hash_low_sum": hash_low_sum,
        "hash_low_n": hash_low_n,
        "hash_inv_all_sum": hash_inv_all_sum,
        "hash_inv_all_n": hash_inv_all_n,
        "hash_inv_low_sum": hash_inv_low_sum,
        "hash_inv_low_n": hash_inv_low_n,
        "hash_all_mean": hash_all_mean,
        "hash_low_mean": hash_low_mean,
        "point": point,
    }


def equal_sha_image_bootstrap_batch(sample_idx: np.ndarray, tables: dict) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized equal-SHA estimates after an image-ID bootstrap batch.

    The same image-ID draws are used by the record- and inverse-weighted
    estimators. For equal-SHA, repeated draws of an image contribute repeated
    records within its hash; distinct image IDs sharing a hash are pooled
    before that hash receives one contribution. This is a non-hash-aware
    diagnostic bootstrap, not the primary dependence-aware inference.
    """
    batch, n_images = sample_idx.shape
    present = np.zeros((batch, n_images), dtype=bool)
    row_idx = np.arange(batch)[:, None]
    present[row_idx, sample_idx] = True

    all_num = present @ tables["image_all_mean"]
    all_groups = present.sum(axis=1).astype(np.float64)

    low_present = present & (tables["image_low_n"][None, :] > 0)
    low_means = np.nan_to_num(tables["image_low_mean"], nan=0.0)
    low_num = low_present @ low_means
    low_groups = low_present.sum(axis=1).astype(np.float64)
# Only exact hashes with multiple image IDs need an adjustment. There are
    # very few such groups in these data (none in ExpW/AffectNet7).
    for members in tables["duplicate_hash_members"]:
        counts = np.stack([(sample_idx == int(member)).sum(axis=1) for member in members], axis=1).astype(np.float64)
        selected = counts > 0
        n_selected = selected.sum(axis=1).astype(np.float64)
        if np.any(n_selected > 0):
            all_num -= selected @ tables["image_all_mean"][members]
            den = (counts * tables["image_all_n"][members][None, :]).sum(axis=1)
            num = (counts * tables["image_all_sum"][members][None, :]).sum(axis=1)
            group_mean = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            all_num += group_mean
            all_groups -= np.maximum(n_selected - 1.0, 0.0)

        low_member_mask = tables["image_low_n"][members] > 0
        if np.any(low_member_mask):
            low_members = members[low_member_mask]
            low_counts = counts[:, low_member_mask]
            low_selected = low_counts > 0
            n_low_selected = low_selected.sum(axis=1).astype(np.float64)
            if np.any(n_low_selected > 0):
                low_num -= low_selected @ low_means[low_members]
                den = (low_counts * tables["image_low_n"][low_members][None, :]).sum(axis=1)
                num = (low_counts * tables["image_low_sum"][low_members][None, :]).sum(axis=1)
                group_mean = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
                low_num += group_mean
                low_groups -= np.maximum(n_low_selected - 1.0, 0.0)

    if np.any(all_groups <= 0) or np.any(low_groups <= 0):
        raise RuntimeError("Equal-SHA image bootstrap produced an empty endpoint")
    return all_num / all_groups, low_num / low_groups


def bootstrap_six(frame: pd.DataFrame, tables: dict, config: str, target: str,
                  reps: int, base_seed: int) -> dict:
    """Compute all 3 weighting x 2 sampling-unit variants from paired draws."""
    n_img = len(tables["image_all_sum"])
    n_hash = len(tables["hash_all_sum"])
    rng_img = np.random.default_rng(stable_seed(base_seed, config, target))
    rng_sha = np.random.default_rng(stable_seed(base_seed, "SHA256_CLUSTER", config, target))
    out = {w: {b: {"all": np.empty(reps, dtype=np.float64), "low25": np.empty(reps, dtype=np.float64)}
               for b in BOOTSTRAPS} for w in WEIGHTINGS}

    chunk = 100
    offset = 0
    while offset < reps:
        cur = min(chunk, reps - offset)
        idx_img = rng_img.integers(0, n_img, size=(cur, n_img), endpoint=False)
        idx_sha = rng_sha.integers(0, n_hash, size=(cur, n_hash), endpoint=False)

        # Image-ID bootstrap: one image resample is shared by all estimands/endpoints.
        rec_a_num = tables["image_all_sum"][idx_img].sum(axis=1)
        rec_a_den = tables["image_all_n"][idx_img].sum(axis=1)
        rec_l_num = tables["image_low_sum"][idx_img].sum(axis=1)
        rec_l_den = tables["image_low_n"][idx_img].sum(axis=1)
        inv_a_num = tables["image_inv_all_sum"][idx_img].sum(axis=1)
        inv_a_den = tables["image_inv_all_n"][idx_img].sum(axis=1)
        inv_l_num = tables["image_inv_low_sum"][idx_img].sum(axis=1)
        inv_l_den = tables["image_inv_low_n"][idx_img].sum(axis=1)
        if np.any(rec_l_den <= 0) or np.any(inv_l_den <= 0):
            raise RuntimeError("Image bootstrap LOW25 denominator became zero")
        out["record_weighted"]["image_id"]["all"][offset:offset+cur] = rec_a_num / rec_a_den
        out["record_weighted"]["image_id"]["low25"][offset:offset+cur] = rec_l_num / rec_l_den
        out["inverse_multiplicity"]["image_id"]["all"][offset:offset+cur] = inv_a_num / inv_a_den
        out["inverse_multiplicity"]["image_id"]["low25"][offset:offset+cur] = inv_l_num / inv_l_den
        eq_img_all, eq_img_low = equal_sha_image_bootstrap_batch(idx_img, tables)
        out["equal_sha"]["image_id"]["all"][offset:offset+cur] = eq_img_all
        out["equal_sha"]["image_id"]["low25"][offset:offset+cur] = eq_img_low

        # SHA256 bootstrap: each draw selects a complete exact-content group.
        sha_rec_a_num = tables["hash_all_sum"][idx_sha].sum(axis=1)
        sha_rec_a_den = tables["hash_all_n"][idx_sha].sum(axis=1)
        sha_rec_l_num = tables["hash_low_sum"][idx_sha].sum(axis=1)
        sha_rec_l_den = tables["hash_low_n"][idx_sha].sum(axis=1)
        sha_inv_a_num = tables["hash_inv_all_sum"][idx_sha].sum(axis=1)
        sha_inv_a_den = tables["hash_inv_all_n"][idx_sha].sum(axis=1)
        sha_inv_l_num = tables["hash_inv_low_sum"][idx_sha].sum(axis=1)
        sha_inv_l_den = tables["hash_inv_low_n"][idx_sha].sum(axis=1)
        if np.any(sha_rec_l_den <= 0) or np.any(sha_inv_l_den <= 0):
            raise RuntimeError("SHA256 bootstrap LOW25 denominator became zero")
        out["record_weighted"]["sha256"]["all"][offset:offset+cur] = sha_rec_a_num / sha_rec_a_den
        out["record_weighted"]["sha256"]["low25"][offset:offset+cur] = sha_rec_l_num / sha_rec_l_den
        out["inverse_multiplicity"]["sha256"]["all"][offset:offset+cur] = sha_inv_a_num / sha_inv_a_den
        out["inverse_multiplicity"]["sha256"]["low25"][offset:offset+cur] = sha_inv_l_num / sha_inv_l_den

        sha_eq_a = tables["hash_all_mean"][idx_sha].mean(axis=1)
        sha_low_means = tables["hash_low_mean"][idx_sha]
        sha_low_mask = tables["hash_low_n"][idx_sha] > 0
        sha_low_count = sha_low_mask.sum(axis=1)
        if np.any(sha_low_count <= 0):
            raise RuntimeError("Equal-SHA SHA bootstrap LOW25 eligible-hash count became zero")
        sha_eq_l = np.where(sha_low_mask, sha_low_means, 0.0).sum(axis=1) / sha_low_count
        out["equal_sha"]["sha256"]["all"][offset:offset+cur] = sha_eq_a
        out["equal_sha"]["sha256"]["low25"][offset:offset+cur] = sha_eq_l
        offset += cur

    return out


def centered_bootstrap_p_negative(estimate: float, bootstrap: np.ndarray) -> float:
    centered = bootstrap - estimate
    extreme = int(np.sum(centered <= estimate))
    return float((extreme + 1) / (len(bootstrap) + 1))


def holm_adjust(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=np.float64)
    m = len(pvalues)
    order = np.argsort(pvalues)
    sorted_adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m-rank) * pvalues[idx])
        sorted_adj[rank] = min(running, 1.0)
    out = np.empty(m, dtype=np.float64)
    for rank, idx in enumerate(order):
        out[idx] = sorted_adj[rank]
    return out


def reml_tau2(effects: np.ndarray, variances: np.ndarray) -> float:
    effects = np.asarray(effects, dtype=np.float64)
    variances = np.asarray(variances, dtype=np.float64)
    if np.any(variances <= 0):
        raise RuntimeError("Non-positive sampling variance in REML")

    def objective(tau2: float) -> float:
        total = variances + tau2
        weights = 1.0 / total
        mu = float(np.sum(weights * effects) / np.sum(weights))
        residual = float(np.sum(weights * (effects - mu) ** 2))
        return float(0.5 * (np.sum(np.log(total)) + np.log(np.sum(weights)) + residual))

    between = float(np.var(effects, ddof=1))
    upper = max(1e-10, 100.0 * between, 100.0 * float(np.max(variances)))
    result = minimize_scalar(objective, bounds=(0.0, upper), method="bounded", options={"xatol": 1e-15})
    if not result.success:
        raise RuntimeError("REML optimization failed")
    return max(0.0, float(result.x))


def hartung_knapp(effects: np.ndarray, variances: np.ndarray) -> dict:
    effects = np.asarray(effects, dtype=np.float64)
    variances = np.asarray(variances, dtype=np.float64)
    k = len(effects)
    if k != 5:
        raise RuntimeError(f"Expected k=5 configurations, got {k}")
    tau2 = reml_tau2(effects, variances)
    weights = 1.0 / (variances + tau2)
    pooled = float(np.sum(weights * effects) / np.sum(weights))
    q_hk = float(np.sum(weights * (effects - pooled) ** 2) / (k - 1))
    se_hk = float(np.sqrt(q_hk / np.sum(weights)))
    critical = float(t.ppf(0.975, df=k-1))
    lower, upper = pooled-critical*se_hk, pooled+critical*se_hk
    fixed_w = 1.0 / variances
    fixed_mu = float(np.sum(fixed_w * effects) / np.sum(fixed_w))
    Q = float(np.sum(fixed_w * (effects-fixed_mu) ** 2))
    i2 = max(0.0, (Q-(k-1))/Q) if Q > 0 else 0.0
    return {
        "k": k, "pooled_effect": pooled, "tau2_REML": tau2, "HK_SE": se_hk,
        "HK_q": q_hk, "ci95_lower": lower, "ci95_upper": upper,
        "Q_descriptive": Q, "I2_descriptive": i2,
        "negative_direction_count": int(np.sum(effects < 0)),
    }


def prediction_interval(effects: np.ndarray, variances: np.ndarray, meta: dict) -> dict:
    k = len(effects)
    weights = 1.0 / (np.asarray(variances, dtype=np.float64) + float(meta["tau2_REML"]))
    se_mu = float(np.sqrt(1.0 / np.sum(weights)))
    predictive_se = float(np.sqrt(float(meta["tau2_REML"]) + se_mu**2))
    critical = float(t.ppf(0.975, df=k-2))
    lower = float(meta["pooled_effect"] - critical * predictive_se)
    upper = float(meta["pooled_effect"] + critical * predictive_se)
    return {
        "k": k, "df_prediction_interval": k-2,
        "pooled_effect_REML": float(meta["pooled_effect"]),
        "tau2_REML": float(meta["tau2_REML"]), "SE_mu_RE": se_mu,
        "predictive_SE": predictive_se, "t_critical": critical,
        "PI95_lower": lower, "PI95_upper": upper,
        "negative_configuration_count": int(np.sum(np.asarray(effects) < 0)),
        "I2_descriptive": float(meta["I2_descriptive"]),
        "broad_track_endpoint_PI_pass": bool(upper < 0.0),
    }


def run_original_reconstruction(root: Path, pkg: Path, reps: int, base_seed: int) -> tuple[dict, list[dict]]:
    """Reconstruct frozen Stage2D image-ID bootstrap as a positive control."""
    oof_dir = pkg / OOF_REL
    frozen_cells = pd.read_csv(root / "results/stage2d_cluster_inference/stage2d_cell_cluster_effects.csv")
    frozen_configs = pd.read_csv(root / "results/stage2d_cluster_inference/stage2d_configuration_effects.csv")
    frozen_meta = pd.read_csv(root / "results/stage2d_cluster_inference/stage2d_random_effects_meta.csv")
    rows = []
    boot_by_config = {c: {} for c in CONFIG_TARGETS}
    point_by_config = {c: {} for c in CONFIG_TARGETS}

    for config, targets in CONFIG_TARGETS.items():
        cell_boots = {tgt: {} for tgt in targets}
        cell_points = {tgt: {} for tgt in targets}
        for target in targets:
            stem = f"{config}__{target}"
            frame = pd.read_csv(oof_dir / f"{stem}_oof_predictions.csv.gz",
                                usecols=["image_id", "low25", "delta_logloss_mcv_minus_m0"])
            work = frame[["image_id", "low25", "delta_logloss_mcv_minus_m0"]].copy()
            work["low25"] = work["low25"].astype(bool)
            work["low_delta"] = np.where(work["low25"], work["delta_logloss_mcv_minus_m0"], 0.0)
            work["low_n"] = work["low25"].astype(np.int64)
            image = work.groupby("image_id", sort=False, as_index=False).agg(
                all_sum=("delta_logloss_mcv_minus_m0", "sum"),
                all_n=("delta_logloss_mcv_minus_m0", "size"),
                low_sum=("low_delta", "sum"), low_n=("low_n", "sum"))
            if not (image["all_n"] == 6).all():
                raise RuntimeError(f"{stem}: frozen baseline expects six pairs per image")
            n = len(image)
            rng = np.random.default_rng(stable_seed(base_seed, config, target))
            all_sum = image.all_sum.to_numpy(float)
            all_n = image.all_n.to_numpy(float)
            low_sum = image.low_sum.to_numpy(float)
            low_n = image.low_n.to_numpy(float)
            ba = np.empty(reps, dtype=np.float64)
            bl = np.empty(reps, dtype=np.float64)
            offset = 0
            chunk = 200
            while offset < reps:
                cur = min(chunk, reps-offset)
                ix = rng.integers(0, n, size=(cur, n), endpoint=False)
                den_a = all_n[ix].sum(axis=1)
                den_l = low_n[ix].sum(axis=1)
                if np.any(den_l <= 0):
                    raise RuntimeError(f"{stem}: baseline bootstrap LOW25 denominator zero")
                ba[offset:offset+cur] = all_sum[ix].sum(axis=1) / den_a
                bl[offset:offset+cur] = low_sum[ix].sum(axis=1) / den_l
                offset += cur
            cell_boots[target] = {"all": ba, "low25": bl}
            cell_points[target] = {
                "all": float(frame.delta_logloss_mcv_minus_m0.mean()),
                "low25": float(frame.loc[frame.low25.astype(bool), "delta_logloss_mcv_minus_m0"].mean()),
            }
            frozen_cell = frozen_cells[(frozen_cells.config == config) & (frozen_cells.target == target)].iloc[0]
            for endpoint, col in [("all", "DeltaLL_all"), ("low25", "DeltaLL_low25")]:
                diff = abs(cell_points[target][endpoint] - float(frozen_cell[col]))
                if diff > 1e-12:
                    raise RuntimeError(f"{stem}/{endpoint}: frozen cell point estimate mismatch {diff}")
        for endpoint in ENDPOINTS:
            config_point = float(np.mean([cell_points[tgt][endpoint] for tgt in targets]))
            config_boot = np.mean(np.stack([cell_boots[tgt][endpoint] for tgt in targets], axis=0), axis=0)
            saved_npz = root / "results/stage2d_cluster_inference" / f"{config}_configuration_bootstrap.npz"
            with np.load(saved_npz, allow_pickle=False) as z:
                saved = np.asarray(z[endpoint], dtype=np.float64)
            maxdiff = float(np.max(np.abs(config_boot-saved)))
            if maxdiff > 1e-12:
                raise RuntimeError(f"{config}/{endpoint}: frozen configuration bootstrap reconstruction failed {maxdiff}")
            frozen_cfg = frozen_configs[(frozen_configs.config == config) & (frozen_configs.endpoint == endpoint)].iloc[0]
            point_diff = abs(config_point-float(frozen_cfg.equal_domain_effect))
            if point_diff > 1e-12:
                raise RuntimeError(f"{config}/{endpoint}: frozen config point estimate mismatch {point_diff}")
            boot_by_config[config][endpoint] = config_boot
            point_by_config[config][endpoint] = config_point
            rows.append({"config": config, "endpoint": endpoint,
                         "configuration_point_max_abs_diff": point_diff,
                         "configuration_bootstrap_max_abs_diff": maxdiff,
                         "bootstrap_replicates": reps, "status": "PASS"})

    # Verify frozen random-effects meta-analysis and prediction intervals.
    for endpoint in ENDPOINTS:
        effects = np.array([point_by_config[c][endpoint] for c in CONFIG_TARGETS], dtype=float)
        variances = np.array([np.var(boot_by_config[c][endpoint], ddof=1) for c in CONFIG_TARGETS], dtype=float)
        meta = hartung_knapp(effects, variances)
        frozen = frozen_meta[frozen_meta.endpoint == endpoint].iloc[0]
        for k, v in [("pooled_effect", "pooled_effect"), ("tau2_REML", "tau2_REML"),
                     ("ci95_lower", "ci95_lower"), ("ci95_upper", "ci95_upper")]:
            if abs(float(meta[k])-float(frozen[v])) > 1e-10:
                raise RuntimeError(f"Frozen meta reconstruction mismatch {endpoint}/{k}")
        frozen_pi = pd.read_csv(root / "results/stage2d_prediction_interval/stage2d_prediction_interval.csv")
        pi = prediction_interval(effects, variances, meta)
        pirow = frozen_pi[frozen_pi.endpoint == endpoint].iloc[0]
        for k, v in [("PI95_lower", "PI95_lower"), ("PI95_upper", "PI95_upper"),
                     ("SE_mu_RE", "SE_mu_RE")]:
            if abs(float(pi[k])-float(pirow[v])) > 1e-10:
                raise RuntimeError(f"Frozen prediction-interval reconstruction mismatch {endpoint}/{k}")
    return {"status": "PASS", "max_configuration_bootstrap_abs_diff": max(r["configuration_bootstrap_max_abs_diff"] for r in rows),
            "cells_reconstructed": 15, "config_endpoint_arrays_reconstructed": len(rows),
            "meta_and_prediction_interval_reconstruction": "PASS"}, rows


def run_sensitivity(root: Path, pkg: Path, outdir: Path, reps: int, base_seed: int,
                    preloaded: dict | None = None) -> dict:
    p2_dir = root / P2_REL
    cell_frames = {}
    cell_audits = []
    cell_tables = {}
    cell_points = {}
    cell_boots = {w: {b: {} for b in BOOTSTRAPS} for w in WEIGHTINGS}
    cell_effect_rows = []

    print("=== FULL 15-CELL SHA256/FOLD PREFLIGHT ===", flush=True)
    if preloaded is not None:
        cell_frames = preloaded["frames"]
        cell_audits = preloaded["audits"]
        cell_tables = preloaded["tables"]
        for stem, audit in zip(cell_frames.keys(), cell_audits):
            cell_points[stem] = cell_tables[stem]["point"]
            print(f"[CELL PASS] {stem}: records={audit['records']}, images={audit['images']}, hashes={audit['unique_sha256']}, original_crossfold={audit['cross_fold_sha_groups_original']}, analysis_crossfold=0, P2={audit['affected_by_P2']}", flush=True)
    else:
        manifest = pd.read_csv(pkg / HASH_MANIFEST_REL, low_memory=False)
        for config, targets in CONFIG_TARGETS.items():
            for target in targets:
                stem = f"{config}__{target}"
                frame, audit = build_cell_frame(root, pkg, manifest, config, target, p2_dir)
                tables = make_tables(frame)
                cell_frames[stem] = frame
                cell_audits.append(audit)
                cell_tables[stem] = tables
                cell_points[stem] = tables["point"]
                print(f"[CELL PASS] {stem}: records={audit['records']}, images={audit['images']}, hashes={audit['unique_sha256']}, original_crossfold={audit['cross_fold_sha_groups_original']}, analysis_crossfold=0, P2={audit['affected_by_P2']}", flush=True)

    if len(cell_frames) != 15 or sum(bool(x["affected_by_P2"]) for x in cell_audits) != 8:
        raise RuntimeError("Expected exactly 15 target cells and eight P2-corrected cells")
    total_original_cross = sum(int(x["cross_fold_sha_groups_original"]) for x in cell_audits)
    total_analysis_cross = sum(int(x["cross_fold_sha_groups_analysis"]) for x in cell_audits)
    if total_original_cross != 73 or total_analysis_cross != 0:
        raise RuntimeError(f"Unexpected full-cell SHA fold audit: original={total_original_cross}, analysis={total_analysis_cross}")

    # Save point effects and the six paired bootstrap variants.
    for config, targets in CONFIG_TARGETS.items():
        for target in targets:
            stem = f"{config}__{target}"
            print(f"=== BOOTSTRAP {stem} ({reps} reps per unit) ===", flush=True)
            boot = bootstrap_six(cell_frames[stem], cell_tables[stem], config, target, reps, base_seed)
            for weighting in WEIGHTINGS:
                for unit in BOOTSTRAPS:
                    cell_boots[weighting][unit][stem] = boot[weighting][unit]
                    for endpoint in ENDPOINTS:
                        cell_effect_rows.append({
                            "cell": stem, "config": config, "target": target,
                            "weighting": weighting, "bootstrap_unit": unit, "endpoint": endpoint,
                            "point_effect": cell_points[stem][weighting][endpoint],
                            "bootstrap_se": float(np.std(boot[weighting][unit][endpoint], ddof=1)),
                            "ci95_lower": float(np.quantile(boot[weighting][unit][endpoint], 0.025)),
                            "ci95_upper": float(np.quantile(boot[weighting][unit][endpoint], 0.975)),
                            "records": int(cell_audits[[x["cell"] for x in cell_audits].index(stem)]["records"]),
                            "images": int(cell_audits[[x["cell"] for x in cell_audits].index(stem)]["images"]),
                            "hashes": int(cell_audits[[x["cell"] for x in cell_audits].index(stem)]["unique_sha256"]),
                        })

    # Configuration-level equal-domain inference for each sensitivity combination.
    config_rows = []
    coprimary_rows = []
    meta_rows = []
    pi_rows = []
    bootstrap_dir = outdir / "configuration_bootstrap"
    bootstrap_dir.mkdir(parents=True, exist_ok=False)

    for weighting in WEIGHTINGS:
        for unit in BOOTSTRAPS:
            variant = f"{weighting}__{unit}"
            config_boots = {c: {} for c in CONFIG_TARGETS}
            config_points = {c: {} for c in CONFIG_TARGETS}
            for config, targets in CONFIG_TARGETS.items():
                for endpoint in ENDPOINTS:
                    target_point = [cell_points[f"{config}__{target}"][weighting][endpoint] for target in targets]
                    target_boot = [cell_boots[weighting][unit][f"{config}__{target}"][endpoint] for target in targets]
                    effect = float(np.mean(target_point))
                    boot_array = np.mean(np.stack(target_boot, axis=0), axis=0)
                    config_points[config][endpoint] = effect
                    config_boots[config][endpoint] = boot_array
                    config_rows.append({
                        "variant": variant, "weighting": weighting, "bootstrap_unit": unit,
                        "config": config, "endpoint": endpoint,
                        "equal_domain_effect": effect,
                        "target_effect_1": float(target_point[0]),
                        "target_effect_2": float(target_point[1]),
                        "target_effect_3": float(target_point[2]),
                        "negative_target_count": int(np.sum(np.asarray(target_point) < 0)),
                        "bootstrap_se": float(np.std(boot_array, ddof=1)),
                        "ci95_lower": float(np.quantile(boot_array, 0.025)),
                        "ci95_upper": float(np.quantile(boot_array, 0.975)),
                        "p_one_sided_raw": centered_bootstrap_p_negative(effect, boot_array),
                    })
            # Holm within five configurations separately for each endpoint.
            for endpoint in ENDPOINTS:
                ids = [i for i, r in enumerate(config_rows) if r["variant"] == variant and r["endpoint"] == endpoint]
                adj = holm_adjust(np.array([config_rows[i]["p_one_sided_raw"] for i in ids], dtype=float))
                for i, p_adj in zip(ids, adj):
                    config_rows[i]["p_holm"] = float(p_adj)
                    config_rows[i]["endpoint_support"] = bool(config_rows[i]["equal_domain_effect"] < 0 and p_adj < ALPHA)
            # Save one compressed file per configuration with target arrays and config arrays.
            for config, targets in CONFIG_TARGETS.items():
                payload = {endpoint: config_boots[config][endpoint] for endpoint in ENDPOINTS}
                for target in targets:
                    for endpoint in ENDPOINTS:
                        payload[f"{target}__{endpoint}"] = cell_boots[weighting][unit][f"{config}__{target}"][endpoint]
                np.savez_compressed(bootstrap_dir / f"{variant}__{config}.npz", **payload)
            # Co-primary statuses.
            for config in CONFIG_TARGETS:
                rows = [r for r in config_rows if r["variant"] == variant and r["config"] == config]
                r_all = next(r for r in rows if r["endpoint"] == "all")
                r_low = next(r for r in rows if r["endpoint"] == "low25")
                coprimary_rows.append({
                    "variant": variant, "weighting": weighting, "bootstrap_unit": unit, "config": config,
                    "DeltaLL_all": r_all["equal_domain_effect"], "DeltaLL_all_p_holm": r_all["p_holm"],
                    "DeltaLL_all_support": r_all["endpoint_support"],
                    "DeltaLL_low25": r_low["equal_domain_effect"], "DeltaLL_low25_p_holm": r_low["p_holm"],
                    "DeltaLL_low25_support": r_low["endpoint_support"],
                    "co_primary_configuration_support": bool(r_all["endpoint_support"] and r_low["endpoint_support"]),
                })
            # REML/HK and frozen-formula H-T-S prediction interval for this sensitivity variant.
            for endpoint in ENDPOINTS:
                effects = np.array([config_points[c][endpoint] for c in CONFIG_TARGETS], dtype=float)
                variances = np.array([np.var(config_boots[c][endpoint], ddof=1) for c in CONFIG_TARGETS], dtype=float)
                meta = hartung_knapp(effects, variances)
                meta["variant"] = variant
                meta["weighting"] = weighting
                meta["bootstrap_unit"] = unit
                meta["endpoint"] = endpoint
                meta["direction_consistency_pass"] = bool(meta["negative_direction_count"] >= 4)
                meta["general_endpoint_support"] = bool(meta["ci95_upper"] < 0 and meta["direction_consistency_pass"])
                meta_rows.append(meta)
                pi = prediction_interval(effects, variances, meta)
                pi.update({"variant": variant, "weighting": weighting, "bootstrap_unit": unit, "endpoint": endpoint})
                pi_rows.append(pi)

    # Original-vs-corrected point effects and paired image-bootstrap change distributions.
    original_cfg = pd.read_csv(root / "results/stage2d_cluster_inference/stage2d_configuration_effects.csv")
    original_cell = pd.read_csv(root / "results/stage2d_cluster_inference/stage2d_cell_cluster_effects.csv")
    comparison_rows = []
    paired_change_rows = []
    for config, targets in CONFIG_TARGETS.items():
        for endpoint in ENDPOINTS:
            old = float(original_cfg[(original_cfg.config == config) & (original_cfg.endpoint == endpoint)].equal_domain_effect.iloc[0])
            new = float(np.mean([cell_points[f"{config}__{target}"]["record_weighted"][endpoint] for target in targets]))
            comparison_rows.append({
                "level": "configuration", "cell": "", "config": config, "target": "",
                "endpoint": endpoint, "original_frozen_effect": old, "corrected_record_weighted_effect": new,
                "absolute_change": new-old, "direction_changed": bool((old < 0) != (new < 0)),
            })
            # Paired bootstrap change: corrected record/image bootstrap minus frozen original bootstrap.
            old_boot = np.load(root / "results/stage2d_cluster_inference" / f"{config}_configuration_bootstrap.npz", allow_pickle=False)[endpoint]
            new_boot = np.mean(np.stack([
                cell_boots["record_weighted"]["image_id"][f"{config}__{target}"][endpoint]
                for target in targets
            ], axis=0), axis=0)
            if len(old_boot) == reps:
                diff = new_boot - old_boot
                paired_change_rows.append({
                    "config": config, "endpoint": endpoint,
                    "paired_change_point": new-old,
                    "paired_change_bootstrap_se": float(np.std(diff, ddof=1)),
                    "paired_change_ci95_lower": float(np.quantile(diff, 0.025)),
                    "paired_change_ci95_upper": float(np.quantile(diff, 0.975)),
                    "bootstrap_replicates": reps,
                    "pairing": "same frozen image-ID resample seed as Stage2D",
                })
            for target in targets:
                old_cell = float(original_cell[(original_cell.config == config) & (original_cell.target == target)]["DeltaLL_all" if endpoint == "all" else "DeltaLL_low25"].iloc[0])
                new_cell = float(cell_points[f"{config}__{target}"]["record_weighted"][endpoint])
                comparison_rows.append({
                    "level": "cell", "cell": f"{config}__{target}", "config": config, "target": target,
                    "endpoint": endpoint, "original_frozen_effect": old_cell,
                    "corrected_record_weighted_effect": new_cell, "absolute_change": new_cell-old_cell,
                    "direction_changed": bool((old_cell < 0) != (new_cell < 0)),
                })

    # Save all outputs.
    pd.DataFrame(cell_audits).to_csv(outdir / "FULL_15_CELL_SHA256_FOLD_AUDIT.csv", index=False)
    pd.DataFrame(cell_effect_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_CELL_EFFECTS.csv", index=False)
    pd.DataFrame(config_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_CONFIGURATION_EFFECTS.csv", index=False)
    pd.DataFrame(coprimary_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_COPRIMARY_STATUS.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_REML_HK.csv", index=False)
    pd.DataFrame(pi_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_PREDICTION_INTERVALS.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(outdir / "ORIGINAL_VS_CORRECTED_EFFECTS.csv", index=False)
    pd.DataFrame(paired_change_rows).to_csv(outdir / "PAIRED_IMAGE_BOOTSTRAP_CHANGE.csv", index=False)

    protocol = {
        "name": "Paper A R03 final Stage2D integrity sensitivity",
        "version": "v1",
        "status": "POST_AUDIT_SENSITIVITY_NOT_REPLACEMENT_OF_FROZEN_R02",
        "bootstrap_replicates": reps,
        "base_seed": base_seed,
        "primary_corrected_sensitivity": "record_weighted + sha256 bootstrap",
        "secondary_sensitivities": ["inverse_multiplicity + sha256 bootstrap"],
        "exploratory_sensitivities": ["equal_sha + sha256 bootstrap"],
        "diagnostic_non_hash_aware_comparators": ["all three weighting estimands + image_id bootstrap"],
        "weighting_estimands": {
            "record_weighted": "Every pair record receives weight 1.",
            "inverse_multiplicity": "Every pair record receives weight 1/(number of image IDs sharing its SHA256); this is the P2 inverse-multiplicity rule and is not equal-SHA for LOW25.",
            "equal_sha": "Compute the within-SHA mean over all pair records, then average SHA groups equally; for LOW25, average within-SHA LOW25 record means over SHA groups with at least one frozen LOW25 record.",
        },
        "bootstrap_units": {
            "image_id": "Resample image IDs with replacement and retain all six pair records per sampled image; non-hash-aware historical comparator.",
            "sha256": "Resample unique SHA256 groups with replacement and retain every image ID and pair record in each sampled group; principal dependence-aware bootstrap.",
        },
        "paired_endpoints": "The same sampled units are used for all and LOW25 within each cell replicate; LOW25 membership is frozen from Stage2B.",
        "target_aggregation": "Arithmetic mean of the three unseen-target cell effects; equal domain weighting.",
        "configuration_inference": "Original centered one-sided bootstrap p-value, percentile 95% CI, Holm across five configurations separately within each endpoint.",
        "meta_analysis": "Same frozen REML objective and Hartung-Knapp CI; five configurations; interpret cautiously because k=5 and configurations share target datasets.",
        "prediction_interval": "Same frozen H-T-S formula mu_RE +/- t_(k-2,0.975)*sqrt(tau2_REML+SE_mu_RE^2); reported as sensitivity only, not replacement of frozen PI.",
        "corrected_inputs": "Eight P2 SHA256-grouped refit cells; seven unaffected cells retain frozen saved OOF predictions after full 15-cell SHA/fold verification.",
        "no_refit_in_R03": True,
"frozen_R02_inputs_modified": False,
        "interpretation_guardrail": "Only record_weighted + sha256 is the principal corrected sensitivity. The remaining five combinations are robustness diagnostics, not additional confirmatory tests or opportunities to select significance.",
    }
    (outdir / "R03_FINAL_STAGE2D_SENSITIVITY_PROTOCOL_V1.json").write_text(json.dumps(protocol, indent=2, sort_keys=True)+"\n", encoding="utf-8")

    return {
        "cell_audits": cell_audits,
        "n_cells": len(cell_frames),
        "n_affected_cells": sum(bool(x["affected_by_P2"]) for x in cell_audits),
        "original_crossfold_sha_groups": total_original_cross,
        "analysis_crossfold_sha_groups": total_analysis_cross,
        "cell_effect_rows": len(cell_effect_rows),
        "configuration_effect_rows": len(config_rows),
        "coprimary_rows": len(coprimary_rows),
        "meta_rows": len(meta_rows),
        "prediction_interval_rows": len(pi_rows),
    }



def ordered_cell_stems() -> list[str]:
    return [f"{config}__{target}" for config, targets in CONFIG_TARGETS.items() for target in targets]


def load_run_config(outdir: Path, reps: int, seed: int) -> dict:
    path = outdir / "R03_RUN_CONFIG.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing R03 preflight run config: {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if int(cfg.get("bootstrap_replicates", -1)) != reps or int(cfg.get("base_seed", -1)) != seed:
        raise RuntimeError("Requested bootstrap count/seed differs from the frozen R03 run configuration")
    return cfg


def stage_preflight(root: Path, outdir: Path, reps: int, seed: int) -> None:
    pkg = root / PACKAGE
    p2_dir = root / P2_REL
    if outdir.exists():
        raise SystemExit(f"Refusing to overwrite existing R03 output directory: {outdir}")
    required = [
        pkg / ROOT_MANIFEST_REL, pkg / HASH_MANIFEST_REL,
        p2_dir / "OUTPUT_SHA256SUMS.txt", p2_dir / "R03_P2_BATCH_REPORT.json",
        root / P2_RUNNER, root / STAGE2D_SCRIPT, root / STAGE2D_LOCK,
        root / PI_SCRIPT, root / PI_LOCK,
        root / "results/stage2d_cluster_inference/stage2d_cell_cluster_effects.csv",
        root / "results/stage2d_cluster_inference/stage2d_configuration_effects.csv",
        root / "results/stage2d_cluster_inference/stage2d_random_effects_meta.csv",
        root / "results/stage2d_prediction_interval/stage2d_prediction_interval.csv",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    provenance = [
        verify_hash(root / P2_RUNNER, P2_EXPECTED_SHA, "P2 runner"),
        verify_hash(root / STAGE2D_SCRIPT, STAGE2D_EXPECTED_SHA, "frozen Stage2D script"),
        verify_hash(root / STAGE2D_LOCK, STAGE2D_LOCK_SHA, "frozen Stage2D lock"),
        verify_hash(root / PI_SCRIPT, PI_EXPECTED_SHA, "frozen PI script"),
        verify_hash(root / PI_LOCK, PI_LOCK_SHA, "frozen PI lock"),
    ]
    p2_report = json.loads((p2_dir / "R03_P2_BATCH_REPORT.json").read_text(encoding="utf-8"))
    if p2_report.get("runner_sha256") != P2_EXPECTED_SHA or p2_report.get("statuses", {}).get("stage2c_sha256_grouped_refit") != "COMPLETED":
        raise RuntimeError("P2 report does not attest the expected completed P2 runner")
    p2_checksum_rows = verify_p2_checksums(p2_dir)

    required_relpaths = [HASH_MANIFEST_REL]
    for config, targets in CONFIG_TARGETS.items():
        for target in targets:
            stem = f"{config}__{target}"
            required_relpaths.append(PAIR_REL / f"{stem}_label_grounded_pairs.csv.gz")
            required_relpaths.append(OOF_REL / f"{stem}_oof_predictions.csv.gz")
    root_manifest_rows = verify_root_manifest(pkg, required_relpaths)

    manifest = pd.read_csv(pkg / HASH_MANIFEST_REL, low_memory=False)
    audit_rows = []
    for config, targets in CONFIG_TARGETS.items():
        for target in targets:
            frame, audit = build_cell_frame(root, pkg, manifest, config, target, p2_dir)
            audit_rows.append(audit)
            print(f"[PREFLIGHT PASS] {audit['cell']}: images={audit['images']}, hashes={audit['unique_sha256']}, original_crossfold={audit['cross_fold_sha_groups_original']}, corrected_crossfold={audit['cross_fold_sha_groups_analysis']}", flush=True)
    if len(audit_rows) != 15 or sum(bool(x["affected_by_P2"]) for x in audit_rows) != 8:
        raise RuntimeError("Preflight did not cover exactly 15 cells and eight P2-corrected cells")
    original_cross = sum(int(x["cross_fold_sha_groups_original"]) for x in audit_rows)
    corrected_cross = sum(int(x["cross_fold_sha_groups_analysis"]) for x in audit_rows)
    if original_cross != 73 or corrected_cross != 0:
        raise RuntimeError(f"Unexpected full 15-cell hash/fold audit: original={original_cross}, corrected={corrected_cross}")

    outdir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(audit_rows).to_csv(outdir / "FULL_15_CELL_SHA256_FOLD_AUDIT.csv", index=False)
    pd.DataFrame(provenance + root_manifest_rows).to_csv(outdir / "INPUT_PROVENANCE.csv", index=False)
    pd.DataFrame(p2_checksum_rows).to_csv(outdir / "P2_OUTPUT_CHECKSUM_AUDIT.csv", index=False)
    protocol = {
        "name": "Paper A R03 final Stage2D integrity sensitivity", "version": "v1",
        "status": "POST_AUDIT_SENSITIVITY_NOT_REPLACEMENT_OF_FROZEN_R02",
        "bootstrap_replicates": reps, "base_seed": seed,
        "primary_corrected_sensitivity": "record_weighted + sha256 bootstrap",
        "secondary_sensitivities": ["inverse_multiplicity + sha256 bootstrap"],
        "exploratory_sensitivities": ["equal_sha + sha256 bootstrap"],
        "diagnostic_non_hash_aware_comparators": ["all three weighting estimands + image_id bootstrap"],
        "weighting_estimands": {
            "record_weighted": "Every pair record receives weight 1.",
            "inverse_multiplicity": "Every pair record receives weight 1/(number of image IDs sharing its SHA256); this is the P2 inverse-multiplicity rule and is not equal-SHA for LOW25.",
            "equal_sha": "Average within-SHA means equally; for LOW25 average within-SHA LOW25 record means over hashes with at least one frozen LOW25 record.",
        },
        "bootstrap_units": {
            "image_id": "Resample image IDs with replacement and retain all six pair records per sampled image; historical non-hash-aware comparator.",
            "sha256": "Resample unique SHA256 groups with replacement and retain every image ID and pair record in each selected group; primary dependence-aware bootstrap.",
        },
        "paired_endpoints": "The same sampled units are used for all and LOW25 within each cell replicate; LOW25 membership is frozen from Stage2B.",
        "target_aggregation": "Arithmetic mean of the three unseen-target cell effects; equal domain weighting.",
        "configuration_inference": "Original centered one-sided bootstrap p-value, percentile 95% CI, Holm across five configurations separately within each endpoint.",
        "meta_analysis": "Same frozen REML objective and Hartung-Knapp CI; k=5; configurations share target datasets, so interpret cautiously.",
        "prediction_interval": "Same frozen H-T-S formula; sensitivity only, not a replacement of the frozen PI.",
        "corrected_inputs": "Eight P2 SHA256-grouped refit cells; seven unaffected cells retain frozen OOF predictions after full 15-cell SHA/fold verification.",
        "no_refit_in_R03": True, "frozen_R02_inputs_modified": False,
        "interpretation_guardrail": "Only record_weighted + sha256 is the principal corrected sensitivity; the other five are diagnostic/exploratory, not additional confirmatory tests.",
    }
    (outdir / "R03_FINAL_STAGE2D_SENSITIVITY_PROTOCOL_V1.json").write_text(json.dumps(protocol, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    run_cfg = {
        "bootstrap_replicates": reps, "base_seed": seed,
        "expected_cells": ordered_cell_stems(),
        "expected_P2_corrected_cells": 8,
        "original_crossfold_sha_groups": original_cross,
        "analysis_crossfold_sha_groups": corrected_cross,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "preflight_status": "PASS",
    }
    (outdir / "R03_RUN_CONFIG.json").write_text(json.dumps(run_cfg, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print("R03 PREFLIGHT COMPLETE. No bootstrap outputs generated yet.", flush=True)


def stage_baseline(root: Path, outdir: Path, reps: int, seed: int) -> None:
    load_run_config(outdir, reps, seed)
    summary_path = outdir / "FROZEN_STAGE2D_RECONSTRUCTION_SUMMARY.json"
    if summary_path.exists():
        raise SystemExit("Frozen baseline reconstruction already exists; refusing overwrite")
    summary, rows = run_original_reconstruction(root, root / PACKAGE, reps, seed)
    pd.DataFrame(rows).to_csv(outdir / "FROZEN_STAGE2D_RECONSTRUCTION_AUDIT.csv", index=False)
    summary["runner_sha256"] = sha256_file(Path(__file__).resolve())
    (summary_path).write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print("[BASELINE RECONSTRUCTION PASS] max configuration-bootstrap abs diff:", summary["max_configuration_bootstrap_abs_diff"], flush=True)


def stage_bootstrap(root: Path, outdir: Path, reps: int, seed: int, start: int, end: int) -> None:
    load_run_config(outdir, reps, seed)
    stems = ordered_cell_stems()
    if not (0 <= start < end <= len(stems)):
        raise ValueError(f"Invalid cell range {start}:{end}; expected 0 <= start < end <= 15")
    checkpoint_dir = outdir / "cell_bootstrap"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pkg = root / PACKAGE
    p2_dir = root / P2_REL
    manifest = pd.read_csv(pkg / HASH_MANIFEST_REL, low_memory=False)
    preflight = pd.read_csv(outdir / "FULL_15_CELL_SHA256_FOLD_AUDIT.csv").set_index("cell")
    chunk_rows = []
    for idx in range(start, end):
        stem = stems[idx]
        npz_path = checkpoint_dir / f"{stem}.npz"
        json_path = checkpoint_dir / f"{stem}.json"
        if npz_path.exists() or json_path.exists():
            raise SystemExit(f"Refusing to overwrite existing cell checkpoint: {stem}")
        config, target = stem.split("__", 1)
        frame, audit = build_cell_frame(root, pkg, manifest, config, target, p2_dir)
        ref = preflight.loc[stem]
        for col in ["records", "images", "unique_sha256", "cross_fold_sha_groups_original", "cross_fold_sha_groups_analysis"]:
            if int(audit[col]) != int(ref[col]):
                raise RuntimeError(f"{stem}: preflight-to-bootstrap audit mismatch for {col}")
        tables = make_tables(frame)
        boot = bootstrap_six(frame, tables, config, target, reps, seed)
        payload = {}
        for weighting in WEIGHTINGS:
            for unit in BOOTSTRAPS:
                for endpoint in ENDPOINTS:
                    payload[f"{weighting}__{unit}__{endpoint}"] = boot[weighting][unit][endpoint]
        np.savez_compressed(npz_path, **payload)
        record = {
            "cell": stem, "config": config, "target": target,
            "point_effects": tables["point"], "audit": audit,
            "bootstrap_replicates": reps, "base_seed": seed,
            "npz_sha256": sha256_file(npz_path), "status": "COMPLETE",
        }
        json_path.write_text(json.dumps(record, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        chunk_rows.append({"index": idx, "cell": stem, "npz_sha256": record["npz_sha256"], "status": "PASS"})
        print(f"[BOOTSTRAP CHECKPOINT PASS] {idx+1}/15 {stem}", flush=True)
    chunk_path = outdir / f"BOOTSTRAP_CHUNK_{start:02d}_{end:02d}.json"
    if chunk_path.exists():
        raise SystemExit(f"Chunk report already exists: {chunk_path}")
    chunk_path.write_text(json.dumps({"start": start, "end": end, "bootstrap_replicates": reps,
                                     "base_seed": seed, "cells": chunk_rows, "status": "COMPLETE"},
                                    indent=2, sort_keys=True)+"\n", encoding="utf-8")


def stage_aggregate(root: Path, outdir: Path, reps: int, seed: int) -> dict:
    load_run_config(outdir, reps, seed)
    if not (outdir / "FROZEN_STAGE2D_RECONSTRUCTION_SUMMARY.json").is_file():
        raise RuntimeError("Run --stage baseline before aggregation")
    stems = ordered_cell_stems()
    checkpoint_dir = outdir / "cell_bootstrap"
    cell_points = {}
    cell_audits = []
    cell_boots = {w: {b: {} for b in BOOTSTRAPS} for w in WEIGHTINGS}
    cell_effect_rows = []
    for stem in stems:
        npz_path = checkpoint_dir / f"{stem}.npz"
        json_path = checkpoint_dir / f"{stem}.json"
        if not npz_path.is_file() or not json_path.is_file():
            raise RuntimeError(f"Missing bootstrap checkpoint for {stem}")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if meta.get("status") != "COMPLETE" or meta.get("npz_sha256") != sha256_file(npz_path):
            raise RuntimeError(f"Checkpoint metadata/hash failure for {stem}")
        if int(meta.get("bootstrap_replicates", -1)) != reps or int(meta.get("base_seed", -1)) != seed:
            raise RuntimeError(f"Checkpoint seed/replicate mismatch for {stem}")
        cell_points[stem] = meta["point_effects"]
        cell_audits.append(meta["audit"])
        config = meta["config"]
        target = meta["target"]
        with np.load(npz_path, allow_pickle=False) as z:
            for weighting in WEIGHTINGS:
                for unit in BOOTSTRAPS:
                    cell_boots[weighting][unit][stem] = {}
                    for endpoint in ENDPOINTS:
                        arr = np.asarray(z[f"{weighting}__{unit}__{endpoint}"], dtype=np.float64)
                        if arr.shape != (reps,) or not np.isfinite(arr).all():
                            raise RuntimeError(f"Invalid bootstrap array {stem}/{weighting}/{unit}/{endpoint}")
                        cell_boots[weighting][unit][stem][endpoint] = arr
                        cell_effect_rows.append({
                            "cell": stem, "config": config, "target": target,
                            "weighting": weighting, "bootstrap_unit": unit, "endpoint": endpoint,
                            "point_effect": float(cell_points[stem][weighting][endpoint]),
                            "bootstrap_se": float(np.std(arr, ddof=1)),
                            "ci95_lower": float(np.quantile(arr, 0.025)),
                            "ci95_upper": float(np.quantile(arr, 0.975)),
                            "records": int(meta["audit"]["records"]),
                            "images": int(meta["audit"]["images"]),
                            "hashes": int(meta["audit"]["unique_sha256"]),
                        })

    if len(cell_audits) != 15 or sum(bool(a["affected_by_P2"]) for a in cell_audits) != 8:
        raise RuntimeError("Aggregation requires 15 cell checkpoints including exactly eight P2-corrected cells")
    if sum(int(a["cross_fold_sha_groups_analysis"]) for a in cell_audits) != 0:
        raise RuntimeError("Checkpoint audit contains residual cross-fold SHA groups")

    config_rows, coprimary_rows, meta_rows, pi_rows = [], [], [], []
    bootstrap_dir = outdir / "configuration_bootstrap"
    bootstrap_dir.mkdir(parents=True, exist_ok=False)
    for weighting in WEIGHTINGS:
        for unit in BOOTSTRAPS:
            variant = f"{weighting}__{unit}"
            config_boots = {c: {} for c in CONFIG_TARGETS}
            config_points = {c: {} for c in CONFIG_TARGETS}
            for config, targets in CONFIG_TARGETS.items():
                for endpoint in ENDPOINTS:
                    target_point = [float(cell_points[f"{config}__{target}"][weighting][endpoint]) for target in targets]
                    target_boot = [cell_boots[weighting][unit][f"{config}__{target}"][endpoint] for target in targets]
                    effect = float(np.mean(target_point))
                    boot_array = np.mean(np.stack(target_boot, axis=0), axis=0)
                    config_points[config][endpoint] = effect
                    config_boots[config][endpoint] = boot_array
                    config_rows.append({
                        "variant": variant, "weighting": weighting, "bootstrap_unit": unit,
                        "config": config, "endpoint": endpoint, "equal_domain_effect": effect,
                        "target_effect_1": target_point[0], "target_effect_2": target_point[1],
                        "target_effect_3": target_point[2],
                        "negative_target_count": int(np.sum(np.asarray(target_point) < 0)),
                        "bootstrap_se": float(np.std(boot_array, ddof=1)),
                        "ci95_lower": float(np.quantile(boot_array, 0.025)),
                        "ci95_upper": float(np.quantile(boot_array, 0.975)),
                        "p_one_sided_raw": centered_bootstrap_p_negative(effect, boot_array),
                    })
            for endpoint in ENDPOINTS:
                ids = [i for i, r in enumerate(config_rows) if r["variant"] == variant and r["endpoint"] == endpoint]
                adj = holm_adjust(np.array([config_rows[i]["p_one_sided_raw"] for i in ids], dtype=float))
                for i, p_adj in zip(ids, adj):
                    config_rows[i]["p_holm"] = float(p_adj)
                    config_rows[i]["endpoint_support"] = bool(config_rows[i]["equal_domain_effect"] < 0 and p_adj < ALPHA)
            for config, targets in CONFIG_TARGETS.items():
                payload = {endpoint: config_boots[config][endpoint] for endpoint in ENDPOINTS}
                for target in targets:
                    for endpoint in ENDPOINTS:
                        payload[f"{target}__{endpoint}"] = cell_boots[weighting][unit][f"{config}__{target}"][endpoint]
                np.savez_compressed(bootstrap_dir / f"{variant}__{config}.npz", **payload)
            for config in CONFIG_TARGETS:
                rows = [r for r in config_rows if r["variant"] == variant and r["config"] == config]
                r_all = next(r for r in rows if r["endpoint"] == "all")
                r_low = next(r for r in rows if r["endpoint"] == "low25")
                coprimary_rows.append({
                    "variant": variant, "weighting": weighting, "bootstrap_unit": unit, "config": config,
                    "DeltaLL_all": r_all["equal_domain_effect"], "DeltaLL_all_p_holm": r_all["p_holm"],
                    "DeltaLL_all_support": r_all["endpoint_support"],
                    "DeltaLL_low25": r_low["equal_domain_effect"], "DeltaLL_low25_p_holm": r_low["p_holm"],
                    "DeltaLL_low25_support": r_low["endpoint_support"],
                    "co_primary_configuration_support": bool(r_all["endpoint_support"] and r_low["endpoint_support"]),
                })
            for endpoint in ENDPOINTS:
                effects = np.array([config_points[c][endpoint] for c in CONFIG_TARGETS], dtype=float)
                variances = np.array([np.var(config_boots[c][endpoint], ddof=1) for c in CONFIG_TARGETS], dtype=float)
                meta = hartung_knapp(effects, variances)
                meta.update({"variant": variant, "weighting": weighting, "bootstrap_unit": unit, "endpoint": endpoint})
                meta["direction_consistency_pass"] = bool(meta["negative_direction_count"] >= 4)
                meta["general_endpoint_support"] = bool(meta["ci95_upper"] < 0 and meta["direction_consistency_pass"])
                meta_rows.append(meta)
                pi = prediction_interval(effects, variances, meta)
                pi.update({"variant": variant, "weighting": weighting, "bootstrap_unit": unit, "endpoint": endpoint})
                pi_rows.append(pi)

    original_cfg = pd.read_csv(root / "results/stage2d_cluster_inference/stage2d_configuration_effects.csv")
    original_cell = pd.read_csv(root / "results/stage2d_cluster_inference/stage2d_cell_cluster_effects.csv")
    comparison_rows, paired_change_rows = [], []
    for config, targets in CONFIG_TARGETS.items():
        for endpoint in ENDPOINTS:
            old = float(original_cfg[(original_cfg.config == config) & (original_cfg.endpoint == endpoint)].equal_domain_effect.iloc[0])
            new = float(np.mean([cell_points[f"{config}__{target}"]["record_weighted"][endpoint] for target in targets]))
            comparison_rows.append({"level": "configuration", "cell": "", "config": config, "target": "",
                "endpoint": endpoint, "original_frozen_effect": old, "corrected_record_weighted_effect": new,
                "absolute_change": new-old, "direction_changed": bool((old < 0) != (new < 0))})
            old_boot = np.load(root / "results/stage2d_cluster_inference" / f"{config}_configuration_bootstrap.npz", allow_pickle=False)[endpoint]
            new_boot = np.mean(np.stack([cell_boots["record_weighted"]["image_id"][f"{config}__{target}"][endpoint]
                                         for target in targets], axis=0), axis=0)
            diff = new_boot-old_boot
            paired_change_rows.append({"config": config, "endpoint": endpoint, "paired_change_point": new-old,
                "paired_change_bootstrap_se": float(np.std(diff, ddof=1)),
                "paired_change_ci95_lower": float(np.quantile(diff, 0.025)),
                "paired_change_ci95_upper": float(np.quantile(diff, 0.975)),
                "bootstrap_replicates": reps, "pairing": "same frozen image-ID resample seed as Stage2D"})
            for target in targets:
                old_cell = float(original_cell[(original_cell.config == config) & (original_cell.target == target)]["DeltaLL_all" if endpoint == "all" else "DeltaLL_low25"].iloc[0])
                new_cell = float(cell_points[f"{config}__{target}"]["record_weighted"][endpoint])
                comparison_rows.append({"level": "cell", "cell": f"{config}__{target}", "config": config, "target": target,
                    "endpoint": endpoint, "original_frozen_effect": old_cell, "corrected_record_weighted_effect": new_cell,
                    "absolute_change": new_cell-old_cell, "direction_changed": bool((old_cell < 0) != (new_cell < 0))})

    pd.DataFrame(cell_audits).to_csv(outdir / "FULL_15_CELL_SHA256_FOLD_AUDIT.csv", index=False)
    pd.DataFrame(cell_effect_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_CELL_EFFECTS.csv", index=False)
    pd.DataFrame(config_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_CONFIGURATION_EFFECTS.csv", index=False)
    pd.DataFrame(coprimary_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_COPRIMARY_STATUS.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_REML_HK.csv", index=False)
    pd.DataFrame(pi_rows).to_csv(outdir / "STAGE2D_SENSITIVITY_PREDICTION_INTERVALS.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(outdir / "ORIGINAL_VS_CORRECTED_EFFECTS.csv", index=False)
    pd.DataFrame(paired_change_rows).to_csv(outdir / "PAIRED_IMAGE_BOOTSTRAP_CHANGE.csv", index=False)

    result = {"cell_audits": cell_audits, "n_cells": len(cell_audits),
              "n_affected_cells": sum(bool(a["affected_by_P2"]) for a in cell_audits),
              "original_crossfold_sha_groups": sum(int(a["cross_fold_sha_groups_original"]) for a in cell_audits),
              "analysis_crossfold_sha_groups": sum(int(a["cross_fold_sha_groups_analysis"]) for a in cell_audits),
              "cell_effect_rows": len(cell_effect_rows), "configuration_effect_rows": len(config_rows),
              "coprimary_rows": len(coprimary_rows), "meta_rows": len(meta_rows), "prediction_interval_rows": len(pi_rows)}
    baseline_summary = json.loads((outdir / "FROZEN_STAGE2D_RECONSTRUCTION_SUMMARY.json").read_text(encoding="utf-8"))
    cfg_df = pd.DataFrame(config_rows)
    meta_df = pd.DataFrame(meta_rows)
    pi_df = pd.DataFrame(pi_rows)
    primary_cfg = cfg_df[cfg_df.variant == "record_weighted__sha256"]
    primary_meta = meta_df[meta_df.variant == "record_weighted__sha256"]
    primary_pi = pi_df[pi_df.variant == "record_weighted__sha256"]
    summary = {
        "status": "R03_FINAL_STAGE2D_SENSITIVITY_COMPLETE", "created_local_runtime": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(root), "output": str(outdir), "bootstrap_replicates": reps, "base_seed": seed,
        "runner_sha256": sha256_file(Path(__file__).resolve()), "baseline_reconstruction": baseline_summary,
        "full_15_cell_sha256_audit": {"cells": result["n_cells"], "P2_corrected_cells": result["n_affected_cells"],
            "original_crossfold_sha_groups": result["original_crossfold_sha_groups"], "analysis_crossfold_sha_groups": result["analysis_crossfold_sha_groups"]},
        "primary_corrected_sensitivity": {"variant": "record_weighted__sha256",
            "configuration_effects": primary_cfg.to_dict("records"), "random_effects_meta": primary_meta.to_dict("records"),
            "prediction_intervals": primary_pi.to_dict("records"),
            "co_primary_configuration_support_count": int(pd.DataFrame(coprimary_rows).query("variant == 'record_weighted__sha256'")["co_primary_configuration_support"].sum())},
        "all_sensitivity_variants": [f"{w}__{b}" for w in WEIGHTINGS for b in BOOTSTRAPS],
        "result_counts": result,
        "interpretation_guardrail": "This is a separately versioned post-audit sensitivity. It does not replace frozen R02 Stage2D results. Only record_weighted__sha256 is the principal corrected sensitivity; the other five combinations are diagnostic/exploratory.",
        "frozen_R02_modified": False, "P2_inputs_modified": False,
        "python_version": sys.version, "numpy_version": np.__version__, "pandas_version": pd.__version__,
    }
    (outdir / "R03_FINAL_STAGE2D_SENSITIVITY_REPORT.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    checksum_count = write_output_checksums(outdir)
    print("R03 FINAL STAGE2D SENSITIVITY COMPLETE", flush=True)
    print("PRIMARY VARIANT: record_weighted__sha256", flush=True)
    print(primary_cfg[["config", "endpoint", "equal_domain_effect", "negative_target_count", "bootstrap_se", "ci95_lower", "ci95_upper", "p_holm", "endpoint_support"]].to_string(index=False), flush=True)
    print(primary_meta[["endpoint", "pooled_effect", "tau2_REML", "ci95_lower", "ci95_upper", "negative_direction_count", "general_endpoint_support"]].to_string(index=False), flush=True)
    print(primary_pi[["endpoint", "PI95_lower", "PI95_upper", "broad_track_endpoint_PI_pass"]].to_string(index=False), flush=True)
    print("OUTPUT CHECKSUM ENTRIES:", checksum_count, flush=True)


def write_output_checksums(outdir: Path) -> int:
    rows = []
    for path in sorted(outdir.rglob("*")):
        if path.is_file() and path.name != "OUTPUT_SHA256SUMS.txt":
            rows.append(f"{sha256_file(path)}  {path.relative_to(outdir).as_posix()}")
    (outdir / "OUTPUT_SHA256SUMS.txt").write_text("\n".join(rows)+"\n", encoding="utf-8")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer"))
    ap.add_argument("--out", type=Path, default=Path("PAPER_A_DERIVED_WORKSPACE/R03_FINAL_STAGE2D_SENSITIVITY_20261126_01"))
    ap.add_argument("--bootstrap-reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260827)
    ap.add_argument("--stage", choices=["preflight", "baseline", "bootstrap", "aggregate"], default="preflight")
    ap.add_argument("--cell-start", type=int, default=0, help="Zero-based inclusive cell index for --stage bootstrap")
    ap.add_argument("--cell-end", type=int, default=15, help="Zero-based exclusive cell index for --stage bootstrap")
    ap.add_argument("--preflight-only", action="store_true", help="Backward-compatible alias for --stage preflight")
    args = ap.parse_args()
    if args.bootstrap_reps != 10000:
        raise SystemExit("This locked R03 run requires exactly 10000 bootstrap replicates.")
    root = args.root.resolve()
    outdir = args.out if args.out.is_absolute() else root / args.out
    outdir = outdir.resolve()
    stage = "preflight" if args.preflight_only else args.stage
    print(f"PAPER A R03 FINAL STAGE2D SENSITIVITY | stage={stage}", flush=True)
    print("root:", root, flush=True)
    print("output:", outdir, flush=True)
    if stage == "preflight":
        stage_preflight(root, outdir, args.bootstrap_reps, args.seed)
    elif stage == "baseline":
        stage_baseline(root, outdir, args.bootstrap_reps, args.seed)
    elif stage == "bootstrap":
        stage_bootstrap(root, outdir, args.bootstrap_reps, args.seed, args.cell_start, args.cell_end)
    elif stage == "aggregate":
        stage_aggregate(root, outdir, args.bootstrap_reps, args.seed)


if __name__ == "__main__":
    main()
