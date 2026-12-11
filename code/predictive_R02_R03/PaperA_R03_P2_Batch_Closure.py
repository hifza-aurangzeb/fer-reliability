#!/usr/bin/env python3
"""Paper A R03 P2 batch closure runner.

Runs two bounded, CPU-only pre-submission analyses without modifying R02:
  A) SHA256-grouped Stage-2C cross-fitting correction for affected FER2013/RAF-DB cells.
  B) AffectNet Stage-1NC duplicate-exclusion and label-conflict sensitivity.

All outputs are written to a new R03 directory. Existing evidence is read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DEFAULT = Path('${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer')
OUT_REL_DEFAULT = Path('PAPER_A_DERIVED_WORKSPACE/R03_P2_BATCH_CLOSURE_20261115_01')
PACKAGE = 'PAPER_A_EVIDENCE_PACKAGE_V2'
PRIMARY_CONFIGS = [
    'D3FER_AffectNet', 'FERMam_AffectNet', 'FERMam_RAF',
    'POSTERPP_AffectNet', 'POSTERPP_RAF'
]
BASE = ['absolute_pair_margin', 'msp', 'entropy', 'top2_margin']
TARGET_META = {
    'fer2013': ('FER2013', 'val'),
    'rafdb': ('RAF-DB', 'test'),
}
STAGE2_DIR = Path('01_primary_evidence/02_label_grounded_pair_records/stage2b_label_grounded')
STAGE2C_DIR = Path('01_primary_evidence/03_oof_incremental_prediction/stage2c_oof_m0_vs_mcv')
STAGE1NC_DIR = Path('01_primary_evidence/01_measurement_repeatability/stage1nc_non_ceiling_repeatability')
MANIFEST_REL = Path('03_provenance/dataset_integrity/cross_dataset/cross_dataset_perceptual_hash_manifest.csv')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def norm_path(value) -> str:
    if pd.isna(value):
        return ''
    return os.path.normpath(str(value).strip())


def norm_token(value) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(value).lower())


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.strip().str.lower().isin({'1', 'true', 'yes', 'y'})


def read_root_manifest(path: Path) -> dict[str, str]:
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.strip():
            continue
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        rel = parts[1].lstrip('./').replace('\\', '/')
        prefix = PACKAGE + '/'
        if rel.startswith(prefix):
            rel = rel[len(prefix):]
        out[rel] = parts[0].lower()
    return out


def verify_registered(path: Path, root: Path, root_manifest: dict[str, str], strict: bool):
    rel = path.relative_to(root / PACKAGE).as_posix()
    expected = root_manifest.get(rel)
    actual = sha256_file(path)
    if expected is None:
        if strict:
            raise RuntimeError(f'Input absent from frozen root manifest: {rel}')
        return actual, 'NOT_REGISTERED'
    if actual != expected:
        raise RuntimeError(f'Frozen input hash mismatch: {rel}; expected={expected}; actual={actual}')
    return actual, 'MATCH'


def make_encoder():
    try:
        return OneHotEncoder(handle_unknown='error', sparse_output=False, dtype=np.float64)
    except TypeError:
        return OneHotEncoder(handle_unknown='error', sparse=False, dtype=np.float64)


def fit_lr(X, y):
    model = LogisticRegression(
        penalty='l2', C=1.0, solver='lbfgs',
        class_weight=None, max_iter=5000
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(X, y)
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    if convergence:
        raise RuntimeError('LogisticRegression convergence warning: ' + ' | '.join(convergence))
    return model


def fit_stage2c_oof(frame: pd.DataFrame, fold_col: str):
    """Fit M0/MCV OOF models using the supplied fold assignment."""
    n = len(frame)
    p0 = np.full(n, np.nan, dtype=np.float64)
    p1 = np.full(n, np.nan, dtype=np.float64)
    folds = sorted(pd.to_numeric(frame[fold_col], errors='raise').astype(int).unique().tolist())
    if folds != [0, 1, 2, 3, 4]:
        raise RuntimeError(f'Expected five folds [0..4], found {folds}')

    for fold in range(5):
        test_mask = pd.to_numeric(frame[fold_col]).to_numpy(dtype=int) == fold
        train = frame.loc[~test_mask]
        test = frame.loc[test_mask]
        if train.empty or test.empty:
            raise RuntimeError(f'Empty train/test partition at fold {fold}')
        if set(train['image_id'].astype(str)) & set(test['image_id'].astype(str)):
            raise RuntimeError(f'image_id leakage at fold {fold}')

        scaler = StandardScaler()
        xb_train = scaler.fit_transform(train[BASE].to_numpy(dtype=float))
        xb_test = scaler.transform(test[BASE].to_numpy(dtype=float))
        encoder = make_encoder()
        xp_train = encoder.fit_transform(train[['pair_id']].astype(str))
        xp_test = encoder.transform(test[['pair_id']].astype(str))
        X0_train = np.hstack([xb_train, xp_train])
        X0_test = np.hstack([xb_test, xp_test])

        q_scaler = StandardScaler()
        q_train = q_scaler.fit_transform(train[['qcv']].to_numpy(dtype=float))
        q_test = q_scaler.transform(test[['qcv']].to_numpy(dtype=float))
        X1_train = np.hstack([X0_train, q_train])
        X1_test = np.hstack([X0_test, q_test])
        y_train = train['pair_error'].astype(int).to_numpy()

        p0[test_mask] = fit_lr(X0_train, y_train).predict_proba(X0_test)[:, 1]
        p1[test_mask] = fit_lr(X1_train, y_train).predict_proba(X1_test)[:, 1]

    if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
        raise RuntimeError('Non-finite or missing OOF predictions')
    return p0, p1


def metric_rows(frame: pd.DataFrame, p0: np.ndarray, p1: np.ndarray,
                fold_name: str, weighting: str, weights: np.ndarray | None = None):
    rows = []
    y_all = frame['pair_error'].astype(int).to_numpy()
    low = as_bool(frame['low25'])
    for subset, mask in [('all', np.ones(len(frame), dtype=bool)), ('low25', low.to_numpy())]:
        if not mask.any():
            continue
        y = y_all[mask]
        w = None if weights is None else weights[mask]
        ll0 = log_loss(y, p0[mask], labels=[0, 1], sample_weight=w)
        ll1 = log_loss(y, p1[mask], labels=[0, 1], sample_weight=w)
        br0 = brier_score_loss(y, p0[mask], sample_weight=w)
        br1 = brier_score_loss(y, p1[mask], sample_weight=w)
        rows.append({
            'subset': subset, 'fold_version': fold_name, 'weighting': weighting,
            'records': int(mask.sum()),
            'images': int(frame.loc[mask, 'image_id'].nunique()),
            'M0_logloss': float(ll0), 'MCV_logloss': float(ll1),
            'DeltaLL_MCV_minus_M0': float(ll1 - ll0),
            'M0_brier': float(br0), 'MCV_brier': float(br1),
            'DeltaBrier_MCV_minus_M0': float(br1 - br0),
        })
    return rows


def stage2c_batch(root: Path, pkg: Path, manifest: pd.DataFrame, outdir: Path,
                  root_manifest: dict[str, str], strict_hashes: bool):
    pair_dir = pkg / STAGE2_DIR
    oof_dir = pkg / STAGE2C_DIR
    rows_metrics, rows_groups, rows_folds, rows_class_folds, rows_provenance = [], [], [], [], []
    corrected_frames = {}
    prediction_dir = outdir / 'stage2c_corrected_oof'
    prediction_dir.mkdir(parents=True, exist_ok=False)

    manifest = manifest.copy()
    manifest['basename'] = manifest['absolute_path'].astype(str).map(lambda x: Path(x).name)
    manifest['_dataset_norm'] = manifest['dataset'].map(norm_token)
    manifest['_split_norm'] = manifest['split'].astype(str).str.lower().str.strip()
    manifest['_role_norm'] = manifest['split_role'].astype(str).str.lower().str.strip()

    processed = 0
    for pair_path in sorted(pair_dir.glob('*_label_grounded_pairs.csv.gz')):
        stem = pair_path.name.replace('_label_grounded_pairs.csv.gz', '')
        if '__' not in stem:
            continue
        config, target = stem.split('__', 1)
        target_key = target.lower()
        if config not in PRIMARY_CONFIGS or target_key not in TARGET_META:
            continue

        dataset_name, split_name = TARGET_META[target_key]
        eval_manifest = manifest[
            (manifest['_dataset_norm'] == norm_token(dataset_name)) &
            (manifest['_split_norm'] == split_name) &
            (manifest['_role_norm'] == 'eval')
        ].copy()
        if eval_manifest.empty:
            raise RuntimeError(f'{stem}: no target evaluation rows in manifest')
        basename_counts = eval_manifest['basename'].value_counts()
        ambiguous_names = set(basename_counts[basename_counts != 1].index)
        if ambiguous_names:
            raise RuntimeError(f'{stem}: manifest has non-unique basenames in target eval split: {len(ambiguous_names)}')

        frame = pd.read_csv(pair_path)
        required = {'image_id', 'path', 'fold', 'true_class', 'pair_id', 'pair_error', 'low25',
                    'absolute_pair_margin', 'msp', 'entropy', 'top2_margin', 'qcv'}
        missing = required - set(frame.columns)
        if missing:
            raise RuntimeError(f'{stem}: pair file missing columns {sorted(missing)}')
        frame['basename'] = frame['path'].astype(str).map(lambda x: Path(x).name)
        frame = frame.merge(
            eval_manifest[['basename', 'sha256', 'label']],
            on='basename', how='left', validate='many_to_one'
        )
        if frame['sha256'].isna().any():
            raise RuntimeError(f'{stem}: {int(frame.sha256.isna().sum())} pair rows did not map to target eval manifest')

        # Image-level records must be unique and internally consistent.
        image = frame[['image_id', 'path', 'basename', 'sha256', 'fold', 'true_class', 'label']].drop_duplicates()
        if image['image_id'].duplicated().any():
            raise RuntimeError(f'{stem}: image_id maps to multiple paths/hashes/folds/classes')
        image['fold_original'] = pd.to_numeric(image['fold'], errors='raise').astype(int)
        if set(image['fold_original'].unique()) != {0, 1, 2, 3, 4}:
            raise RuntimeError(f'{stem}: original folds are not exactly 0..4')

        # Exact SHA256 groups are the unit that must not cross outer folds.
        group_stats = image.groupby('sha256').agg(
            n_image_ids=('image_id', 'nunique'),
            n_folds=('fold_original', 'nunique'),
            original_folds=('fold_original', lambda x: ','.join(map(str, sorted(set(x))))),
            image_ids=('image_id', lambda x: '|'.join(sorted(map(str, set(x))))),
            manifest_labels=('label', lambda x: '|'.join(sorted(set(map(str, x.dropna()))))),
            true_classes=('true_class', lambda x: '|'.join(sorted(set(map(str, x.dropna())))))
        ).reset_index()
        cross = group_stats[group_stats['n_folds'] > 1].copy()
        same_fold_dup = group_stats[(group_stats['n_image_ids'] > 1) & (group_stats['n_folds'] == 1)].copy()

        fold_by_hash = {}
        for sha, grp in image.groupby('sha256'):
            vals = grp['fold_original'].astype(int).tolist()
            counts = pd.Series(vals).value_counts()
            max_count = counts.max()
            chosen = int(min(counts[counts == max_count].index))
            fold_by_hash[sha] = chosen

        image['fold_corrected'] = image['sha256'].map(fold_by_hash).astype(int)
        image['moved'] = image['fold_corrected'] != image['fold_original']
        image_map = image.set_index('image_id')['fold_corrected'].to_dict()
        frame['fold_original'] = pd.to_numeric(frame['fold'], errors='raise').astype(int)
        frame['fold_corrected'] = frame['image_id'].map(image_map).astype(int)

        # Corrected SHA grouping must be clean, and all six pairs must inherit one fold.
        corrected_cross = image.groupby('sha256')['fold_corrected'].nunique()
        if int((corrected_cross > 1).sum()) != 0:
            raise RuntimeError(f'{stem}: corrected fold assignment still splits exact hashes')
        pair_fold_conflicts = int(frame.groupby('image_id')['fold_corrected'].nunique().gt(1).sum())
        if pair_fold_conflicts:
            raise RuntimeError(f'{stem}: image-to-pair fold inconsistency after correction')


        # ------------------------------------------------------------------
        # Validate and align the ORIGINAL FROZEN Stage-2C OOF predictions.
        #
        # Do not refit original folds. Historical model parameters and
        # predictions have already been independently reconstructed.
        # The saved OOF predictions are the authoritative original baseline.
        # ------------------------------------------------------------------

        oof_path = oof_dir / f'{stem}_oof_predictions.csv.gz'

        if not oof_path.is_file():
            raise RuntimeError(
                f'{stem}: frozen Stage-2C OOF prediction file missing: {oof_path}'
            )

        saved = pd.read_csv(oof_path)

        key = ['image_id', 'pair_id']

        if saved.duplicated(key).any() or frame.duplicated(key).any():
            raise RuntimeError(
                f'{stem}: image_id/pair_id is not a unique OOF join key'
            )

        if len(saved) != len(frame):
            raise RuntimeError(
                f'{stem}: saved OOF row count mismatch: '
                f'saved={len(saved)}, current={len(frame)}'
            )

        saved_cols = key + [
            'fold',
            'p_error_m0_oof',
            'p_error_mcv_oof'
        ]

        missing_saved = set(saved_cols) - set(saved.columns)

        if missing_saved:
            raise RuntimeError(
                f'{stem}: saved OOF missing columns: {sorted(missing_saved)}'
            )

        compare = frame[key + ['fold_original']].copy()

        compare['_row_order'] = np.arange(len(compare))

        compare = compare.merge(
            saved[saved_cols],
            on=key,
            how='left',
            validate='one_to_one',
            indicator=True,
            sort=False
        )

        if not compare['_merge'].eq('both').all():
            missing_count = int(
                (~compare['_merge'].eq('both')).sum()
            )

            raise RuntimeError(
                f'{stem}: {missing_count} original OOF records '
                'failed keyed alignment'
            )

        compare = (
            compare
            .sort_values('_row_order')
            .reset_index(drop=True)
        )

        saved_fold = pd.to_numeric(
            compare['fold'],
            errors='coerce'
        )

        fold_mismatches = int(
            (
                saved_fold.to_numpy(dtype=float)
                != compare['fold_original'].to_numpy(dtype=float)
            ).sum()
        )

        if fold_mismatches:
            raise RuntimeError(
                f'{stem}: saved OOF fold differs from original '
                f'image fold for {fold_mismatches} records'
            )

        original_p0 = pd.to_numeric(
            compare['p_error_m0_oof'],
            errors='raise'
        ).to_numpy(dtype=np.float64)

        original_p1 = pd.to_numeric(
            compare['p_error_mcv_oof'],
            errors='raise'
        ).to_numpy(dtype=np.float64)

        if not (
            np.isfinite(original_p0).all()
            and np.isfinite(original_p1).all()
        ):
            raise RuntimeError(
                f'{stem}: original saved OOF probabilities '
                'contain non-finite values'
            )

        if (
            ((original_p0 < 0) | (original_p0 > 1)).any()
            or
            ((original_p1 < 0) | (original_p1 > 1)).any()
        ):
            raise RuntimeError(
                f'{stem}: original saved OOF probabilities '
                'fall outside [0, 1]'
            )

        print(
            f'[Stage2C PASS] {stem}: '
            f'cross-fold hash groups {len(cross)} -> 0; '
            f'moved images={int(image.moved.sum())}; '
            'original baseline=frozen saved OOF; '
            'corrected refit pending'
        )

        # ------------------------------------------------------------------
        # Refit ONLY the SHA256-grouped corrected folds.
        # ------------------------------------------------------------------

        corrected_p0, corrected_p1 = fit_stage2c_oof(
            frame,
            'fold_corrected'
        )

        print(
            f'[Stage2C REFIT PASS] {stem}: '
            'corrected-fold M0/MCV OOF predictions fitted'
        )

        # Equalize exact-image groups for a duplicate-weighting sensitivity.
        n_per_hash = image.groupby('sha256')['image_id'].nunique().to_dict()
        image_hash = image.set_index('image_id')['sha256'].to_dict()
        unique_hash_weights = frame['image_id'].map(
            lambda image_id: 1.0 / n_per_hash[image_hash[image_id]]
        ).to_numpy(dtype=float)

        # Save all corrected OOF rows with original/corrected fold and predictions.
        pred_out = frame.copy()
        pred_out['p_error_m0_original_saved_oof'] = original_p0
        pred_out['p_error_mcv_original_saved_oof'] = original_p1
        pred_out['p_error_m0_sha256_grouped_oof'] = corrected_p0
        pred_out['p_error_mcv_sha256_grouped_oof'] = corrected_p1
        pred_out.to_csv(prediction_dir / f'{stem}_sha256_grouped_oof.csv.gz', index=False, compression='gzip')
        corrected_frames[stem] = pred_out[['image_id', 'pair_id', 'pair_error', 'low25',
                                           'p_error_m0_sha256_grouped_oof',
                                           'p_error_mcv_sha256_grouped_oof']].copy()

        for version, p0, p1 in [
            ('original_saved_oof', original_p0, original_p1),
            ('sha256_grouped', corrected_p0, corrected_p1),
        ]:
            rows_metrics.extend(metric_rows(frame, p0, p1, version, 'record_weighted'))
            rows_metrics.extend(metric_rows(frame, p0, p1, version, 'unique_sha256_weighted', unique_hash_weights))

        for r in cross.to_dict('records'):
            rows_groups.append({
                'cell': stem, 'target': target_key,
                'sha256': r['sha256'], 'n_image_ids': int(r['n_image_ids']),
                'original_folds': r['original_folds'], 'image_ids': r['image_ids'],
                'manifest_labels': r['manifest_labels'], 'true_classes': r['true_classes'],
                'label_conflict_within_hash': len(str(r['manifest_labels']).split('|')) > 1,
                'corrected_fold': int(fold_by_hash[r['sha256']]),
                'moved_image_ids': int(image[(image.sha256 == r['sha256']) & image.moved].shape[0]),
            })
        for r in same_fold_dup.to_dict('records'):
            rows_groups.append({
                'cell': stem, 'target': target_key,
                'sha256': r['sha256'], 'n_image_ids': int(r['n_image_ids']),
                'original_folds': r['original_folds'], 'image_ids': r['image_ids'],
                'manifest_labels': r['manifest_labels'], 'true_classes': r['true_classes'],
                'label_conflict_within_hash': len(str(r['manifest_labels']).split('|')) > 1,
                'corrected_fold': int(fold_by_hash[r['sha256']]),
                'moved_image_ids': 0,
            })

        for fold in range(5):
            original_count = int((image.fold_original == fold).sum())
            corrected_count = int((image.fold_corrected == fold).sum())
            rows_folds.append({
                'cell': stem, 'target': target_key, 'fold': fold,
                'original_images': original_count, 'corrected_images': corrected_count,
                'difference': corrected_count - original_count,
            })

        class_values = sorted(image['true_class'].dropna().unique().tolist(), key=lambda x: str(x))
        for fold in range(5):
            for cls in class_values:
                n_orig = int(((image.fold_original == fold) & (image.true_class == cls)).sum())
                n_corr = int(((image.fold_corrected == fold) & (image.true_class == cls)).sum())
                rows_class_folds.append({
                    'cell': stem, 'target': target_key, 'fold': fold,
                    'true_class': cls, 'original_images': n_orig,
                    'corrected_images': n_corr, 'difference': n_corr - n_orig,
                })

        rows_provenance.append({
            'cell': stem, 'target': target_key, 'dataset': dataset_name,
            'manifest_split': split_name, 'n_pair_records': len(frame),
            'n_images': image.image_id.nunique(), 'n_hashes': image.sha256.nunique(),
            'cross_fold_hash_groups_original': len(cross),
            'same_fold_duplicate_hash_groups': len(same_fold_dup),
            'images_moved': int(image.moved.sum()),
            'cross_fold_hash_groups_corrected': int((corrected_cross > 1).sum()),
            'image_pair_fold_conflicts_corrected': pair_fold_conflicts,
            'original_prediction_source': 'frozen_saved_oof_predictions',
            'original_prediction_key_alignment': 'PASS',
            'original_prediction_fold_alignment': 'PASS',
            'status': 'PASS',
        })
        processed += 1
        print(f'[Stage2C COMPLETE] {stem}: cross-fold hash groups {len(cross)} -> 0; moved images={int(image.moved.sum())}; original baseline=frozen saved OOF; corrected SHA256-grouped OOF saved')

    if processed != 8:
        raise RuntimeError(f'Expected 8 affected primary Stage-2C cells (5 FER2013 + 3 RAF-DB); processed {processed}')

    pd.DataFrame(rows_metrics).to_csv(outdir / 'STAGE2C_CORRECTED_METRICS.csv', index=False)
    pd.DataFrame(rows_groups).to_csv(outdir / 'STAGE2C_DUPLICATE_GROUP_ASSIGNMENTS.csv', index=False)
    pd.DataFrame(rows_folds).to_csv(outdir / 'STAGE2C_FOLD_COUNTS.csv', index=False)
    pd.DataFrame(rows_class_folds).to_csv(outdir / 'STAGE2C_FOLD_CLASS_COUNTS.csv', index=False)
    pd.DataFrame(rows_provenance).to_csv(outdir / 'STAGE2C_CELL_PROVENANCE.csv', index=False)
    return rows_provenance, corrected_frames


def pair_centered_corr(df: pd.DataFrame) -> float:
    if len(df) < 3:
        return float('nan')
    a = df['qA_stoch'].to_numpy(dtype=np.float64)
    b = df['qB_stoch'].to_numpy(dtype=np.float64)
    pair = df['pair_id'].astype(str).to_numpy()
    codes, _ = pd.factorize(pair, sort=True)
    k = int(codes.max()) + 1
    count = np.bincount(codes, minlength=k).astype(np.float64)
    ma = np.bincount(codes, weights=a, minlength=k) / count
    mb = np.bincount(codes, weights=b, minlength=k) / count
    ac = a - ma[codes]
    bc = b - mb[codes]
    denom = math.sqrt(float(np.dot(ac, ac) * np.dot(bc, bc)))
    return float(np.dot(ac, bc) / denom) if denom > 0 else float('nan')


def bootstrap_pair_centered_ci(df: pd.DataFrame, reps: int, seed: int, batch_size: int = 256):
    """Image-cluster percentile bootstrap; pair means recomputed per replicate.

    Uses per-image/per-pair sufficient statistics, mathematically equivalent to
    resampling whole image clusters with replacement and recomputing within-pair
    centering in every replicate.
    """
    if df.empty:
        return float('nan'), float('nan'), 0
    img_codes, img_values = pd.factorize(df['image_index'].astype(str), sort=True)
    pair_codes, pair_values = pd.factorize(df['pair_id'].astype(str), sort=True)
    n_img, n_pair = len(img_values), len(pair_values)
    if n_img < 20 or n_pair < 2:
        return float('nan'), float('nan'), 0

    a = df['qA_stoch'].to_numpy(dtype=np.float64)
    b = df['qB_stoch'].to_numpy(dtype=np.float64)
    mats = [np.zeros((n_img, n_pair), dtype=np.float64) for _ in range(5)]
    count_m, sum_a, sum_b, sum_a2, sum_b2, sum_ab = [np.zeros((n_img, n_pair), dtype=np.float64) for _ in range(6)]
    np.add.at(count_m, (img_codes, pair_codes), 1.0)
    np.add.at(sum_a, (img_codes, pair_codes), a)
    np.add.at(sum_b, (img_codes, pair_codes), b)
    np.add.at(sum_a2, (img_codes, pair_codes), a * a)
    np.add.at(sum_b2, (img_codes, pair_codes), b * b)
    np.add.at(sum_ab, (img_codes, pair_codes), a * b)

    rng = np.random.default_rng(seed)
    probs = np.full(n_img, 1.0 / n_img, dtype=np.float64)
    vals = []
    done = 0
    while done < reps:
        batch = min(batch_size, reps - done)
        w = rng.multinomial(n_img, probs, size=batch).astype(np.float64)
        n = w @ count_m
        sa = w @ sum_a
        sb = w @ sum_b
        sa2 = w @ sum_a2
        sb2 = w @ sum_b2
        sab = w @ sum_ab
        valid = n > 0
        with np.errstate(divide='ignore', invalid='ignore'):
            cov_pair = np.where(valid, sab - (sa * sb / n), 0.0)
            va_pair = np.where(valid, sa2 - (sa * sa / n), 0.0)
            vb_pair = np.where(valid, sb2 - (sb * sb / n), 0.0)
        cov = cov_pair.sum(axis=1)
        va = np.maximum(va_pair.sum(axis=1), 0.0)
        vb = np.maximum(vb_pair.sum(axis=1), 0.0)
        denom = np.sqrt(va * vb)
        corr = np.divide(cov, denom, out=np.full(batch, np.nan), where=denom > 0)
        vals.extend(corr[np.isfinite(corr)].tolist())
        done += batch
    if len(vals) < max(100, int(0.95 * reps)):
        raise RuntimeError(f'Only {len(vals)}/{reps} valid bootstrap replicates')
    lo, hi = np.percentile(np.asarray(vals), [2.5, 97.5])
    return float(lo), float(hi), len(vals)


def stage1nc_batch(root: Path, pkg: Path, manifest: pd.DataFrame, outdir: Path,
                   bootstrap_reps: int, seed: int):
    stage_dir = pkg / STAGE1NC_DIR
    summary_path = stage_dir / 'stage1nc_configuration_summary.csv'
    if not summary_path.is_file():
        raise RuntimeError(f'Missing frozen Stage1NC summary: {summary_path}')
    frozen_summary = pd.read_csv(summary_path).set_index('config')

    m = manifest.copy()
    m['path_norm'] = m['absolute_path'].map(norm_path)
    m['_dataset_norm'] = m['dataset'].map(norm_token)
    m['_role_norm'] = m['split_role'].astype(str).str.lower().str.strip()
    if 'label' not in m.columns:
        raise RuntimeError('Manifest lacks the label column needed to adjudicate label-conflict overlap')

    aff = m[m['_dataset_norm'] == 'affectnet'].copy()
    role_labels = aff.dropna(subset=['sha256']).groupby('sha256').agg(
        roles=('_role_norm', lambda x: set(x.astype(str))),
        labels=('label', lambda x: set(x.dropna().astype(str))),
    )
    overlap_hashes = {
        h for h, row in role_labels.iterrows()
        if 'train' in row['roles'] and 'eval' in row['roles']
    }
    conflict_hashes = {
        h for h, row in role_labels.iterrows()
        if 'train' in row['roles'] and 'eval' in row['roles'] and len(row['labels']) > 1
    }
    if len(overlap_hashes) != 233:
        raise RuntimeError(f'Expected 233 AffectNet exact train/eval overlap hashes; found {len(overlap_hashes)}')
    if len(conflict_hashes) != 72:
        raise RuntimeError(f'Expected 72 conflicting-label overlap hashes; found {len(conflict_hashes)}')

    path_to_hash = aff.drop_duplicates('path_norm').set_index('path_norm')['sha256'].to_dict()
    configs = {
        'D3FER_AffectNet': 'd3fer_affectnet_stage1nc_records.csv.gz',
        'FERMam_AffectNet': 'fermam_affectnet_stage1nc_records.csv.gz',
        'POSTERPP_AffectNet': 'posterpp_affectnet_stage1nc_records.csv.gz',
    }
    rows = []
    for config, filename in configs.items():
        path = stage_dir / filename
        if not path.is_file():
            raise RuntimeError(f'Missing Stage1NC records: {path}')
        df = pd.read_csv(path)
        required = {'image_index', 'path', 'pair_id', 'qA_stoch', 'qB_stoch',
                    'nonceiling_union', 'nonceiling_strict', 'source_low25'}
        missing = required - set(df.columns)
        if missing:
            raise RuntimeError(f'{config}: Stage1NC records missing {sorted(missing)}')
        df['path_norm'] = df['path'].map(norm_path)
        df['sha256'] = df['path_norm'].map(path_to_hash)
        if df['sha256'].isna().any():
            raise RuntimeError(f'{config}: {int(df.sha256.isna().sum())} Stage1NC rows failed exact path-to-manifest mapping')
        if df['image_index'].nunique() != 3493:
            raise RuntimeError(f'{config}: expected 3,493 unique AffectNet eval images; found {df.image_index.nunique()}')
        image_sha = df[['image_index', 'sha256']].drop_duplicates()
        if image_sha['image_index'].duplicated().any():
            raise RuntimeError(f'{config}: image_index maps to multiple SHA256 values')
        if int(image_sha['sha256'].isin(overlap_hashes).sum()) != 233:
            raise RuntimeError(f'{config}: expected 233 overlap images; found {int(image_sha.sha256.isin(overlap_hashes).sum())}')
        if int(image_sha['sha256'].isin(conflict_hashes).sum()) != 72:
            raise RuntimeError(f'{config}: expected 72 conflicting-label overlap images; found {int(image_sha.sha256.isin(conflict_hashes).sum())}')

        # Reproduce the frozen point estimates before any exclusion analysis.
        subset_specs = {
            'all': np.ones(len(df), dtype=bool),
            'nonceiling_union': as_bool(df['nonceiling_union']).to_numpy(),
            'nonceiling_strict': as_bool(df['nonceiling_strict']).to_numpy(),
            'source_low25': as_bool(df['source_low25']).to_numpy(),
        }
        frozen = frozen_summary.loc[config]
        frozen_col = {
            'all': 'all_rho',
            'nonceiling_union': 'nonceiling_union_rho',
            'nonceiling_strict': 'nonceiling_strict_rho',
            'source_low25': 'source_low25_rho',
        }
        for subset, mask in subset_specs.items():
            observed = pair_centered_corr(df.loc[mask])
            expected = float(frozen[frozen_col[subset]])
            if not np.isfinite(observed) or abs(observed - expected) > 1e-8:
                raise RuntimeError(
                    f'{config}/{subset}: frozen point-estimate reproduction failed; observed={observed:.12f}, frozen={expected:.12f}'
                )

        populations = {
            'S0_original': np.ones(len(df), dtype=bool),
            'S1_exact_overlap_excluded': ~df['sha256'].isin(overlap_hashes).to_numpy(),
            'S2_label_conflict_excluded': ~df['sha256'].isin(conflict_hashes).to_numpy(),
        }
        for pop_name, pop_mask in populations.items():
            pop = df.loc[pop_mask].copy()
            image_count = pop['image_index'].nunique()
            for subset, _ in subset_specs.items():
                if subset == 'all':
                    sub = pop
                else:
                    sub = pop.loc[as_bool(pop[subset])].copy()
                rho = pair_centered_corr(sub)
                ci_lo = ci_hi = np.nan
                valid_boot = 0
                frozen_ci_lower = np.nan
                # The two preregistered Stage1NC gating populations receive image-cluster CIs.
                if subset in {'nonceiling_union', 'source_low25'}:
                    ci_lo, ci_hi, valid_boot = bootstrap_pair_centered_ci(
                        sub, reps=bootstrap_reps, seed=seed
                    )
                    if pop_name == 'S0_original':
                        frozen_ci_col = ('nonceiling_union_ci_lower' if subset == 'nonceiling_union'
                                         else 'source_low25_ci_lower')
                        frozen_ci_lower = float(frozen[frozen_ci_col])
                rows.append({
                    'config': config, 'population': pop_name, 'subset': subset,
                    'n_records': len(sub), 'n_images_population': image_count,
                    'n_images_subset': sub['image_index'].nunique(),
                    'rho_pair_centered': rho, 'ci95_lower': ci_lo,
                    'ci95_upper': ci_hi, 'valid_bootstrap_replicates': valid_boot,
                    'frozen_original_ci95_lower': frozen_ci_lower,
                    'bootstrap_ci_lower_minus_frozen': (ci_lo - frozen_ci_lower) if np.isfinite(frozen_ci_lower) else np.nan,
                    'bootstrap_ci_lower_matches_frozen_within_0_002': (abs(ci_lo - frozen_ci_lower) <= 0.002) if np.isfinite(frozen_ci_lower) and np.isfinite(ci_lo) else None,
                    'gate_rho_ge_0_50': bool(rho >= 0.50) if np.isfinite(rho) else False,
                    'gate_ci_lower_gt_0_30': bool(ci_lo > 0.30) if np.isfinite(ci_lo) else None,
                })
        print(f'[Stage1NC PASS] {config}: frozen point estimates reproduced; overlap-excluded and conflict-excluded populations analyzed')

    pd.DataFrame(rows).to_csv(outdir / 'STAGE1NC_AFFECTNET_OVERLAP_SENSITIVITY.csv', index=False)
    pd.DataFrame([
        {'quantity': 'AffectNet exact train/eval overlap hashes', 'count': len(overlap_hashes)},
        {'quantity': 'AffectNet conflicting-label overlap hashes', 'count': len(conflict_hashes)},
    ]).to_csv(outdir / 'STAGE1NC_OVERLAP_COUNTS.csv', index=False)
    return {'overlap_hashes': len(overlap_hashes), 'conflict_hashes': len(conflict_hashes), 'configs': len(configs)}


def write_checksums(outdir: Path):
    lines = []
    for p in sorted(outdir.rglob('*')):
        if p.is_file() and p.name != 'OUTPUT_SHA256SUMS.txt':
            lines.append(f'{sha256_file(p)}  {p.relative_to(outdir).as_posix()}')
    (outdir / 'OUTPUT_SHA256SUMS.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT_DEFAULT)
    ap.add_argument('--out', type=Path, default=None,
                    help='New output directory; must not already exist.')
    ap.add_argument('--bootstrap-reps', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20260827)
    ap.add_argument('--allow-unregistered-inputs', action='store_true',
                    help='Do not fail if an input is absent from the frozen root manifest; hash it and report NOT_REGISTERED.')
    ap.add_argument('--preflight-only', action='store_true')
    args = ap.parse_args()

    root = args.root.resolve()
    pkg = root / PACKAGE
    outdir = (args.out.resolve() if args.out else root / OUT_REL_DEFAULT)
    if not pkg.is_dir():
        raise SystemExit(f'Evidence package not found: {pkg}')
    if outdir.exists():
        raise SystemExit(f'Refusing to overwrite existing output directory: {outdir}')
    if args.bootstrap_reps < 1000:
        raise SystemExit('Use at least 1,000 bootstrap replicates; default is 10,000.')

    manifest_path = pkg / MANIFEST_REL
    root_manifest_path = pkg / '00_manifest/ROOT_FILE_MANIFEST_SHA256_V2.txt'
    if not root_manifest_path.exists():
        # Some handoffs store the manifest with a slightly different basename.
        alt = pkg / '00_manifest/ROOT_FILE_MANIFEST_SHA256_V2.txt'
        root_manifest_path = alt
    required_paths = [
        manifest_path,
        pkg / STAGE1NC_DIR / 'stage1nc_configuration_summary.csv',
        pkg / STAGE2_DIR,
        pkg / STAGE2C_DIR,
    ]
    for p in required_paths:
        if not p.exists():
            raise SystemExit(f'Required input missing: {p}')

    root_manifest = read_root_manifest(root_manifest_path)
    strict_hashes = not args.allow_unregistered_inputs
    manifest = pd.read_csv(manifest_path, low_memory=False)
    required_manifest_cols = {'dataset', 'split', 'split_role', 'absolute_path', 'sha256', 'label'}
    missing = required_manifest_cols - set(manifest.columns)
    if missing:
        raise SystemExit(f'Identity manifest missing columns: {sorted(missing)}')

    # Build the exact expected 8-cell list and preflight all files before output creation.
    expected_cells = []
    for config in PRIMARY_CONFIGS:
        for target in TARGET_META:
            pair_file = pkg / STAGE2_DIR / f'{config}__{target}_label_grounded_pairs.csv.gz'
            oof_file = pkg / STAGE2C_DIR / f'{config}__{target}_oof_predictions.csv.gz'
            if pair_file.exists() or oof_file.exists():
                if not pair_file.is_file() or not oof_file.is_file():
                    raise SystemExit(f'Incomplete Stage2C input pair for {config}__{target}')
                expected_cells.append((pair_file, oof_file))
    if len(expected_cells) != 8:
        raise SystemExit(f'Expected exactly 8 affected Stage2C cells; found {len(expected_cells)}')

    stage1_files = [
        pkg / STAGE1NC_DIR / 'd3fer_affectnet_stage1nc_records.csv.gz',
        pkg / STAGE1NC_DIR / 'fermam_affectnet_stage1nc_records.csv.gz',
        pkg / STAGE1NC_DIR / 'posterpp_affectnet_stage1nc_records.csv.gz',
        pkg / STAGE1NC_DIR / 'stage1nc_configuration_summary.csv',
    ]
    for p in stage1_files:
        if not p.is_file():
            raise SystemExit(f'Missing Stage1NC input: {p}')

    input_hash_rows = []
    inputs = [manifest_path, root_manifest_path] + [x for pair in expected_cells for x in pair] + stage1_files
    for p in dict.fromkeys(inputs):
        if p.is_file():
            digest, status = verify_registered(p, root, root_manifest, strict_hashes) if p != root_manifest_path else (sha256_file(p), 'ROOT_MANIFEST')
            input_hash_rows.append({'path': str(p), 'sha256': digest, 'root_manifest_status': status})

    print('PAPER A R03 P2 BATCH PREFLIGHT')
    print('root:', root)
    print('output:', outdir)
    print('Stage2C affected cells:', len(expected_cells))
    print('Stage1NC AffectNet configurations:', 3)
    print('bootstrap replicates per gating sensitivity:', args.bootstrap_reps)
    print('frozen root-manifest entries:', len(root_manifest))
    print('registered inputs:', sum(r['root_manifest_status'] == 'MATCH' for r in input_hash_rows), '/', len(input_hash_rows))
    print('all inputs hashed: PASS')
    if args.preflight_only:
        print('PRE-FLIGHT ONLY: no files created or modified.')
        return 0

    outdir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(input_hash_rows).to_csv(outdir / 'INPUT_SHA256_PROVENANCE.csv', index=False)
    started = time.time()
    stage2_summary = []
    corrected_frames = {}
    stage1_summary = {}
    statuses = {}
    errors = {}

    print('\n=== EXPERIMENT 1: SHA256-GROUPED STAGE-2C CORRECTION ===')
    try:
        stage2_summary, corrected_frames = stage2c_batch(root, pkg, manifest, outdir, root_manifest, strict_hashes)
        statuses['stage2c_sha256_grouped_refit'] = 'COMPLETED'
    except Exception as exc:
        statuses['stage2c_sha256_grouped_refit'] = 'FAILED'
        errors['stage2c_sha256_grouped_refit'] = f'{type(exc).__name__}: {exc}'
        print('Stage2C branch failed:', errors['stage2c_sha256_grouped_refit'])

    print('\n=== EXPERIMENT 2: AFFECTNET STAGE-1NC OVERLAP SENSITIVITY ===')
    try:
        stage1_summary = stage1nc_batch(root, pkg, manifest, outdir, args.bootstrap_reps, args.seed)
        statuses['stage1nc_affectnet_overlap_sensitivity'] = 'COMPLETED'
    except Exception as exc:
        statuses['stage1nc_affectnet_overlap_sensitivity'] = 'FAILED'
        errors['stage1nc_affectnet_overlap_sensitivity'] = f'{type(exc).__name__}: {exc}'
        print('Stage1NC branch failed:', errors['stage1nc_affectnet_overlap_sensitivity'])

    report = {
        'package': 'PaperA_R03_P2_Batch_Closure',
        'parent': 'PAPER_A_EVIDENCE_PACKAGE_V2 / R02 frozen evidence',
        'runner_sha256': sha256_file(Path(__file__).resolve()),
        'python_version': sys.version,
        'numpy_version': np.__version__,
        'pandas_version': pd.__version__,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'inputs_modified': False,
        'gpu_training': False,
        'bootstrap_replicates': args.bootstrap_reps,
        'bootstrap_seed': args.seed,
        'statuses': statuses,
        'errors': errors,
        'experiments': {
            'stage2c_sha256_grouped_refit': {
                'status': statuses.get('stage2c_sha256_grouped_refit'),
                'cells': len(stage2_summary),
                'method': 'Preserve original folds except exact SHA256 groups split across folds; assign each such group to modal original fold, lowest fold on ties; refit frozen M0/MCV LR specifications.'
            },
            'stage1nc_affectnet_overlap_sensitivity': {
                'status': statuses.get('stage1nc_affectnet_overlap_sensitivity'), **stage1_summary,
                'method': 'Recompute pair-centered Pearson correlation; image-cluster percentile bootstrap with pair means recomputed per replicate; S0 original, S1 exact overlap excluded, S2 conflicting-label overlap excluded.'
            }
        },
        'elapsed_seconds': round(time.time() - started, 3),
        'interpretation_guardrail': 'Completion means analyses ran and checks passed; scientific claims require inspection of numerical results and confidence intervals.'
    }
    (outdir / 'R03_P2_BATCH_REPORT.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if errors:
        (outdir / 'BATCH_ERRORS.json').write_text(json.dumps(errors, indent=2) + '\n', encoding='utf-8')
    write_checksums(outdir)
    print('\nBATCH FINISHED')
    print('statuses:', json.dumps(statuses, indent=2))
    print('output:', outdir)
    print('elapsed_seconds:', report['elapsed_seconds'])
    print('No original R02 files were modified.')
    return 2 if any(v == 'FAILED' for v in statuses.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
