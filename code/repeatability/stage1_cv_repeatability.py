from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# LOCKED CONFIGURATION
# =============================================================================

ROOT = Path(
    "${HOME}/FER_2026_ANALYSIS"
)

DAY6 = (
    ROOT
    / "day6_pairwise_risk_transfer"
)

STAGE0 = (
    DAY6
    / "results"
    / "stage0p5_existing_q"
)

REPEATED = (
    DAY6
    / "results"
    / "stage1_cv_repeated_views"
)

MANIFEST = (
    DAY6
    / "stage1_config_manifest.json"
)

OUTROOT = (
    DAY6
    / "results"
    / "stage1_cv_repeatability"
)

OUTROOT.mkdir(
    parents=True,
    exist_ok=True,
)


NUM_DRAWS = 16

HALF_A = tuple(
    range(0, 8)
)

HALF_B = tuple(
    range(8, 16)
)

BOOTSTRAPS = 10_000

BOOTSTRAP_SEED = 20260827


PAIR_R2_THRESHOLD = 0.90

RHO_THRESHOLD = 0.50

CI_LOWER_THRESHOLD = 0.30


NAMESPACE = (
    "FER2026_CV_STAGE1_V1"
)

EPS = 1e-12


FAMILIES = {
    "gaussian_noise_s2": {
        "kind": "gaussian_noise",
        "value": 0.07,
    },

    "random_occlusion_s2": {
        "kind": "random_occlusion",
        "value": 0.20,
    },
}


DETERMINISTIC_COLUMNS = [
    "preserve_gaussian_blur_s2",
    "preserve_brightness_s2",
    "preserve_jpeg_s2",
]


# =============================================================================
# BASIC UTILITIES
# =============================================================================

def safe_name(
    value: str,
) -> str:

    return (
        value
        .lower()
        .replace(
            "/",
            "_",
        )
    )


def normalize_path(
    value,
) -> str:

    return str(
        value
    ).strip()


def safe_pearson(
    x,
    y,
) -> float:

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    if (
        x.size == 0
        or y.size == 0
        or x.size != y.size
    ):
        return float(
            "nan"
        )

    if (
        np.std(x) < EPS
        or np.std(y) < EPS
    ):
        return float(
            "nan"
        )

    return float(
        np.corrcoef(
            x,
            y,
        )[0, 1]
    )


def pair_only_r2(
    values,
    pair_codes,
    n_pairs,
) -> float:

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    pair_codes = np.asarray(
        pair_codes,
        dtype=np.int64,
    )

    grand = float(
        values.mean()
    )

    sst = float(
        np.sum(
            (
                values
                - grand
            ) ** 2
        )
    )

    if sst < EPS:
        return float(
            "nan"
        )

    counts = np.bincount(
        pair_codes,
        minlength=n_pairs,
    ).astype(
        np.float64
    )

    sums = np.bincount(
        pair_codes,
        weights=values,
        minlength=n_pairs,
    )

    means = np.divide(
        sums,
        counts,
        out=np.zeros_like(
            sums,
            dtype=np.float64,
        ),
        where=counts > 0,
    )

    fitted = means[
        pair_codes
    ]

    sse = float(
        np.sum(
            (
                values
                - fitted
            ) ** 2
        )
    )

    return float(
        1.0
        - sse / sst
    )


# =============================================================================
# PAIR-CENTERED CORRELATION
# =============================================================================

def weighted_pair_centered_corr(
    q_a,
    q_b,
    pair_codes,
    weights,
    n_pairs,
) -> float:

    q_a = np.asarray(
        q_a,
        dtype=np.float64,
    )

    q_b = np.asarray(
        q_b,
        dtype=np.float64,
    )

    pair_codes = np.asarray(
        pair_codes,
        dtype=np.int64,
    )

    weights = np.asarray(
        weights,
        dtype=np.float64,
    )


    pair_weight = np.bincount(
        pair_codes,
        weights=weights,
        minlength=n_pairs,
    )


    pair_sum_a = np.bincount(
        pair_codes,
        weights=weights * q_a,
        minlength=n_pairs,
    )

    pair_sum_b = np.bincount(
        pair_codes,
        weights=weights * q_b,
        minlength=n_pairs,
    )


    pair_mean_a = np.divide(
        pair_sum_a,
        pair_weight,
        out=np.zeros_like(
            pair_sum_a,
            dtype=np.float64,
        ),
        where=pair_weight > 0,
    )

    pair_mean_b = np.divide(
        pair_sum_b,
        pair_weight,
        out=np.zeros_like(
            pair_sum_b,
            dtype=np.float64,
        ),
        where=pair_weight > 0,
    )


    residual_a = (
        q_a
        - pair_mean_a[
            pair_codes
        ]
    )

    residual_b = (
        q_b
        - pair_mean_b[
            pair_codes
        ]
    )


    total_weight = float(
        weights.sum()
    )

    if total_weight <= 0:
        return float(
            "nan"
        )


    mean_a = float(
        np.sum(
            weights
            * residual_a
        )
        / total_weight
    )

    mean_b = float(
        np.sum(
            weights
            * residual_b
        )
        / total_weight
    )


    centered_a = (
        residual_a
        - mean_a
    )

    centered_b = (
        residual_b
        - mean_b
    )


    variance_a = float(
        np.sum(
            weights
            * centered_a
            * centered_a
        )
        / total_weight
    )

    variance_b = float(
        np.sum(
            weights
            * centered_b
            * centered_b
        )
        / total_weight
    )


    if (
        variance_a < EPS
        or variance_b < EPS
    ):
        return float(
            "nan"
        )


    covariance = float(
        np.sum(
            weights
            * centered_a
            * centered_b
        )
        / total_weight
    )


    return float(
        covariance
        / np.sqrt(
            variance_a
            * variance_b
        )
    )


def pair_centered_residuals(
    values,
    pair_codes,
    n_pairs,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    counts = np.bincount(
        pair_codes,
        minlength=n_pairs,
    ).astype(
        np.float64
    )

    sums = np.bincount(
        pair_codes,
        weights=values,
        minlength=n_pairs,
    )

    means = np.divide(
        sums,
        counts,
        out=np.zeros_like(
            sums,
            dtype=np.float64,
        ),
        where=counts > 0,
    )

    return (
        values
        - means[
            pair_codes
        ]
    )


# =============================================================================
# BOOTSTRAP
# =============================================================================

def bootstrap_repeatability(
    *,
    q_a,
    q_b,
    pair_codes,
    image_codes,
    n_pairs,
    n_images,
):

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    values = np.empty(
        BOOTSTRAPS,
        dtype=np.float64,
    )

    for b in range(
        BOOTSTRAPS
    ):

        sampled_images = rng.integers(
            0,
            n_images,
            size=n_images,
        )

        image_counts = np.bincount(
            sampled_images,
            minlength=n_images,
        ).astype(
            np.float64
        )

        record_weights = image_counts[
            image_codes
        ]

        values[
            b
        ] = weighted_pair_centered_corr(
            q_a=q_a,
            q_b=q_b,
            pair_codes=pair_codes,
            weights=record_weights,
            n_pairs=n_pairs,
        )

    finite = values[
        np.isfinite(
            values
        )
    ]

    if len(finite) < (
        0.99
        * BOOTSTRAPS
    ):
        raise RuntimeError(
            "Too many non-finite bootstrap "
            f"replicates: "
            f"{BOOTSTRAPS-len(finite)}"
        )

    lower, upper = np.percentile(
        finite,
        [
            2.5,
            97.5,
        ],
    )

    return (
        values,
        float(lower),
        float(upper),
    )


# =============================================================================
# STAGE-0.5 RECORDS
# =============================================================================

def load_stage0_records(
    config_name,
):

    path = (
        STAGE0
        / (
            safe_name(
                config_name
            )
            + "_records.csv.gz"
        )
    )

    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    frame = pd.read_csv(
        path
    )

    required = [
        "sample_index",
        "path",
        "true_class",
        "other_class",
        "pair_id",
        "pair_name",
        "clean_pair_margin",
        *DETERMINISTIC_COLUMNS,
    ]

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise RuntimeError(
            f"{config_name}: missing "
            f"Stage-0.5 columns {missing}"
        )

    frame = frame.copy()

    frame[
        "path"
    ] = (
        frame[
            "path"
        ]
        .map(
            normalize_path
        )
    )

    return frame


# =============================================================================
# REPEATED-DRAW PACKAGE
# =============================================================================

def load_draw_package(
    *,
    config_name,
    config,
    draw,
    family,
    record_frame,
):

    model = config[
        "model_dir"
    ]

    train_domain = config[
        "train_domain"
    ]

    directory = (
        REPEATED
        / f"draw_{draw:02d}"
        / model
        / f"train_{train_domain}"
        / family
    )

    logits_path = (
        directory
        / "logits.npy"
    )

    metrics_path = (
        directory
        / "sample_metrics.csv"
    )

    metadata_path = (
        directory
        / "run_metadata.json"
    )


    for path in (
        logits_path,
        metrics_path,
        metadata_path,
    ):

        if not path.is_file():
            raise FileNotFoundError(
                path
            )


    logits = np.load(
        logits_path,
        allow_pickle=False,
    )

    logits = np.asarray(
        logits,
        dtype=np.float64,
    )


    if (
        logits.ndim != 2
        or logits.shape[1] != 7
    ):
        raise RuntimeError(
            f"{config_name}/draw{draw}/"
            f"{family}: unexpected logits "
            f"shape {logits.shape}"
        )


    metrics = pd.read_csv(
        metrics_path
    )

    if len(metrics) != len(
        logits
    ):
        raise RuntimeError(
            f"{config_name}/draw{draw}/"
            f"{family}: metadata/logit "
            "length mismatch."
        )


    if (
        "path" not in metrics.columns
        or "label" not in metrics.columns
    ):
        raise RuntimeError(
            f"{metrics_path}: expected "
            "path + label columns."
        )


    metrics = metrics.copy()

    metrics[
        "__path__"
    ] = (
        metrics[
            "path"
        ]
        .map(
            normalize_path
        )
    )

    metrics[
        "__label__"
    ] = (
        metrics[
            "label"
        ]
        .astype(
            np.int64
        )
    )


    if metrics[
        "__path__"
    ].duplicated().any():

        raise RuntimeError(
            f"Duplicate image paths: "
            f"{metrics_path}"
        )


    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )


    expected_split = (
        "A"
        if draw < 8
        else "B"
    )

    expected_kind = (
        FAMILIES[
            family
        ][
            "kind"
        ]
    )

    expected_value = float(
        FAMILIES[
            family
        ][
            "value"
        ]
    )


    checks = {
        "stage1_repeatability": (
            metadata.get(
                "stage1_repeatability"
            )
            is True
        ),

        "draw_index": (
            int(
                metadata.get(
                    "stage1_draw_index",
                    -1,
                )
            )
            == draw
        ),

        "namespace": (
            metadata.get(
                "stage1_seed_namespace"
            )
            == NAMESPACE
        ),

        "split_half": (
            metadata.get(
                "stage1_split_half"
            )
            == expected_split
        ),

        "kind": (
            metadata.get(
                "kind"
            )
            == expected_kind
        ),

        "severity": (
            int(
                metadata.get(
                    "severity",
                    -1,
                )
            )
            == 2
        ),

        "value": np.isclose(
            float(
                metadata.get(
                    "value",
                    np.nan,
                )
            ),
            expected_value,
        ),

        "checkpoint": (
            str(
                Path(
                    metadata[
                        "checkpoint"
                    ]
                ).resolve()
            )
            ==
            str(
                Path(
                    config[
                        "checkpoint"
                    ]
                ).resolve()
            )
        ),
    }


    failed = [
        key
        for key, passed
        in checks.items()
        if not passed
    ]

    if failed:
        raise RuntimeError(
            f"{config_name}/draw{draw}/"
            f"{family}: metadata integrity "
            f"failure: {failed}"
        )


    lookup = {
        path: index
        for index, path
        in enumerate(
            metrics[
                "__path__"
            ].tolist()
        )
    }


    record_paths = (
        record_frame[
            "path"
        ]
        .to_numpy(
            dtype=str
        )
    )


    missing_paths = sorted(
        set(
            record_paths.tolist()
        )
        - set(
            lookup.keys()
        )
    )


    if missing_paths:
        raise RuntimeError(
            f"{config_name}/draw{draw}/"
            f"{family}: missing paths "
            f"{missing_paths[:10]}"
        )


    row_index = np.asarray(
        [
            lookup[
                path
            ]
            for path in record_paths
        ],
        dtype=np.int64,
    )


    expected_labels = (
        record_frame[
            "true_class"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )


    actual_labels = (
        metrics[
            "__label__"
        ]
        .to_numpy(
            dtype=np.int64
        )[
            row_index
        ]
    )


    if not np.array_equal(
        expected_labels,
        actual_labels,
    ):

        raise RuntimeError(
            f"{config_name}/draw{draw}/"
            f"{family}: label alignment "
            "failure."
        )


    return (
        logits,
        row_index,
    )


# =============================================================================
# ONE CONFIGURATION
# =============================================================================

def analyse_configuration(
    *,
    config_name,
    config,
):

    print()
    print(
        "=" * 120
    )
    print(
        config_name
    )
    print(
        "=" * 120
    )


    frame = load_stage0_records(
        config_name
    )


    true_class = (
        frame[
            "true_class"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    other_class = (
        frame[
            "other_class"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    clean_margin = (
        frame[
            "clean_pair_margin"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


    pair_categories = sorted(
        frame[
            "pair_id"
        ]
        .unique()
        .tolist()
    )

    pair_lookup = {
        value: index
        for index, value
        in enumerate(
            pair_categories
        )
    }

    pair_codes = np.asarray(
        [
            pair_lookup[
                value
            ]
            for value in frame[
                "pair_id"
            ]
        ],
        dtype=np.int64,
    )

    n_pairs = len(
        pair_categories
    )


    image_codes, image_values = (
        pd.factorize(
            frame[
                "path"
            ],
            sort=True,
        )
    )

    image_codes = np.asarray(
        image_codes,
        dtype=np.int64,
    )

    n_images = int(
        len(
            image_values
        )
    )


    sums = {
        "gaussian_noise_s2": {
            "A": np.zeros(
                len(frame),
                dtype=np.float64,
            ),
            "B": np.zeros(
                len(frame),
                dtype=np.float64,
            ),
        },

        "random_occlusion_s2": {
            "A": np.zeros(
                len(frame),
                dtype=np.float64,
            ),
            "B": np.zeros(
                len(frame),
                dtype=np.float64,
            ),
        },
    }


    for draw in range(
        NUM_DRAWS
    ):

        half = (
            "A"
            if draw < 8
            else "B"
        )

        for family in FAMILIES:

            logits, row_index = (
                load_draw_package(
                    config_name=config_name,
                    config=config,
                    draw=draw,
                    family=family,
                    record_frame=frame,
                )
            )


            perturbed_margin = (
                logits[
                    row_index,
                    true_class,
                ]
                -
                logits[
                    row_index,
                    other_class,
                ]
            )


            survives = (
                clean_margin
                * perturbed_margin
                > 0.0
            ).astype(
                np.float64
            )


            sums[
                family
            ][
                half
            ] += survives


    noise_a = (
        sums[
            "gaussian_noise_s2"
        ][
            "A"
        ]
        / 8.0
    )

    noise_b = (
        sums[
            "gaussian_noise_s2"
        ][
            "B"
        ]
        / 8.0
    )


    occ_a = (
        sums[
            "random_occlusion_s2"
        ][
            "A"
        ]
        / 8.0
    )

    occ_b = (
        sums[
            "random_occlusion_s2"
        ][
            "B"
        ]
        / 8.0
    )


    noise_all = (
        0.5
        * (
            noise_a
            + noise_b
        )
    )

    occ_all = (
        0.5
        * (
            occ_a
            + occ_b
        )
    )


    q_a = (
        0.5
        * (
            noise_a
            + occ_a
        )
    )

    q_b = (
        0.5
        * (
            noise_b
            + occ_b
        )
    )

    q_stoch = (
        0.5
        * (
            q_a
            + q_b
        )
    )


    blur = (
        frame[
            "preserve_gaussian_blur_s2"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    brightness = (
        frame[
            "preserve_brightness_s2"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    jpeg = (
        frame[
            "preserve_jpeg_s2"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


    # Final downstream five-family q^CV.
    #
    # Equal weight per FAMILY, not per stochastic draw.
    q_cv_full = (
        blur
        + noise_all
        + brightness
        + jpeg
        + occ_all
    ) / 5.0


    residual_a = (
        pair_centered_residuals(
            q_a,
            pair_codes,
            n_pairs,
        )
    )

    residual_b = (
        pair_centered_residuals(
            q_b,
            pair_codes,
            n_pairs,
        )
    )


    raw_rho = safe_pearson(
        q_a,
        q_b,
    )

    pair_centered_rho = safe_pearson(
        residual_a,
        residual_b,
    )


    # Cross-check against weighted implementation.
    weighted_rho = (
        weighted_pair_centered_corr(
            q_a=q_a,
            q_b=q_b,
            pair_codes=pair_codes,
            weights=np.ones(
                len(frame),
                dtype=np.float64,
            ),
            n_pairs=n_pairs,
        )
    )


    if (
        np.isfinite(
            pair_centered_rho
        )
        and np.isfinite(
            weighted_rho
        )
        and not np.isclose(
            pair_centered_rho,
            weighted_rho,
            atol=1e-12,
            rtol=1e-10,
        )
    ):
        raise RuntimeError(
            f"{config_name}: pair-centered "
            "correlation implementations disagree."
        )


    bootstrap_values, ci_lower, ci_upper = (
        bootstrap_repeatability(
            q_a=q_a,
            q_b=q_b,
            pair_codes=pair_codes,
            image_codes=image_codes,
            n_pairs=n_pairs,
            n_images=n_images,
        )
    )


    r2_full = pair_only_r2(
        q_cv_full,
        pair_codes,
        n_pairs,
    )

    r2_stochastic = pair_only_r2(
        q_stoch,
        pair_codes,
        n_pairs,
    )


    full_sd = float(
        np.std(
            q_cv_full,
            ddof=1,
        )
    )

    stochastic_sd = float(
        np.std(
            q_stoch,
            ddof=1,
        )
    )


    nondegenerate = bool(
        np.isfinite(
            r2_full
        )
        and full_sd > 1e-8
        and r2_full
        < PAIR_R2_THRESHOLD
    )


    repeatable = bool(
        np.isfinite(
            pair_centered_rho
        )
        and pair_centered_rho
        >= RHO_THRESHOLD
        and ci_lower
        > CI_LOWER_THRESHOLD
    )


    passed = bool(
        nondegenerate
        and repeatable
    )


    if passed:
        status = (
            "PASS"
        )

    elif (
        not nondegenerate
        and not repeatable
    ):
        status = (
            "FAIL_NONDEGENERACY_AND_REPEATABILITY"
        )

    elif not nondegenerate:
        status = (
            "FAIL_NONDEGENERACY"
        )

    else:
        status = (
            "FAIL_REPEATABILITY"
        )


    # -------------------------------------------------------------------------
    # Save enriched record package.
    # -------------------------------------------------------------------------

    frame[
        "q_noise_A"
    ] = noise_a

    frame[
        "q_noise_B"
    ] = noise_b

    frame[
        "q_noise_all16"
    ] = noise_all

    frame[
        "q_occlusion_A"
    ] = occ_a

    frame[
        "q_occlusion_B"
    ] = occ_b

    frame[
        "q_occlusion_all16"
    ] = occ_all

    frame[
        "q_stochastic_A"
    ] = q_a

    frame[
        "q_stochastic_B"
    ] = q_b

    frame[
        "q_stochastic_all16"
    ] = q_stoch

    frame[
        "q_stochastic_A_pair_centered"
    ] = residual_a

    frame[
        "q_stochastic_B_pair_centered"
    ] = residual_b

    frame[
        "q_cv_full"
    ] = q_cv_full


    safe = safe_name(
        config_name
    )


    records_path = (
        OUTROOT
        / f"{safe}_records.csv.gz"
    )

    frame.to_csv(
        records_path,
        index=False,
        compression="gzip",
    )


    np.save(
        OUTROOT
        / f"{safe}_bootstrap_rho.npy",
        bootstrap_values,
    )


    pair_stats = (
        frame
        .groupby(
            [
                "pair_id",
                "pair_name",
            ],
            as_index=False,
        )
        .agg(
            n=(
                "q_cv_full",
                "size",
            ),
            q_A_mean=(
                "q_stochastic_A",
                "mean",
            ),
            q_A_sd=(
                "q_stochastic_A",
                "std",
            ),
            q_B_mean=(
                "q_stochastic_B",
                "mean",
            ),
            q_B_sd=(
                "q_stochastic_B",
                "std",
            ),
            q_stoch_mean=(
                "q_stochastic_all16",
                "mean",
            ),
            q_stoch_sd=(
                "q_stochastic_all16",
                "std",
            ),
            q_full_mean=(
                "q_cv_full",
                "mean",
            ),
            q_full_sd=(
                "q_cv_full",
                "std",
            ),
        )
    )


    pair_stats.insert(
        0,
        "config",
        config_name,
    )


    pair_stats.to_csv(
        OUTROOT
        / f"{safe}_pair_stats.csv",
        index=False,
    )


    summary = {
        "config": config_name,

        "primary": bool(
            config[
                "primary"
            ]
        ),

        "n_images": int(
            n_images
        ),

        "n_label_grounded_records": int(
            len(frame)
        ),

        "n_pairs": int(
            n_pairs
        ),

        "draws_per_stochastic_family": 16,

        "half_A_draws": list(
            HALF_A
        ),

        "half_B_draws": list(
            HALF_B
        ),

        "full_q_definition": (
            "equal mean of deterministic "
            "blur, mean16 noise, deterministic "
            "brightness, deterministic JPEG, "
            "mean16 random occlusion"
        ),

        "repeatability_definition": (
            "Pearson correlation between "
            "independently pair-centered "
            "stochastic half scores; "
            "sample-clustered bootstrap "
            "recomputes pair means inside "
            "each resample"
        ),

        "q_stochastic_A_mean": float(
            np.mean(
                q_a
            )
        ),

        "q_stochastic_A_sd": float(
            np.std(
                q_a,
                ddof=1,
            )
        ),

        "q_stochastic_B_mean": float(
            np.mean(
                q_b
            )
        ),

        "q_stochastic_B_sd": float(
            np.std(
                q_b,
                ddof=1,
            )
        ),

        "q_stochastic_all16_mean": float(
            np.mean(
                q_stoch
            )
        ),

        "q_stochastic_all16_sd": (
            stochastic_sd
        ),

        "q_stochastic_all16_fraction_1": float(
            np.mean(
                q_stoch
                == 1.0
            )
        ),

        "q_cv_full_mean": float(
            np.mean(
                q_cv_full
            )
        ),

        "q_cv_full_sd": full_sd,

        "q_cv_full_fraction_1": float(
            np.mean(
                np.isclose(
                    q_cv_full,
                    1.0,
                    atol=1e-12,
                )
            )
        ),

        "pair_only_r2_full_qcv": (
            None
            if not np.isfinite(
                r2_full
            )
            else float(
                r2_full
            )
        ),

        "pair_only_r2_stochastic": (
            None
            if not np.isfinite(
                r2_stochastic
            )
            else float(
                r2_stochastic
            )
        ),

        "raw_split_half_rho": (
            None
            if not np.isfinite(
                raw_rho
            )
            else float(
                raw_rho
            )
        ),

        "pair_centered_split_half_rho": (
            None
            if not np.isfinite(
                pair_centered_rho
            )
            else float(
                pair_centered_rho
            )
        ),

        "bootstrap_replicates": int(
            BOOTSTRAPS
        ),

        "bootstrap_seed": int(
            BOOTSTRAP_SEED
        ),

        "pair_centered_rho_ci95": [
            float(
                ci_lower
            ),
            float(
                ci_upper
            ),
        ],

        "gate_thresholds": {
            "pair_only_r2_full_qcv": (
                f"< {PAIR_R2_THRESHOLD}"
            ),

            "split_half_rho": (
                f">= {RHO_THRESHOLD}"
            ),

            "ci95_lower": (
                f"> {CI_LOWER_THRESHOLD}"
            ),
        },

        "nondegeneracy_pass": (
            nondegenerate
        ),

        "repeatability_pass": (
            repeatable
        ),

        "formal_stage1_pass": (
            passed
        ),

        "status": status,
    }


    (
        OUTROOT
        / f"{safe}_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


    print(
        f"images                        : "
        f"{n_images}"
    )

    print(
        f"label-grounded records        : "
        f"{len(frame)}"
    )

    print(
        f"full q mean ± SD              : "
        f"{np.mean(q_cv_full):.6f} "
        f"± {full_sd:.6f}"
    )

    print(
        f"full q == 1 fraction          : "
        f"{np.mean(np.isclose(q_cv_full,1.0)):.6f}"
    )

    print(
        f"pair-only R² [FULL q]         : "
        f"{r2_full:.6f}"
    )

    print(
        f"pair-only R² [stochastic]     : "
        f"{r2_stochastic:.6f}"
    )

    print(
        f"raw split-half rho            : "
        f"{raw_rho:.6f}"
    )

    print(
        f"PAIR-CENTERED split-half rho  : "
        f"{pair_centered_rho:.6f}"
    )

    print(
        f"bootstrap 95% CI              : "
        f"[{ci_lower:.6f}, "
        f"{ci_upper:.6f}]"
    )

    print(
        f"NONDEGENERACY                 : "
        f"{'PASS' if nondegenerate else 'FAIL'}"
    )

    print(
        f"REPEATABILITY                 : "
        f"{'PASS' if repeatable else 'FAIL'}"
    )

    print(
        f"FORMAL STAGE-1                : "
        f"{status}"
    )


    return summary


# =============================================================================
# MAIN
# =============================================================================

if not MANIFEST.is_file():
    raise FileNotFoundError(
        MANIFEST
    )


manifest = json.loads(
    MANIFEST.read_text(
        encoding="utf-8"
    )
)


configs = manifest[
    "configurations"
]


summaries = []


for config_name, config in (
    configs.items()
):

    summaries.append(
        analyse_configuration(
            config_name=config_name,
            config=config,
        )
    )


summary_frame = pd.DataFrame(
    [
        {
            "config": s[
                "config"
            ],

            "primary": s[
                "primary"
            ],

            "n_images": s[
                "n_images"
            ],

            "n_records": s[
                "n_label_grounded_records"
            ],

            "q_full_mean": s[
                "q_cv_full_mean"
            ],

            "q_full_sd": s[
                "q_cv_full_sd"
            ],

            "q_full_fraction_1": s[
                "q_cv_full_fraction_1"
            ],

            "r2_full_qcv": s[
                "pair_only_r2_full_qcv"
            ],

            "r2_stochastic": s[
                "pair_only_r2_stochastic"
            ],

            "rho_raw": s[
                "raw_split_half_rho"
            ],

            "rho_pair_centered": s[
                "pair_centered_split_half_rho"
            ],

            "ci95_lower": s[
                "pair_centered_rho_ci95"
            ][0],

            "ci95_upper": s[
                "pair_centered_rho_ci95"
            ][1],

            "nondegeneracy_pass": s[
                "nondegeneracy_pass"
            ],

            "repeatability_pass": s[
                "repeatability_pass"
            ],

            "formal_stage1_pass": s[
                "formal_stage1_pass"
            ],

            "status": s[
                "status"
            ],
        }

        for s in summaries
    ]
)


summary_frame.to_csv(
    OUTROOT
    / "stage1_configuration_summary.csv",
    index=False,
)


primary = summary_frame[
    summary_frame[
        "primary"
    ]
    == True
].copy()


n_primary = int(
    len(
        primary
    )
)

n_primary_pass = int(
    primary[
        "formal_stage1_pass"
    ].sum()
)


full_summary = {
    "formal_stage1": True,

    "primary_denominator": (
        n_primary
    ),

    "primary_pass_count": (
        n_primary_pass
    ),

    "primary_fail_count": int(
        n_primary
        - n_primary_pass
    ),

    "sensitivity_rows_excluded_from_primary_denominator": [
        str(
            row[
                "config"
            ]
        )

        for _, row
        in summary_frame[
            summary_frame[
                "primary"
            ]
            == False
        ].iterrows()
    ],

    "important_interpretation": (
        "Stage-1 PASS establishes only that "
        "cross-view pair persistence is "
        "non-degenerate and repeatably "
        "sample-varying under the frozen "
        "source intervention measurement. "
        "It does not establish semantic "
        "validity or unseen-domain usefulness."
    ),

    "configurations": summaries,
}


(
    OUTROOT
    / "stage1_full_summary.json"
).write_text(
    json.dumps(
        full_summary,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)


print()
print(
    "=" * 150
)

print(
    "FORMAL STAGE-1 CONFIGURATION SUMMARY"
)

print(
    "=" * 150
)

print(
    summary_frame.to_string(
        index=False
    )
)

print()

print(
    "PRIMARY PASS COUNT:",
    f"{n_primary_pass}/{n_primary}"
)

print()

print(
    "IMPORTANT: Stage-1 PASS does NOT "
    "establish semantic validity or "
    "target-transfer usefulness."
)

print(
    "S != V != U remains in force."
)