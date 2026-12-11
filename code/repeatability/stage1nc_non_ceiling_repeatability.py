from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(
    "${HOME}/FER_2026_ANALYSIS"
)

DAY4 = (
    ROOT
    / "day4_ccdea"
    / "embeddings"
)

DAY6 = (
    ROOT
    / "day6_pairwise_risk_transfer"
)

REPEATED = (
    DAY6
    / "results"
    / "stage1_cv_repeated_views"
)

OUT = (
    DAY6
    / "results"
    / "stage1nc_non_ceiling_repeatability"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# FROZEN PROTOCOL
# =============================================================================

NUM_CLASSES = 7

PAIRS = list(
    combinations(
        range(NUM_CLASSES),
        2,
    )
)

PAIR_TO_CODE = {
    pair: index
    for index, pair in enumerate(PAIRS)
}

N_PAIRS = len(PAIRS)

assert N_PAIRS == 21


HALF_A = tuple(
    range(0, 8)
)

HALF_B = tuple(
    range(8, 16)
)

STOCHASTIC_FAMILIES = (
    "gaussian_noise_s2",
    "random_occlusion_s2",
)

BOOTSTRAPS = 10_000

BOOTSTRAP_SEED = 20260827

RHO_THRESHOLD = 0.50

CI_LOWER_THRESHOLD = 0.30

EPS = 1e-12


CONFIGS = [
    {
        "name": "D3FER_AffectNet",
        "model": "D3FER",
        "source": "affectnet7",
    },
    {
        "name": "FERMam_AffectNet",
        "model": "FERMam",
        "source": "affectnet7",
    },
    {
        "name": "FERMam_RAF",
        "model": "FERMam",
        "source": "rafdb",
    },
    {
        "name": "POSTERPP_AffectNet",
        "model": "POSTERv2",
        "source": "affectnet7",
    },
    {
        "name": "POSTERPP_RAF",
        "model": "POSTERv2",
        "source": "rafdb",
    },
]


# =============================================================================
# I/O
# =============================================================================

def load_clean(
    *,
    model: str,
    source: str,
):

    directory = (
        DAY4
        / model
        / f"train_{source}"
        / f"eval_{source}"
    )

    logits_path = (
        directory
        / "logits.npy"
    )

    metrics_path = (
        directory
        / "sample_metrics.csv"
    )

    if not logits_path.is_file():
        raise FileNotFoundError(
            logits_path
        )

    if not metrics_path.is_file():
        raise FileNotFoundError(
            metrics_path
        )

    logits = np.load(
        logits_path,
        allow_pickle=False,
    ).astype(
        np.float64,
        copy=False,
    )

    metrics = pd.read_csv(
        metrics_path
    )

    if logits.ndim != 2:
        raise RuntimeError(
            f"Clean logits must be 2D: "
            f"{logits_path}"
        )

    if logits.shape[1] != NUM_CLASSES:
        raise RuntimeError(
            f"Expected 7 classes: "
            f"{logits_path} "
            f"{logits.shape}"
        )

    if len(
        metrics
    ) != logits.shape[0]:
        raise RuntimeError(
            "Clean sample/logit count mismatch."
        )

    required = {
        "path",
        "label",
    }

    missing = (
        required
        - set(
            metrics.columns
        )
    )

    if missing:
        raise RuntimeError(
            f"Missing clean columns: "
            f"{sorted(missing)}"
        )

    paths = (
        metrics[
            "path"
        ]
        .astype(str)
        .to_numpy()
    )

    labels = (
        metrics[
            "label"
        ]
        .astype(
            np.int64
        )
        .to_numpy()
    )

    if len(
        set(
            paths.tolist()
        )
    ) != len(
        paths
    ):
        raise RuntimeError(
            "Duplicate clean image paths."
        )

    if (
        labels.min() < 0
        or labels.max() >= NUM_CLASSES
    ):
        raise RuntimeError(
            "Invalid clean label range."
        )

    return {
        "directory":
            directory,

        "logits":
            logits,

        "paths":
            paths,

        "labels":
            labels,
    }


def load_repeated_aligned(
    *,
    model: str,
    source: str,
    draw: int,
    family: str,
    clean_paths: np.ndarray,
    clean_labels: np.ndarray,
):

    directory = (
        REPEATED
        / f"draw_{draw:02d}"
        / model
        / f"train_{source}"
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

    if not logits_path.is_file():
        raise FileNotFoundError(
            logits_path
        )

    if not metrics_path.is_file():
        raise FileNotFoundError(
            metrics_path
        )

    logits = np.load(
        logits_path,
        allow_pickle=False,
    ).astype(
        np.float64,
        copy=False,
    )

    metrics = pd.read_csv(
        metrics_path
    )

    if logits.shape != (
        len(
            clean_paths
        ),
        NUM_CLASSES,
    ):
        raise RuntimeError(
            f"Unexpected repeated logits "
            f"shape {logits.shape}: "
            f"{logits_path}"
        )

    required = {
        "path",
        "label",
    }

    missing = (
        required
        - set(
            metrics.columns
        )
    )

    if missing:
        raise RuntimeError(
            f"Missing repeated columns: "
            f"{sorted(missing)}"
        )

    repeated_paths = (
        metrics[
            "path"
        ]
        .astype(str)
        .to_numpy()
    )

    repeated_labels = (
        metrics[
            "label"
        ]
        .astype(
            np.int64
        )
        .to_numpy()
    )

    if len(
        repeated_paths
    ) != len(
        clean_paths
    ):
        raise RuntimeError(
            "Repeated sample count mismatch."
        )

    lookup = {}

    for index, path in enumerate(
        repeated_paths
    ):

        if path in lookup:
            raise RuntimeError(
                f"Duplicate repeated path: "
                f"{path}"
            )

        lookup[
            path
        ] = index


    aligned_index = np.empty(
        len(
            clean_paths
        ),
        dtype=np.int64,
    )


    for i, path in enumerate(
        clean_paths
    ):

        if path not in lookup:
            raise RuntimeError(
                f"Missing repeated path: "
                f"{path}"
            )

        aligned_index[
            i
        ] = lookup[
            path
        ]


    aligned_logits = logits[
        aligned_index
    ]

    aligned_labels = repeated_labels[
        aligned_index
    ]


    if not np.array_equal(
        clean_labels,
        aligned_labels,
    ):
        raise RuntimeError(
            f"Label mismatch: "
            f"{model}/{source}/"
            f"draw_{draw:02d}/{family}"
        )


    return aligned_logits


# =============================================================================
# RECORD CONSTRUCTION
# =============================================================================

def construct_records(
    *,
    config_name: str,
    clean_logits: np.ndarray,
    clean_paths: np.ndarray,
    labels: np.ndarray,
    repeated_logits: dict,
):

    n_images = len(
        labels
    )


    records = []


    for image_index in range(
        n_images
    ):

        y = int(
            labels[
                image_index
            ]
        )


        for opponent in range(
            NUM_CLASSES
        ):

            if opponent == y:
                continue


            a = min(
                y,
                opponent,
            )

            b = max(
                y,
                opponent,
            )


            pair_code = PAIR_TO_CODE[
                (
                    a,
                    b,
                )
            ]


            clean_diff = float(
                clean_logits[
                    image_index,
                    y,
                ]
                -
                clean_logits[
                    image_index,
                    opponent,
                ]
            )


            if abs(
                clean_diff
            ) <= EPS:

                # Formal Stage1 observed zero clean
                # ties, but retain safe behavior.
                continue


            clean_sign = (
                1.0
                if clean_diff > 0.0
                else -1.0
            )


            half_scores = {}


            for half_name, draws in (
                (
                    "A",
                    HALF_A,
                ),
                (
                    "B",
                    HALF_B,
                ),
            ):

                family_means = []


                for family in (
                    STOCHASTIC_FAMILIES
                ):

                    survives = []


                    for draw in draws:

                        logits = (
                            repeated_logits[
                                (
                                    draw,
                                    family,
                                )
                            ]
                        )


                        perturbed_diff = float(
                            logits[
                                image_index,
                                y,
                            ]
                            -
                            logits[
                                image_index,
                                opponent,
                            ]
                        )


                        perturbed_sign = (
                            1.0
                            if perturbed_diff > 0.0
                            else (
                                -1.0
                                if perturbed_diff < 0.0
                                else 0.0
                            )
                        )


                        survives.append(
                            float(
                                perturbed_sign
                                == clean_sign
                            )
                        )


                    family_means.append(
                        float(
                            np.mean(
                                survives
                            )
                        )
                    )


                half_scores[
                    half_name
                ] = float(
                    np.mean(
                        family_means
                    )
                )


            records.append({
                "config":
                    config_name,

                "image_index":
                    int(
                        image_index
                    ),

                "path":
                    str(
                        clean_paths[
                            image_index
                        ]
                    ),

                "true_class":
                    y,

                "opponent_class":
                    int(
                        opponent
                    ),

                "pair_code":
                    int(
                        pair_code
                    ),

                "pair_id":
                    f"{a}_{b}",

                "clean_pair_margin":
                    clean_diff,

                "absolute_pair_margin":
                    abs(
                        clean_diff
                    ),

                "qA_stoch":
                    half_scores[
                        "A"
                    ],

                "qB_stoch":
                    half_scores[
                        "B"
                    ],
            })


    frame = pd.DataFrame(
        records
    )


    if frame.empty:
        raise RuntimeError(
            f"{config_name}: "
            "no Stage1NC records."
        )


    expected = (
        n_images
        * 6
    )


    if len(
        frame
    ) != expected:

        raise RuntimeError(
            f"{config_name}: expected "
            f"{expected} records, "
            f"found {len(frame)}."
        )


    return frame


# =============================================================================
# LOW25
# =============================================================================

def add_frozen_low25(
    frame: pd.DataFrame,
):

    frame = frame.copy()

    frame[
        "source_low25"
    ] = False


    ordered = (
        frame
        .sort_values(
            [
                "absolute_pair_margin",
                "image_index",
                "pair_id",
            ],
            kind="mergesort",
        )
        .index
        .to_numpy()
    )


    n_low = (
        len(
            frame
        )
        // 4
    )


    frame.loc[
        ordered[
            :n_low
        ],
        "source_low25",
    ] = True


    if int(
        frame[
            "source_low25"
        ].sum()
    ) != n_low:

        raise RuntimeError(
            "LOW25 count mismatch."
        )


    return frame


# =============================================================================
# PAIR-CENTERED CORRELATION
# =============================================================================

def direct_pair_centered_rho(
    frame: pd.DataFrame,
):

    if len(
        frame
    ) < 3:
        return float(
            "nan"
        )


    means = (
        frame
        .groupby(
            "pair_code"
        )[
            [
                "qA_stoch",
                "qB_stoch",
            ]
        ]
        .transform(
            "mean"
        )
    )


    residual_a = (
        frame[
            "qA_stoch"
        ].to_numpy(
            dtype=np.float64
        )
        -
        means[
            "qA_stoch"
        ].to_numpy(
            dtype=np.float64
        )
    )


    residual_b = (
        frame[
            "qB_stoch"
        ].to_numpy(
            dtype=np.float64
        )
        -
        means[
            "qB_stoch"
        ].to_numpy(
            dtype=np.float64
        )
    )


    denominator = (
        np.sqrt(
            np.sum(
                residual_a ** 2
            )
            *
            np.sum(
                residual_b ** 2
            )
        )
    )


    if denominator <= 0.0:
        return float(
            "nan"
        )


    return float(
        np.sum(
            residual_a
            * residual_b
        )
        /
        denominator
    )


# =============================================================================
# CLUSTER SUFFICIENT STATISTICS
# =============================================================================

def sufficient_statistics(
    frame: pd.DataFrame,
    *,
    n_images: int,
):

    # Dimensions:
    # image x pair x
    # [N, sumA, sumB, sumAA, sumBB, sumAB]

    stats = np.zeros(
        (
            n_images,
            N_PAIRS,
            6,
        ),
        dtype=np.float64,
    )


    image = (
        frame[
            "image_index"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )


    pair = (
        frame[
            "pair_code"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )


    a = (
        frame[
            "qA_stoch"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


    b = (
        frame[
            "qB_stoch"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


    values = (
        np.column_stack([
            np.ones(
                len(
                    frame
                ),
                dtype=np.float64,
            ),
            a,
            b,
            a * a,
            b * b,
            a * b,
        ])
    )


    for column in range(
        6
    ):

        np.add.at(
            stats[
                :,
                :,
                column
            ],
            (
                image,
                pair,
            ),
            values[
                :,
                column
            ],
        )


    return stats.reshape(
        n_images,
        -1,
    )


def correlations_from_totals(
    totals: np.ndarray,
):

    # totals:
    # bootstrap x pair x six sufficient stats.

    n = totals[
        :,
        :,
        0,
    ]

    sum_a = totals[
        :,
        :,
        1,
    ]

    sum_b = totals[
        :,
        :,
        2,
    ]

    sum_aa = totals[
        :,
        :,
        3,
    ]

    sum_bb = totals[
        :,
        :,
        4,
    ]

    sum_ab = totals[
        :,
        :,
        5,
    ]


    valid = (
        n > 0.0
    )


    safe_n = np.where(
        valid,
        n,
        1.0,
    )


    pair_cov = np.where(
        valid,
        (
            sum_ab
            -
            (
                sum_a
                * sum_b
                / safe_n
            )
        ),
        0.0,
    )


    pair_var_a = np.where(
        valid,
        (
            sum_aa
            -
            (
                sum_a ** 2
                / safe_n
            )
        ),
        0.0,
    )


    pair_var_b = np.where(
        valid,
        (
            sum_bb
            -
            (
                sum_b ** 2
                / safe_n
            )
        ),
        0.0,
    )


    covariance = np.sum(
        pair_cov,
        axis=1,
    )


    variance_a = np.sum(
        pair_var_a,
        axis=1,
    )


    variance_b = np.sum(
        pair_var_b,
        axis=1,
    )


    denominator = np.sqrt(
        np.clip(
            variance_a,
            0.0,
            None,
        )
        *
        np.clip(
            variance_b,
            0.0,
            None,
        )
    )


    correlation = np.full(
        len(
            totals
        ),
        np.nan,
        dtype=np.float64,
    )


    good = (
        denominator > 0.0
    )


    correlation[
        good
    ] = (
        covariance[
            good
        ]
        /
        denominator[
            good
        ]
    )


    return correlation


def bootstrap_all_subsets(
    *,
    subset_stats: dict,
    n_images: int,
):

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )


    output = {
        key: np.empty(
            BOOTSTRAPS,
            dtype=np.float64,
        )
        for key in subset_stats
    }


    probability = np.full(
        n_images,
        1.0
        / n_images,
        dtype=np.float64,
    )


    chunk_size = 100

    offset = 0


    while offset < BOOTSTRAPS:

        current = min(
            chunk_size,
            BOOTSTRAPS
            - offset,
        )


        # Exact image-cluster bootstrap:
        # resample n_images whole images with
        # replacement.
        image_counts = rng.multinomial(
            n_images,
            probability,
            size=current,
        ).astype(
            np.float64,
            copy=False,
        )


        for key, stats_flat in (
            subset_stats.items()
        ):

            totals_flat = (
                image_counts
                @ stats_flat
            )


            totals = totals_flat.reshape(
                current,
                N_PAIRS,
                6,
            )


            correlation = (
                correlations_from_totals(
                    totals
                )
            )


            output[
                key
            ][
                offset:
                offset + current
            ] = correlation


        offset += current


    return output


# =============================================================================
# SUBSET EVALUATION
# =============================================================================

def subset_result(
    *,
    frame: pd.DataFrame,
    bootstrap_values: np.ndarray,
    gating: bool,
):

    point = (
        direct_pair_centered_rho(
            frame
        )
    )


    finite_bootstrap = (
        bootstrap_values[
            np.isfinite(
                bootstrap_values
            )
        ]
    )


    if len(
        finite_bootstrap
    ) < int(
        0.99
        * BOOTSTRAPS
    ):

        ci_lower = float(
            "nan"
        )

        ci_upper = float(
            "nan"
        )

    else:

        ci_lower, ci_upper = (
            np.quantile(
                finite_bootstrap,
                [
                    0.025,
                    0.975,
                ],
            )
        )


    passes = bool(
        np.isfinite(
            point
        )
        and
        np.isfinite(
            ci_lower
        )
        and
        point >= RHO_THRESHOLD
        and
        ci_lower > CI_LOWER_THRESHOLD
    )


    return {
        "records":
            int(
                len(
                    frame
                )
            ),

        "images_with_records":
            int(
                frame[
                    "image_index"
                ].nunique()
            ),

        "qA_mean":
            float(
                frame[
                    "qA_stoch"
                ].mean()
            )
            if len(
                frame
            )
            else None,

        "qB_mean":
            float(
                frame[
                    "qB_stoch"
                ].mean()
            )
            if len(
                frame
            )
            else None,

        "rho_pair_centered":
            (
                None
                if not np.isfinite(
                    point
                )
                else float(
                    point
                )
            ),

        "ci95_lower":
            (
                None
                if not np.isfinite(
                    ci_lower
                )
                else float(
                    ci_lower
                )
            ),

        "ci95_upper":
            (
                None
                if not np.isfinite(
                    ci_upper
                )
                else float(
                    ci_upper
                )
            ),

        "bootstrap_finite":
            int(
                len(
                    finite_bootstrap
                )
            ),

        "threshold_pass":
            passes,

        "gating":
            bool(
                gating
            ),
    }


# =============================================================================
# EDITORIAL DECISION
# =============================================================================

def editorial_decision(
    passing_configs,
):

    passing_configs = set(
        passing_configs
    )


    n = len(
        passing_configs
    )


    affectnet_set = {
        "D3FER_AffectNet",
        "FERMam_AffectNet",
        "POSTERPP_AffectNet",
    }


    if n == 5:

        return (
            "BROAD_GENERAL_TRACK_CONTINUES"
        )


    if n == 4:

        return (
            "BROAD_BUT_NONUNIVERSAL_TRACK_CONTINUES"
        )


    if (
        n == 3
        and
        passing_configs
        == affectnet_set
    ):

        return (
            "GENERAL_TRACK_STOPS__"
            "AFFECTNET_SCOPED_TRACK_POSSIBLE"
        )


    if n == 3:

        return (
            "ARCHITECTURE_TRACK_STOPS__"
            "REPRESENTATION_DEPENDENT"
        )


    return (
        "PAIRWISE_PERSISTENCE_"
        "ARCHITECTURE_PREMISE_CLOSED"
    )


# =============================================================================
# MAIN
# =============================================================================

summary_rows = []

passing_configs = []


for config in CONFIGS:

    name = config[
        "name"
    ]

    model = config[
        "model"
    ]

    source = config[
        "source"
    ]


    print()
    print(
        "=" * 140
    )

    print(
        name
    )

    print(
        "=" * 140
    )


    clean = load_clean(
        model=model,
        source=source,
    )


    clean_logits = clean[
        "logits"
    ]

    clean_paths = clean[
        "paths"
    ]

    labels = clean[
        "labels"
    ]

    n_images = len(
        labels
    )


    repeated_logits = {}


    for draw in range(
        16
    ):

        for family in (
            STOCHASTIC_FAMILIES
        ):

            repeated_logits[
                (
                    draw,
                    family,
                )
            ] = (
                load_repeated_aligned(
                    model=model,
                    source=source,
                    draw=draw,
                    family=family,
                    clean_paths=clean_paths,
                    clean_labels=labels,
                )
            )


    frame = construct_records(
        config_name=name,
        clean_logits=clean_logits,
        clean_paths=clean_paths,
        labels=labels,
        repeated_logits=repeated_logits,
    )


    frame = add_frozen_low25(
        frame
    )


    frame[
        "nonceiling_union"
    ] = (
        (
            frame[
                "qA_stoch"
            ]
            < 1.0
            - EPS
        )
        |
        (
            frame[
                "qB_stoch"
            ]
            < 1.0
            - EPS
        )
    )


    frame[
        "nonceiling_strict"
    ] = (
        (
            frame[
                "qA_stoch"
            ]
            < 1.0
            - EPS
        )
        &
        (
            frame[
                "qB_stoch"
            ]
            < 1.0
            - EPS
        )
    )


    subsets = {
        "all":
            frame,

        "nonceiling_union":
            frame[
                frame[
                    "nonceiling_union"
                ]
            ].copy(),

        "nonceiling_strict":
            frame[
                frame[
                    "nonceiling_strict"
                ]
            ].copy(),

        "source_low25":
            frame[
                frame[
                    "source_low25"
                ]
            ].copy(),
    }


    subset_stats = {
        key:
            sufficient_statistics(
                subset,
                n_images=n_images,
            )
        for key, subset in (
            subsets.items()
        )
    }


    bootstrap = (
        bootstrap_all_subsets(
            subset_stats=subset_stats,
            n_images=n_images,
        )
    )


    results = {
        "all":
            subset_result(
                frame=subsets[
                    "all"
                ],
                bootstrap_values=bootstrap[
                    "all"
                ],
                gating=False,
            ),

        "nonceiling_union":
            subset_result(
                frame=subsets[
                    "nonceiling_union"
                ],
                bootstrap_values=bootstrap[
                    "nonceiling_union"
                ],
                gating=True,
            ),

        "nonceiling_strict":
            subset_result(
                frame=subsets[
                    "nonceiling_strict"
                ],
                bootstrap_values=bootstrap[
                    "nonceiling_strict"
                ],
                gating=False,
            ),

        "source_low25":
            subset_result(
                frame=subsets[
                    "source_low25"
                ],
                bootstrap_values=bootstrap[
                    "source_low25"
                ],
                gating=True,
            ),
    }


    config_pass = bool(
        results[
            "nonceiling_union"
        ][
            "threshold_pass"
        ]
        and
        results[
            "source_low25"
        ][
            "threshold_pass"
        ]
    )


    if config_pass:
        passing_configs.append(
            name
        )


    safe_name = (
        name
        .lower()
        .replace(
            "/",
            "_"
        )
    )


    frame.to_csv(
        OUT
        / (
            f"{safe_name}"
            "_stage1nc_records.csv.gz"
        ),
        index=False,
        compression="gzip",
    )


    np.savez_compressed(
        OUT
        / (
            f"{safe_name}"
            "_stage1nc_bootstrap.npz"
        ),
        all=
            bootstrap[
                "all"
            ],

        nonceiling_union=
            bootstrap[
                "nonceiling_union"
            ],

        nonceiling_strict=
            bootstrap[
                "nonceiling_strict"
            ],

        source_low25=
            bootstrap[
                "source_low25"
            ],
    )


    per_config = {
        "config":
            name,

        "model":
            model,

        "source":
            source,

        "source_images":
            int(
                n_images
            ),

        "all_records":
            int(
                len(
                    frame
                )
            ),

        "qA_fraction_1_all":
            float(
                (
                    frame[
                        "qA_stoch"
                    ]
                    == 1.0
                ).mean()
            ),

        "qB_fraction_1_all":
            float(
                (
                    frame[
                        "qB_stoch"
                    ]
                    == 1.0
                ).mean()
            ),

        "subsets":
            results,

        "configuration_stage1nc_pass":
            config_pass,

        "configuration_pass_rule":
            (
                "nonceiling_union PASS "
                "AND source_low25 PASS"
            ),
    }


    (
        OUT
        / (
            f"{safe_name}"
            "_stage1nc_summary.json"
        )
    ).write_text(
        json.dumps(
            per_config,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


    summary_rows.append({
        "config":
            name,

        "source":
            source,

        "all_records":
            len(
                frame
            ),

        "qA_fraction_1_all":
            per_config[
                "qA_fraction_1_all"
            ],

        "qB_fraction_1_all":
            per_config[
                "qB_fraction_1_all"
            ],

        "all_rho":
            results[
                "all"
            ][
                "rho_pair_centered"
            ],

        "all_ci_lower":
            results[
                "all"
            ][
                "ci95_lower"
            ],

        "nonceiling_union_records":
            results[
                "nonceiling_union"
            ][
                "records"
            ],

        "nonceiling_union_rho":
            results[
                "nonceiling_union"
            ][
                "rho_pair_centered"
            ],

        "nonceiling_union_ci_lower":
            results[
                "nonceiling_union"
            ][
                "ci95_lower"
            ],

        "nonceiling_union_pass":
            results[
                "nonceiling_union"
            ][
                "threshold_pass"
            ],

        "nonceiling_strict_records":
            results[
                "nonceiling_strict"
            ][
                "records"
            ],

        "nonceiling_strict_rho":
            results[
                "nonceiling_strict"
            ][
                "rho_pair_centered"
            ],

        "nonceiling_strict_ci_lower":
            results[
                "nonceiling_strict"
            ][
                "ci95_lower"
            ],

        "nonceiling_strict_pass_sensitivity":
            results[
                "nonceiling_strict"
            ][
                "threshold_pass"
            ],

        "source_low25_records":
            results[
                "source_low25"
            ][
                "records"
            ],

        "source_low25_rho":
            results[
                "source_low25"
            ][
                "rho_pair_centered"
            ],

        "source_low25_ci_lower":
            results[
                "source_low25"
            ][
                "ci95_lower"
            ],

        "source_low25_pass":
            results[
                "source_low25"
            ][
                "threshold_pass"
            ],

        "stage1nc_pass":
            config_pass,
    })


    print(
        f"source images                  : "
        f"{n_images}"
    )

    print(
        f"all pair records               : "
        f"{len(frame)}"
    )

    print(
        f"qA == 1                        : "
        f"{per_config['qA_fraction_1_all']:.6f}"
    )

    print(
        f"qB == 1                        : "
        f"{per_config['qB_fraction_1_all']:.6f}"
    )


    for subset_name in (
        "all",
        "nonceiling_union",
        "nonceiling_strict",
        "source_low25",
    ):

        row = results[
            subset_name
        ]

        print(
            f"{subset_name:30s}: "
            f"N={row['records']:6d} "
            f"rho={row['rho_pair_centered']} "
            f"CI95=["
            f"{row['ci95_lower']}, "
            f"{row['ci95_upper']}] "
            f"pass={row['threshold_pass']} "
            f"gating={row['gating']}"
        )


    print(
        "CONFIGURATION STAGE1NC:",
        "PASS"
        if config_pass
        else "FAIL",
    )


summary_frame = pd.DataFrame(
    summary_rows
)


summary_frame.to_csv(
    OUT
    / "stage1nc_configuration_summary.csv",
    index=False,
)


decision = editorial_decision(
    passing_configs
)


full_summary = {
    "status":
        "STAGE1NC_COMPLETE",

    "primary_configurations":
        5,

    "configuration_pass_count":
        len(
            passing_configs
        ),

    "passing_configurations":
        passing_configs,

    "configuration_pass_rule":
        (
            "nonceiling_union threshold pass "
            "AND source_low25 threshold pass"
        ),

    "repeatability_thresholds": {
        "rho_min":
            RHO_THRESHOLD,

        "ci95_lower_exclusive":
            CI_LOWER_THRESHOLD,
    },

    "nonceiling_union_definition":
        "qA_stoch < 1 OR qB_stoch < 1",

    "nonceiling_strict_definition":
        "qA_stoch < 1 AND qB_stoch < 1",

    "nonceiling_strict_role":
        "sensitivity only",

    "source_low25_definition":
        (
            "bottom floor(25%) absolute clean "
            "pair margin within source config"
        ),

    "bootstrap": {
        "unit":
            "whole source image",

        "replicates":
            BOOTSTRAPS,

        "seed":
            BOOTSTRAP_SEED,

        "pair_means_recomputed":
            True,
    },

    "editorial_decision":
        decision,

    "architecture_authorized":
        False,

    "important_note":
        (
            "Stage1NC alone can never authorize "
            "architecture design."
        ),
}


(
    OUT
    / "stage1nc_full_summary.json"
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
    "STAGE-1NC CONFIGURATION SUMMARY"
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
    "STAGE1NC PRIMARY PASS COUNT:",
    f"{len(passing_configs)}/5"
)

print(
    "PASSING CONFIGURATIONS:",
    passing_configs
)

print(
    "EDITORIAL DECISION:",
    decision
)

print()

print(
    "ARCHITECTURE AUTHORIZED: NO"
)

print(
    "STAGE-1NC EXECUTION: COMPLETE"
)