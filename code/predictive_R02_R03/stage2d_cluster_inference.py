from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import minimize_scalar
from scipy.stats import t


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "day6_pairwise_risk_transfer"
)

INPUT = (
    ROOT
    / "results"
    / "stage2c_oof_m0_vs_mcv"
)

OUT = (
    ROOT
    / "results"
    / "stage2d_cluster_inference"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# FROZEN INFERENCE
# =============================================================================

B = 10000

BASE_SEED = 20260827

ALPHA = 0.05


CONFIG_TARGETS = {
    "D3FER_AffectNet": [
        "rafdb",
        "fer2013",
        "expw",
    ],

    "FERMam_AffectNet": [
        "rafdb",
        "fer2013",
        "expw",
    ],

    "FERMam_RAF": [
        "affectnet7",
        "fer2013",
        "expw",
    ],

    "POSTERPP_AffectNet": [
        "rafdb",
        "fer2013",
        "expw",
    ],

    "POSTERPP_RAF": [
        "affectnet7",
        "fer2013",
        "expw",
    ],
}


ENDPOINTS = [
    "all",
    "low25",
]


# =============================================================================
# HELPERS
# =============================================================================

def stable_seed(
    *parts,
):
    text = (
        "|".join(
            str(x)
            for x in parts
        )
    )

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:4],
        byteorder="little",
        signed=False,
    )


def image_cluster_arrays(
    frame,
):
    """
    Return one record per image with sufficient statistics
    for exact cluster bootstrap of the row-level endpoint.

    ALL:
        all_sum / all_n

    LOW25:
        low_sum / low_n

    Low25 membership itself remains frozen.
    """

    work = frame[
        [
            "image_id",
            "low25",
            "delta_logloss_mcv_minus_m0",
        ]
    ].copy()

    work[
        "low25"
    ] = (
        work[
            "low25"
        ]
        .astype(bool)
    )

    work[
        "low_delta"
    ] = np.where(
        work[
            "low25"
        ],
        work[
            "delta_logloss_mcv_minus_m0"
        ],
        0.0,
    )

    work[
        "low_n"
    ] = (
        work[
            "low25"
        ]
        .astype(
            np.int64
        )
    )

    image = (
        work
        .groupby(
            "image_id",
            sort=False,
            as_index=False,
        )
        .agg(
            all_sum=(
                "delta_logloss_mcv_minus_m0",
                "sum",
            ),

            all_n=(
                "delta_logloss_mcv_minus_m0",
                "size",
            ),

            low_sum=(
                "low_delta",
                "sum",
            ),

            low_n=(
                "low_n",
                "sum",
            ),
        )
    )

    if not (
        image[
            "all_n"
        ]
        == 6
    ).all():

        raise RuntimeError(
            "Expected six pair records "
            "per image."
        )

    return image


def endpoint_estimate(
    image,
    endpoint,
):
    if endpoint == "all":

        numerator = (
            image[
                "all_sum"
            ].sum()
        )

        denominator = (
            image[
                "all_n"
            ].sum()
        )

    elif endpoint == "low25":

        numerator = (
            image[
                "low_sum"
            ].sum()
        )

        denominator = (
            image[
                "low_n"
            ].sum()
        )

    else:
        raise ValueError(
            endpoint
        )

    if denominator <= 0:
        raise RuntimeError(
            "Endpoint denominator <= 0."
        )

    return float(
        numerator
        / denominator
    )


def bootstrap_cell(
    image,
    *,
    seed,
):
    """
    Same image-resampling matrix is used for BOTH endpoints.
    """

    all_sum = (
        image[
            "all_sum"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    all_n = (
        image[
            "all_n"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    low_sum = (
        image[
            "low_sum"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    low_n = (
        image[
            "low_n"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    n = len(
        image
    )

    rng = np.random.default_rng(
        seed
    )

    boot_all = np.empty(
        B,
        dtype=np.float64,
    )

    boot_low = np.empty(
        B,
        dtype=np.float64,
    )

    chunk = 200

    offset = 0

    while offset < B:

        current = min(
            chunk,
            B - offset,
        )

        index = rng.integers(
            0,
            n,
            size=(
                current,
                n,
            ),
            endpoint=False,
        )

        all_num = (
            all_sum[
                index
            ]
            .sum(
                axis=1
            )
        )

        all_den = (
            all_n[
                index
            ]
            .sum(
                axis=1
            )
        )

        low_num = (
            low_sum[
                index
            ]
            .sum(
                axis=1
            )
        )

        low_den = (
            low_n[
                index
            ]
            .sum(
                axis=1
            )
        )

        if np.any(
            low_den <= 0
        ):
            raise RuntimeError(
                "Bootstrap low25 denominator "
                "became zero."
            )

        boot_all[
            offset:
            offset + current
        ] = (
            all_num
            / all_den
        )

        boot_low[
            offset:
            offset + current
        ] = (
            low_num
            / low_den
        )

        offset += current

    return {
        "all":
            boot_all,

        "low25":
            boot_low,
    }


def centered_bootstrap_p_negative(
    estimate,
    bootstrap,
):
    """
    One-sided H1: theta < 0.

    Under H0 theta = 0, approximate the null distribution by:
        bootstrap - estimate

    P = P(T_null <= observed estimate).
    """

    centered = (
        bootstrap
        - estimate
    )

    extreme = int(
        np.sum(
            centered
            <= estimate
        )
    )

    return float(
        (
            extreme
            + 1
        )
        /
        (
            len(
                bootstrap
            )
            + 1
        )
    )


def holm_adjust(
    pvalues,
):
    pvalues = np.asarray(
        pvalues,
        dtype=np.float64,
    )

    m = len(
        pvalues
    )

    order = np.argsort(
        pvalues
    )

    adjusted_sorted = np.empty(
        m,
        dtype=np.float64,
    )

    running = 0.0

    for rank, index in enumerate(
        order
    ):
        candidate = (
            (
                m
                - rank
            )
            * pvalues[
                index
            ]
        )

        running = max(
            running,
            candidate,
        )

        adjusted_sorted[
            rank
        ] = min(
            running,
            1.0,
        )

    adjusted = np.empty(
        m,
        dtype=np.float64,
    )

    for rank, index in enumerate(
        order
    ):
        adjusted[
            index
        ] = (
            adjusted_sorted[
                rank
            ]
        )

    return adjusted


def reml_tau2(
    effects,
    variances,
):
    effects = np.asarray(
        effects,
        dtype=np.float64,
    )

    variances = np.asarray(
        variances,
        dtype=np.float64,
    )

    if np.any(
        variances <= 0
    ):
        raise RuntimeError(
            "Non-positive sampling variance."
        )

    def objective(
        tau2,
    ):
        total_var = (
            variances
            + tau2
        )

        weights = (
            1.0
            / total_var
        )

        mu = float(
            np.sum(
                weights
                * effects
            )
            /
            np.sum(
                weights
            )
        )

        residual = float(
            np.sum(
                weights
                * (
                    effects
                    - mu
                ) ** 2
            )
        )

        # Restricted negative log-likelihood
        # up to additive constants.
        return 0.5 * (
            np.sum(
                np.log(
                    total_var
                )
            )
            +
            np.log(
                np.sum(
                    weights
                )
            )
            +
            residual
        )

    between = float(
        np.var(
            effects,
            ddof=1,
        )
    )

    upper = max(
        1e-10,
        100.0 * between,
        100.0 * float(
            np.max(
                variances
            )
        ),
    )

    result = minimize_scalar(
        objective,
        bounds=(
            0.0,
            upper,
        ),
        method="bounded",
        options={
            "xatol": 1e-15,
        },
    )

    if not result.success:
        raise RuntimeError(
            "REML optimization failed."
        )

    return max(
        0.0,
        float(
            result.x
        ),
    )


def hartung_knapp(
    effects,
    variances,
):
    effects = np.asarray(
        effects,
        dtype=np.float64,
    )

    variances = np.asarray(
        variances,
        dtype=np.float64,
    )

    k = len(
        effects
    )

    if k != 5:
        raise RuntimeError(
            "Expected exactly five "
            "primary configurations."
        )

    tau2 = reml_tau2(
        effects,
        variances,
    )

    weights = (
        1.0
        /
        (
            variances
            + tau2
        )
    )

    pooled = float(
        np.sum(
            weights
            * effects
        )
        /
        np.sum(
            weights
        )
    )

    q_hk = float(
        np.sum(
            weights
            * (
                effects
                - pooled
            ) ** 2
        )
        /
        (
            k
            - 1
        )
    )

    se_hk = float(
        np.sqrt(
            q_hk
            /
            np.sum(
                weights
            )
        )
    )

    critical = float(
        t.ppf(
            0.975,
            df=k - 1,
        )
    )

    lower = (
        pooled
        - critical
        * se_hk
    )

    upper = (
        pooled
        + critical
        * se_hk
    )

    # Descriptive heterogeneity statistic.
    fixed_weights = (
        1.0
        / variances
    )

    fixed_mean = float(
        np.sum(
            fixed_weights
            * effects
        )
        /
        np.sum(
            fixed_weights
        )
    )

    Q = float(
        np.sum(
            fixed_weights
            * (
                effects
                - fixed_mean
            ) ** 2
        )
    )

    i2 = (
        max(
            0.0,
            (
                Q
                - (
                    k
                    - 1
                )
            )
            / Q,
        )
        if Q > 0
        else 0.0
    )

    return {
        "k":
            k,

        "pooled_effect":
            pooled,

        "tau2_REML":
            tau2,

        "HK_SE":
            se_hk,

        "HK_q":
            q_hk,

        "ci95_lower":
            lower,

        "ci95_upper":
            upper,

        "Q_descriptive":
            Q,

        "I2_descriptive":
            i2,

        "negative_direction_count":
            int(
                np.sum(
                    effects
                    < 0
                )
            ),
    }


# =============================================================================
# LOAD CELLS + BOOTSTRAP
# =============================================================================

cell_rows = []

cell_bootstrap = {}


for config, targets in (
    CONFIG_TARGETS.items()
):

    cell_bootstrap[
        config
    ] = {}

    for target in targets:

        cell_name = (
            f"{config}__{target}"
        )

        path = (
            INPUT
            / (
                f"{cell_name}"
                "_oof_predictions.csv.gz"
            )
        )

        if not path.is_file():
            raise FileNotFoundError(
                path
            )

        frame = pd.read_csv(
            path,
            usecols=[
                "image_id",
                "low25",
                "delta_logloss_mcv_minus_m0",
            ],
        )

        image = image_cluster_arrays(
            frame
        )

        estimate_all = (
            endpoint_estimate(
                image,
                "all",
            )
        )

        estimate_low = (
            endpoint_estimate(
                image,
                "low25",
            )
        )

        boot = bootstrap_cell(
            image,
            seed=stable_seed(
                BASE_SEED,
                config,
                target,
            ),
        )

        cell_bootstrap[
            config
        ][
            target
        ] = boot

        cell_rows.append({
            "config":
                config,

            "target":
                target,

            "images":
                len(
                    image
                ),

            "DeltaLL_all":
                estimate_all,

            "DeltaLL_all_ci95_lower":
                float(
                    np.quantile(
                        boot[
                            "all"
                        ],
                        0.025,
                    )
                ),

            "DeltaLL_all_ci95_upper":
                float(
                    np.quantile(
                        boot[
                            "all"
                        ],
                        0.975,
                    )
                ),

            "DeltaLL_low25":
                estimate_low,

            "DeltaLL_low25_ci95_lower":
                float(
                    np.quantile(
                        boot[
                            "low25"
                        ],
                        0.025,
                    )
                ),

            "DeltaLL_low25_ci95_upper":
                float(
                    np.quantile(
                        boot[
                            "low25"
                        ],
                        0.975,
                    )
                ),
        })


cell_frame = pd.DataFrame(
    cell_rows
)

cell_frame.to_csv(
    OUT
    / "stage2d_cell_cluster_effects.csv",
    index=False,
)


# =============================================================================
# EQUAL-DOMAIN CONFIGURATION EFFECTS
# =============================================================================

config_rows = []

config_boot_arrays = {}


for config, targets in (
    CONFIG_TARGETS.items()
):

    config_boot_arrays[
        config
    ] = {}

    source_rows = (
        cell_frame[
            cell_frame[
                "config"
            ]
            == config
        ]
        .set_index(
            "target"
        )
    )

    for endpoint in ENDPOINTS:

        estimate_column = (
            "DeltaLL_all"
            if endpoint == "all"
            else "DeltaLL_low25"
        )

        estimates = np.asarray(
            [
                float(
                    source_rows.loc[
                        target,
                        estimate_column,
                    ]
                )
                for target in targets
            ],
            dtype=np.float64,
        )

        config_estimate = float(
            estimates.mean()
        )

        bootstrap = np.mean(
            np.stack(
                [
                    cell_bootstrap[
                        config
                    ][
                        target
                    ][
                        endpoint
                    ]
                    for target in targets
                ],
                axis=0,
            ),
            axis=0,
        )

        config_boot_arrays[
            config
        ][
            endpoint
        ] = bootstrap

        se = float(
            np.std(
                bootstrap,
                ddof=1,
            )
        )

        p_one_sided = (
            centered_bootstrap_p_negative(
                config_estimate,
                bootstrap,
            )
        )

        config_rows.append({
            "config":
                config,

            "endpoint":
                endpoint,

            "equal_domain_effect":
                config_estimate,

            "target_effect_1":
                estimates[0],

            "target_effect_2":
                estimates[1],

            "target_effect_3":
                estimates[2],

            "negative_target_count":
                int(
                    np.sum(
                        estimates
                        < 0
                    )
                ),

            "bootstrap_se":
                se,

            "ci95_lower":
                float(
                    np.quantile(
                        bootstrap,
                        0.025,
                    )
                ),

            "ci95_upper":
                float(
                    np.quantile(
                        bootstrap,
                        0.975,
                    )
                ),

            "p_one_sided_raw":
                p_one_sided,
        })


config_frame = pd.DataFrame(
    config_rows
)


# =============================================================================
# HOLM WITHIN ENDPOINT ACROSS FIVE PRIMARY CONFIGURATIONS
# =============================================================================

config_frame[
    "p_holm"
] = np.nan


for endpoint in ENDPOINTS:

    mask = (
        config_frame[
            "endpoint"
        ]
        == endpoint
    )

    adjusted = holm_adjust(
        config_frame.loc[
            mask,
            "p_one_sided_raw",
        ].to_numpy()
    )

    config_frame.loc[
        mask,
        "p_holm",
    ] = adjusted


config_frame[
    "endpoint_support"
] = (
    (
        config_frame[
            "equal_domain_effect"
        ]
        < 0
    )
    &
    (
        config_frame[
            "p_holm"
        ]
        < ALPHA
    )
)


config_frame.to_csv(
    OUT
    / "stage2d_configuration_effects.csv",
    index=False,
)


# =============================================================================
# CO-PRIMARY CONFIGURATION STATUS
# =============================================================================

coprimary_rows = []


for config in (
    CONFIG_TARGETS
):

    rows = (
        config_frame[
            config_frame[
                "config"
            ]
            == config
        ]
        .set_index(
            "endpoint"
        )
    )

    all_pass = bool(
        rows.loc[
            "all",
            "endpoint_support",
        ]
    )

    low_pass = bool(
        rows.loc[
            "low25",
            "endpoint_support",
        ]
    )

    coprimary_rows.append({
        "config":
            config,

        "DeltaLL_all":
            float(
                rows.loc[
                    "all",
                    "equal_domain_effect",
                ]
            ),

        "DeltaLL_all_p_holm":
            float(
                rows.loc[
                    "all",
                    "p_holm",
                ]
            ),

        "DeltaLL_all_support":
            all_pass,

        "DeltaLL_low25":
            float(
                rows.loc[
                    "low25",
                    "equal_domain_effect",
                ]
            ),

        "DeltaLL_low25_p_holm":
            float(
                rows.loc[
                    "low25",
                    "p_holm",
                ]
            ),

        "DeltaLL_low25_support":
            low_pass,

        "co_primary_configuration_support":
            (
                all_pass
                and low_pass
            ),
    })


coprimary_frame = pd.DataFrame(
    coprimary_rows
)


coprimary_frame.to_csv(
    OUT
    / "stage2d_coprimary_configuration_status.csv",
    index=False,
)


# =============================================================================
# RANDOM-EFFECTS META ANALYSIS ACROSS FIVE CONFIGURATIONS
# =============================================================================

meta_rows = []


for endpoint in ENDPOINTS:

    rows = (
        config_frame[
            config_frame[
                "endpoint"
            ]
            == endpoint
        ]
        .set_index(
            "config"
        )
    )

    effects = np.asarray(
        [
            rows.loc[
                config,
                "equal_domain_effect",
            ]
            for config
            in CONFIG_TARGETS
        ],
        dtype=np.float64,
    )

    variances = np.asarray(
        [
            rows.loc[
                config,
                "bootstrap_se",
            ] ** 2
            for config
            in CONFIG_TARGETS
        ],
        dtype=np.float64,
    )

    result = hartung_knapp(
        effects,
        variances,
    )

    result[
        "endpoint"
    ] = endpoint

    result[
        "direction_consistency_pass"
    ] = (
        result[
            "negative_direction_count"
        ]
        >= 4
    )

    result[
        "general_endpoint_support"
    ] = (
        result[
            "ci95_upper"
        ]
        < 0
        and
        result[
            "direction_consistency_pass"
        ]
    )

    meta_rows.append(
        result
    )


meta_frame = pd.DataFrame(
    meta_rows
)


meta_frame.to_csv(
    OUT
    / "stage2d_random_effects_meta.csv",
    index=False,
)


meta_map = (
    meta_frame
    .set_index(
        "endpoint"
    )
)


general_all = bool(
    meta_map.loc[
        "all",
        "general_endpoint_support",
    ]
)


general_low = bool(
    meta_map.loc[
        "low25",
        "general_endpoint_support",
    ]
)


general_coprimary = (
    general_all
    and general_low
)


negative_all = int(
    meta_map.loc[
        "all",
        "negative_direction_count",
    ]
)


negative_low = int(
    meta_map.loc[
        "low25",
        "negative_direction_count",
    ]
)


def direction_label(
    n_negative,
):

    if n_negative >= 4:
        return (
            "broad/general candidate"
        )

    if n_negative == 3:
        return (
            "representation-dependent/"
            "conditional"
        )

    return (
        "close general premise"
    )


full_summary = {
    "status":
        "STAGE2D_INFERENCE_COMPLETE",

    "bootstrap_replicates":
        B,

    "bootstrap_seed":
        BASE_SEED,

    "configuration_target_weighting":
        "equal-domain",

    "multiplicity":
        "Holm across five primary configurations separately per endpoint",

    "meta_model":
        "REML random effects with Hartung-Knapp CI",

    "DeltaLL_all": {
        "general_endpoint_support":
            general_all,

        "negative_configuration_count":
            negative_all,

        "direction_label":
            direction_label(
                negative_all
            ),

        "pooled_effect":
            float(
                meta_map.loc[
                    "all",
                    "pooled_effect",
                ]
            ),

        "ci95_lower":
            float(
                meta_map.loc[
                    "all",
                    "ci95_lower",
                ]
            ),

        "ci95_upper":
            float(
                meta_map.loc[
                    "all",
                    "ci95_upper",
                ]
            ),
    },

    "DeltaLL_low25": {
        "general_endpoint_support":
            general_low,

        "negative_configuration_count":
            negative_low,

        "direction_label":
            direction_label(
                negative_low
            ),

        "pooled_effect":
            float(
                meta_map.loc[
                    "low25",
                    "pooled_effect",
                ]
            ),

        "ci95_lower":
            float(
                meta_map.loc[
                    "low25",
                    "ci95_lower",
                ]
            ),

        "ci95_upper":
            float(
                meta_map.loc[
                    "low25",
                    "ci95_upper",
                ]
            ),
    },

    "general_co_primary_support":
        general_coprimary,

    "configuration_coprimary_support_count":
        int(
            coprimary_frame[
                "co_primary_configuration_support"
            ].sum()
        ),

    "k5_limitation":
        (
            "Heterogeneity and tau2 estimates "
            "are imprecise with five configurations."
        ),
}


(
    OUT
    / "stage2d_full_summary.json"
).write_text(
    json.dumps(
        full_summary,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)


# Save bootstrap arrays for audit/recalculation.
for config in CONFIG_TARGETS:

    np.savez_compressed(
        OUT
        / (
            f"{config}"
            "_configuration_bootstrap.npz"
        ),

        all=
            config_boot_arrays[
                config
            ][
                "all"
            ],

        low25=
            config_boot_arrays[
                config
            ][
                "low25"
            ],
    )


# =============================================================================
# PRINT FORMAL RESULTS
# =============================================================================

print(
    "=" * 160
)

print(
    "STAGE-2D CONFIGURATION EFFECTS"
)

print(
    "=" * 160
)


print(
    config_frame[
        [
            "config",
            "endpoint",
            "equal_domain_effect",
            "negative_target_count",
            "bootstrap_se",
            "ci95_lower",
            "ci95_upper",
            "p_one_sided_raw",
            "p_holm",
            "endpoint_support",
        ]
    ].to_string(
        index=False
    )
)


print()
print(
    "=" * 160
)

print(
    "CO-PRIMARY CONFIGURATION STATUS"
)

print(
    "=" * 160
)


print(
    coprimary_frame.to_string(
        index=False
    )
)


print()
print(
    "=" * 160
)

print(
    "RANDOM-EFFECTS META ANALYSIS"
)

print(
    "=" * 160
)


print(
    meta_frame[
        [
            "endpoint",
            "pooled_effect",
            "tau2_REML",
            "HK_SE",
            "ci95_lower",
            "ci95_upper",
            "negative_direction_count",
            "direction_consistency_pass",
            "general_endpoint_support",
        ]
    ].to_string(
        index=False
    )
)


print()
print(
    "GENERAL CO-PRIMARY SUPPORT:",
    general_coprimary,
)

print(
    "CONFIGURATION CO-PRIMARY SUPPORT COUNT:",
    int(
        coprimary_frame[
            "co_primary_configuration_support"
        ].sum()
    ),
    "/5",
)

print()

print(
    "IMPORTANT:"
)

print(
    "This result concerns incremental unseen-domain "
    "pairwise risk information beyond frozen M0."
)

print(
    "It does not yet establish image-level selective "
    "risk admissibility or architecture novelty."
)