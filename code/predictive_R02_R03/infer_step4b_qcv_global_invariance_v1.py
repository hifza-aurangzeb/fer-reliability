from __future__ import annotations

import hashlib
import json
import math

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

STEP4B = (
    ROOT
    / "results"
    / "step4b_qcv_global_invariance_v1"
)

OOF_ROOT = (
    STEP4B
    / "oof"
)

OUT = (
    STEP4B
    / "inference_v1"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

PROV = (
    ROOT
    / "provenance"
    / "step4b_qcv_global_invariance_v1"
)

AUDIT_LOG = (
    PROV
    / "STEP4B_INDEPENDENT_AUDIT_V1.log"
)

REPLAY_CONTROL = (
    STEP4B
    / "STEP4B_STAGE2C_FROZEN_REPLAY_POSITIVE_CONTROL15_V1.csv"
)

SAVED_CONFIG = (
    STEP4B
    / "STEP4B_CONFIG_ENDPOINT10_EQUAL_DOMAIN_V1.csv"
)


# =============================================================================
# FROZEN INFERENCE SPECIFICATION
# =============================================================================

BOOTSTRAPS = 10_000

# Fixed before running formal inference.
# This is a Monte-Carlo seed only; the point estimates are deterministic.
BOOTSTRAP_SEED = 20260828

EPS = 1e-15

ATOL = 1e-12

ENDPOINTS = [
    "all",
    "low25",
]


CONFIGS = {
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


EXPECTED_CONFIGS = 5

EXPECTED_CELLS = 15

EXPECTED_PAIR_ROWS = 477_540


# =============================================================================
# BASIC HELPERS
# =============================================================================

def sha256_file(
    path: Path,
) -> str:

    h = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):

            h.update(
                block
            )

    return h.hexdigest()


def binary_logloss_rows(
    y,
    p,
):

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    p = np.asarray(
        p,
        dtype=np.float64,
    )

    p = np.clip(
        p,
        EPS,
        1.0 - EPS,
    )

    return -(
        y
        *
        np.log(
            p
        )
        +
        (
            1.0 - y
        )
        *
        np.log(
            1.0 - p
        )
    )


def percentile_ci(
    x,
):

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    q = np.percentile(
        x,
        [
            2.5,
            97.5,
        ],
    )

    return (
        float(
            q[0]
        ),
        float(
            q[1]
        ),
    )


# =============================================================================
# FORMAL PREREQUISITES
# =============================================================================

if not AUDIT_LOG.is_file():

    raise FileNotFoundError(
        AUDIT_LOG
    )


audit_text = AUDIT_LOG.read_text(
    encoding="utf-8",
)


if (
    "STEP4B qCV GLOBAL-INVARIANCE "
    "INDEPENDENT AUDIT: PASS"
    not in audit_text
):

    raise RuntimeError(
        "Formal Step4b inference is blocked: "
        "independent audit PASS not found."
    )


if not REPLAY_CONTROL.is_file():

    raise FileNotFoundError(
        REPLAY_CONTROL
    )


replay = pd.read_csv(
    REPLAY_CONTROL
)


if (
    len(
        replay
    )
    !=
    15
):

    raise RuntimeError(
        "Frozen Stage-2C replay control "
        "does not contain 15 cells."
    )


if not replay[
    "positive_control_pass"
].astype(bool).all():

    raise RuntimeError(
        "Frozen Stage-2C replay control "
        "contains a failed cell."
    )


if (
    replay[
        "m0_replay_max_abs_error"
    ].max()
    >
    1e-12
):

    raise RuntimeError(
        "M0 frozen replay exceeds 1e-12."
    )


if (
    replay[
        "mcv_replay_max_abs_error"
    ].max()
    >
    1e-12
):

    raise RuntimeError(
        "MCV frozen replay exceeds 1e-12."
    )


print(
    "Formal Step4b computational prerequisites: PASS"
)


# =============================================================================
# CLUSTER BOOTSTRAP
# =============================================================================

def prepare_image_clusters(
    frame: pd.DataFrame,
    row_delta: np.ndarray,
    endpoint: str,
):

    work = frame[
        [
            "image_id",
            "low25",
        ]
    ].copy()

    work[
        "delta"
    ] = np.asarray(
        row_delta,
        dtype=np.float64,
    )


    all_image_ids = (
        work[
            "image_id"
        ]
        .astype(str)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )


    if endpoint == "all":

        selected = work.copy()

    elif endpoint == "low25":

        selected = work.loc[
            work[
                "low25"
            ].astype(bool)
        ].copy()

    else:

        raise ValueError(
            endpoint
        )


    grouped = (
        selected
        .assign(
            image_id=lambda x:
                x[
                    "image_id"
                ].astype(str)
        )
        .groupby(
            "image_id",
            sort=False,
        )[
            "delta"
        ]
        .agg(
            [
                "sum",
                "count",
            ]
        )
    )


    grouped = grouped.reindex(
        all_image_ids,
        fill_value=0,
    )


    sums = grouped[
        "sum"
    ].to_numpy(
        dtype=np.float64
    )

    counts = grouped[
        "count"
    ].to_numpy(
        dtype=np.int64
    )


    if len(
        sums
    ) != len(
        all_image_ids
    ):

        raise RuntimeError(
            "Image-cluster construction failure."
        )


    if endpoint == "all":

        if not np.all(
            counts == 6
        ):

            raise RuntimeError(
                "ALL endpoint must contain "
                "exactly six pair records/image."
            )


    denominator = int(
        counts.sum()
    )


    if denominator <= 0:

        raise RuntimeError(
            f"{endpoint}: zero selected pair records."
        )


    point = float(
        sums.sum()
        /
        denominator
    )


    return {
        "image_ids":
            all_image_ids,

        "sums":
            sums,

        "counts":
            counts,

        "n_images":
            len(
                all_image_ids
            ),

        "n_pair_records":
            denominator,

        "point":
            point,
    }


def cluster_bootstrap(
    clusters,
    *,
    seed,
):

    sums = clusters[
        "sums"
    ]

    counts = clusters[
        "counts"
    ]

    n = len(
        sums
    )


    rng = np.random.default_rng(
        seed
    )


    replicates = np.empty(
        BOOTSTRAPS,
        dtype=np.float64,
    )


    # Batched generation avoids creating an enormous
    # 10000 × N integer matrix in memory.
    batch_size = 100

    written = 0


    while written < BOOTSTRAPS:

        batch = min(
            batch_size,
            BOOTSTRAPS
            -
            written,
        )


        index = rng.integers(
            0,
            n,
            size=(
                batch,
                n,
            ),
        )


        numerator = sums[
            index
        ].sum(
            axis=1
        )


        denominator = counts[
            index
        ].sum(
            axis=1
        )


        if np.any(
            denominator <= 0
        ):

            raise RuntimeError(
                "Bootstrap replicate had "
                "zero endpoint records."
            )


        replicates[
            written:
            written + batch
        ] = (
            numerator
            /
            denominator
        )


        written += batch


    return replicates


# =============================================================================
# REML RANDOM-EFFECTS META-ANALYSIS
# =============================================================================

def restricted_objective(
    tau2,
    y,
    v,
):

    sigma2 = (
        v
        +
        tau2
    )


    if np.any(
        sigma2 <= 0
    ):

        return np.inf


    w = (
        1.0
        /
        sigma2
    )


    sw = float(
        w.sum()
    )


    mu = float(
        (
            w
            *
            y
        ).sum()
        /
        sw
    )


    residual = (
        y
        -
        mu
    )


    # -2 restricted log-likelihood,
    # omitting constants independent of tau².
    return float(
        np.log(
            sigma2
        ).sum()
        +
        math.log(
            sw
        )
        +
        (
            w
            *
            residual
            *
            residual
        ).sum()
    )


def estimate_reml_tau2(
    y,
    v,
):

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    v = np.asarray(
        v,
        dtype=np.float64,
    )


    if np.any(
        v <= 0
    ):

        raise RuntimeError(
            "All configuration sampling "
            "variances must be positive."
        )


    scale = max(
        float(
            np.var(
                y,
                ddof=1,
            )
        ),
        float(
            np.max(
                v
            )
        ),
        1e-12,
    )


    upper = max(
        1e-4,
        100.0
        *
        scale,
    )


    for _ in range(
        8
    ):

        result = minimize_scalar(
            lambda z:
                restricted_objective(
                    z,
                    y,
                    v,
                ),

            bounds=(
                0.0,
                upper,
            ),

            method="bounded",

            options={
                "xatol":
                    1e-15,
            },
        )


        if not result.success:

            raise RuntimeError(
                "REML optimization failed."
            )


        tau_candidate = float(
            result.x
        )


        if (
            tau_candidate
            <
            0.95
            *
            upper
        ):

            break


        upper *= 10.0


    obj_zero = restricted_objective(
        0.0,
        y,
        v,
    )

    obj_candidate = restricted_objective(
        tau_candidate,
        y,
        v,
    )


    if obj_zero <= obj_candidate:

        return 0.0


    return max(
        0.0,
        tau_candidate,
    )


def reml_hartung_knapp(
    effects,
    variances,
):

    y = np.asarray(
        effects,
        dtype=np.float64,
    )

    v = np.asarray(
        variances,
        dtype=np.float64,
    )


    k = len(
        y
    )


    if k != EXPECTED_CONFIGS:

        raise RuntimeError(
            f"Expected K=5; got {k}."
        )


    tau2 = estimate_reml_tau2(
        y,
        v,
    )


    w = (
        1.0
        /
        (
            v
            +
            tau2
        )
    )


    sw = float(
        w.sum()
    )


    mu = float(
        (
            w
            *
            y
        ).sum()
        /
        sw
    )


    # Standard Hartung-Knapp scale.
    hk_q = float(
        (
            w
            *
            (
                y
                -
                mu
            )
            ** 2
        ).sum()
        /
        (
            k
            -
            1
        )
    )


    se_hk = float(
        np.sqrt(
            hk_q
            /
            sw
        )
    )


    critical = float(
        t.ppf(
            0.975,
            df=(
                k
                -
                1
            ),
        )
    )


    ci_lower = float(
        mu
        -
        critical
        *
        se_hk
    )


    ci_upper = float(
        mu
        +
        critical
        *
        se_hk
    )


    # Classical Cochran Q / I² are reported
    # descriptively because K=5 is small.
    w_fixed = (
        1.0
        /
        v
    )


    mu_fixed = float(
        (
            w_fixed
            *
            y
        ).sum()
        /
        w_fixed.sum()
    )


    Q = float(
        (
            w_fixed
            *
            (
                y
                -
                mu_fixed
            )
            ** 2
        ).sum()
    )


    df_Q = (
        k
        -
        1
    )


    if Q > 0:

        I2 = float(
            max(
                0.0,
                (
                    Q
                    -
                    df_Q
                )
                /
                Q
            )
            *
            100.0
        )

    else:

        I2 = 0.0


    return {
        "k":
            k,

        "effect_reml":
            mu,

        "tau2_reml":
            tau2,

        "hk_scale_q":
            hk_q,

        "hk_se":
            se_hk,

        "hk_t_critical":
            critical,

        "hk_ci95_lower":
            ci_lower,

        "hk_ci95_upper":
            ci_upper,

        "cochran_Q":
            Q,

        "cochran_Q_df":
            df_Q,

        "I2_percent":
            I2,
    }


# =============================================================================
# INPUT HASH LEDGER
# =============================================================================

input_hash_rows = []


for config, targets in CONFIGS.items():

    for target in targets:

        path = (
            OOF_ROOT
            / (
                f"{config}__{target}"
                "_step4b_oof.csv.gz"
            )
        )


        if not path.is_file():

            raise FileNotFoundError(
                path
            )


        input_hash_rows.append({
            "config":
                config,

            "target":
                target,

            "path":
                str(
                    path.resolve()
                ),

            "sha256":
                sha256_file(
                    path
                ),
        })


pd.DataFrame(
    input_hash_rows
).to_csv(
    OUT
    / "STEP4B_INFERENCE_INPUT_SHA_LEDGER_V1.csv",
    index=False,
)


# =============================================================================
# CELL-LEVEL POINT EFFECTS + BOOTSTRAP
# =============================================================================

cell_rows = []

cell_boot = {}

total_pair_rows = 0

cell_index = 0


for config, targets in CONFIGS.items():

    for target in targets:

        cell_index += 1


        cell = (
            f"{config}__{target}"
        )


        path = (
            OOF_ROOT
            / f"{cell}_step4b_oof.csv.gz"
        )


        frame = pd.read_csv(
            path
        )


        total_pair_rows += len(
            frame
        )


        required = {
            "image_id",
            "pair_error",
            "low25",
            "p_error_mgi_oof",
            "p_error_mgicv_oof",
            "delta_logloss_cv_given_gi",
        }


        missing = (
            required
            -
            set(
                frame.columns
            )
        )


        if missing:

            raise RuntimeError(
                f"{cell}: missing columns "
                f"{sorted(missing)}"
            )


        y = (
            frame[
                "pair_error"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )


        loss_mgi = binary_logloss_rows(
            y,
            frame[
                "p_error_mgi_oof"
            ].to_numpy(
                dtype=np.float64
            ),
        )


        loss_mgicv = binary_logloss_rows(
            y,
            frame[
                "p_error_mgicv_oof"
            ].to_numpy(
                dtype=np.float64
            ),
        )


        row_delta = (
            loss_mgicv
            -
            loss_mgi
        )


        # Verify the frozen derived column.
        maximum_delta_error = float(
            np.max(
                np.abs(
                    row_delta
                    -
                    frame[
                        "delta_logloss_cv_given_gi"
                    ].to_numpy(
                        dtype=np.float64
                    )
                )
            )
        )


        if maximum_delta_error > ATOL:

            raise RuntimeError(
                f"{cell}: stored delta-logloss "
                f"mismatch {maximum_delta_error:.3e}"
            )


        for endpoint_index, endpoint in enumerate(
            ENDPOINTS
        ):

            clusters = prepare_image_clusters(
                frame,
                row_delta,
                endpoint,
            )


            # Independent deterministic stream per cell/endpoint.
            seed = (
                BOOTSTRAP_SEED
                +
                10_000
                *
                cell_index
                +
                100
                *
                endpoint_index
            )


            reps = cluster_bootstrap(
                clusters,
                seed=seed,
            )


            boot_se = float(
                np.std(
                    reps,
                    ddof=1,
                )
            )


            if not np.isfinite(
                boot_se
            ) or boot_se <= 0:

                raise RuntimeError(
                    f"{cell}/{endpoint}: "
                    "invalid bootstrap SE."
                )


            ci_low, ci_high = percentile_ci(
                reps
            )


            key = (
                config,
                target,
                endpoint,
            )


            cell_boot[
                key
            ] = reps


            cell_rows.append({
                "config":
                    config,

                "target":
                    target,

                "endpoint":
                    endpoint,

                "n_images_resampled":
                    clusters[
                        "n_images"
                    ],

                "n_pair_records_endpoint":
                    clusters[
                        "n_pair_records"
                    ],

                "bootstrap_replicates":
                    BOOTSTRAPS,

                "bootstrap_seed":
                    seed,

                "delta_ll_cv_given_gi":
                    clusters[
                        "point"
                    ],

                "bootstrap_se":
                    boot_se,

                "bootstrap_ci95_lower":
                    ci_low,

                "bootstrap_ci95_upper":
                    ci_high,
            })


cell_table = pd.DataFrame(
    cell_rows
)


if len(
    cell_table
) != (
    EXPECTED_CELLS
    *
    2
):

    raise RuntimeError(
        "Expected 30 cell-endpoint rows."
    )


if total_pair_rows != EXPECTED_PAIR_ROWS:

    raise RuntimeError(
        f"Expected {EXPECTED_PAIR_ROWS} pair rows; "
        f"found {total_pair_rows}."
    )


cell_table.to_csv(
    OUT
    / "STEP4B_INFERENCE_CELL30_V1.csv",
    index=False,
)


print(
    "15 cells × 2 endpoints clustered bootstrap: PASS"
)

print(
    "477540/477540 OOF pair records covered: PASS"
)


# =============================================================================
# EQUAL-DOMAIN CONFIGURATION EFFECTS
# =============================================================================

config_rows = []

config_boot = {}


for config, targets in CONFIGS.items():

    for endpoint in ENDPOINTS:

        target_points = []

        target_reps = []


        for target in targets:

            row = cell_table.loc[
                (
                    cell_table[
                        "config"
                    ]
                    ==
                    config
                )
                &
                (
                    cell_table[
                        "target"
                    ]
                    ==
                    target
                )
                &
                (
                    cell_table[
                        "endpoint"
                    ]
                    ==
                    endpoint
                )
            ]


            if len(
                row
            ) != 1:

                raise RuntimeError(
                    f"{config}/{target}/{endpoint}: "
                    "cell lookup failure."
                )


            target_points.append(
                float(
                    row.iloc[
                        0
                    ][
                        "delta_ll_cv_given_gi"
                    ]
                )
            )


            target_reps.append(
                cell_boot[
                    (
                        config,
                        target,
                        endpoint,
                    )
                ]
            )


        # Equal target-domain weighting.
        effect = float(
            np.mean(
                target_points
            )
        )


        reps = np.mean(
            np.stack(
                target_reps,
                axis=0,
            ),
            axis=0,
        )


        se = float(
            np.std(
                reps,
                ddof=1,
            )
        )


        variance = (
            se
            *
            se
        )


        ci_low, ci_high = percentile_ci(
            reps
        )


        config_boot[
            (
                config,
                endpoint,
            )
        ] = reps


        config_rows.append({
            "config":
                config,

            "endpoint":
                endpoint,

            "n_targets":
                3,

            "targets":
                "|".join(
                    sorted(
                        targets
                    )
                ),

            "delta_ll_cv_given_gi":
                effect,

            "bootstrap_se":
                se,

            "bootstrap_variance":
                variance,

            "bootstrap_ci95_lower":
                ci_low,

            "bootstrap_ci95_upper":
                ci_high,

            "beneficial_direction":
                bool(
                    effect
                    <
                    0
                ),
        })


config_table = pd.DataFrame(
    config_rows
)


if len(
    config_table
) != 10:

    raise RuntimeError(
        "Expected 10 configuration-endpoint rows."
    )


# Mandatory point-estimate consistency with frozen builder.
saved_config = pd.read_csv(
    SAVED_CONFIG
)


check = config_table.merge(
    saved_config[
        [
            "config",
            "endpoint",
            "delta_ll_cv_given_gi",
        ]
    ],
    on=[
        "config",
        "endpoint",
    ],
    how="inner",
    suffixes=(
        "_infer",
        "_builder",
    ),
    validate="one_to_one",
)


if len(
    check
) != 10:

    raise RuntimeError(
        "Frozen configuration-summary "
        "consistency merge != 10."
    )


max_effect_error = float(
    np.max(
        np.abs(
            check[
                "delta_ll_cv_given_gi_infer"
            ]
            -
            check[
                "delta_ll_cv_given_gi_builder"
            ]
        )
    )
)


if max_effect_error > ATOL:

    raise RuntimeError(
        "Inference point estimates disagree "
        "with frozen builder: "
        f"{max_effect_error:.3e}"
    )


config_table.to_csv(
    OUT
    / "STEP4B_INFERENCE_CONFIG10_EQUAL_DOMAIN_V1.csv",
    index=False,
)


print(
    "5 configurations × 2 endpoints "
    "equal-domain bootstrap effects: PASS"
)

print(
    "Frozen Step4b configuration point-estimate "
    "identity: PASS"
)


# =============================================================================
# RANDOM-EFFECTS / HARTUNG-KNAPP
# =============================================================================

meta_rows = []


for endpoint in ENDPOINTS:

    g = (
        config_table.loc[
            config_table[
                "endpoint"
            ]
            ==
            endpoint
        ]
        .sort_values(
            "config"
        )
        .reset_index(
            drop=True
        )
    )


    if len(
        g
    ) != 5:

        raise RuntimeError(
            f"{endpoint}: expected 5 configs."
        )


    result = reml_hartung_knapp(
        effects=g[
            "delta_ll_cv_given_gi"
        ].to_numpy(
            dtype=np.float64
        ),

        variances=g[
            "bootstrap_variance"
        ].to_numpy(
            dtype=np.float64
        ),
    )


    negative_configs = int(
        (
            g[
                "delta_ll_cv_given_gi"
            ]
            <
            0
        ).sum()
    )


    hk_pass = bool(
        result[
            "hk_ci95_upper"
        ]
        <
        0
    )


    direction_pass = bool(
        negative_configs
        >=
        4
    )


    endpoint_pass = bool(
        hk_pass
        and
        direction_pass
    )


    meta_rows.append({
        "endpoint":
            endpoint,

        **result,

        "negative_configs":
            negative_configs,

        "required_negative_configs":
            4,

        "hk_upper_below_zero":
            hk_pass,

        "direction_requirement_pass":
            direction_pass,

        "endpoint_formal_pass":
            endpoint_pass,
    })


meta_table = pd.DataFrame(
    meta_rows
)


meta_table.to_csv(
    OUT
    / "STEP4B_INFERENCE_META2_REML_HK_V1.csv",
    index=False,
)


# =============================================================================
# FORMAL PREDECLARED VERDICT
# =============================================================================

all_row = meta_table.loc[
    meta_table[
        "endpoint"
    ]
    ==
    "all"
].iloc[
    0
]


low_row = meta_table.loc[
    meta_table[
        "endpoint"
    ]
    ==
    "low25"
].iloc[
    0
]


all_pass = bool(
    all_row[
        "endpoint_formal_pass"
    ]
)


low_pass = bool(
    low_row[
        "endpoint_formal_pass"
    ]
)


if (
    all_pass
    and
    low_pass
):

    verdict = (
        "PAIR_SPECIFIC_CONTROL_PASS"
    )


elif (
    low_pass
    and
    not all_pass
):

    verdict = (
        "LOW_MARGIN_CONDITIONAL_SUPPORT"
    )


elif (
    not all_pass
    and
    not low_pass
):

    verdict = (
        "GLOBAL_INVARIANCE_EXPLANATION_NOT_REJECTED"
    )


else:

    verdict = (
        "FULL_POPULATION_ONLY_"
        "INCONCLUSIVE_LOW25"
    )


formal = {
    "analysis":
        (
            "Step 4b qCV global-invariance "
            "formal inference"
        ),

    "bootstrap_unit":
        "whole image",

    "bootstrap_replicates":
        BOOTSTRAPS,

    "bootstrap_seed":
        BOOTSTRAP_SEED,

    "pair_relations_preserved":
        True,

    "configuration_aggregation":
        (
            "unweighted arithmetic mean "
            "of three target-domain effects"
        ),

    "meta_analysis":
        "REML random effects",

    "confidence_interval":
        "Hartung-Knapp 95%",

    "k_configurations":
        5,

    "formal_rule": {
        "all":
            (
                "HK upper95 < 0 AND "
                ">=4/5 config effects negative"
            ),

        "low25":
            (
                "HK upper95 < 0 AND "
                ">=4/5 config effects negative"
            ),

        "full_pair_specific_pass":
            (
                "both ALL and LOW25 "
                "formal endpoint gates pass"
            ),
    },

    "all_endpoint_pass":
        all_pass,

    "low25_endpoint_pass":
        low_pass,

    "formal_verdict":
        verdict,

    "interpretation_limit":
        (
            "This tests incremental unseen-domain "
            "pair-error information conditional on "
            "an image-level global invariance control. "
            "It does not establish semantic validity, "
            "global composability, autonomous decision "
            "utility, or training utility."
        ),
}


with (
    OUT
    / "STEP4B_INFERENCE_GLOBAL_VERDICT_V1.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        formal,
        f,
        indent=2,
    )


# =============================================================================
# SAVE CONFIG BOOTSTRAPS FOR INDEPENDENT AUDIT
# =============================================================================

npz_payload = {}


for (
    config,
    endpoint,
), values in config_boot.items():

    key = (
        config
        .replace(
            "-",
            "_"
        )
        .replace(
            "/",
            "_"
        )
        +
        "__"
        +
        endpoint
    )


    npz_payload[
        key
    ] = values.astype(
        np.float64
    )


np.savez_compressed(
    OUT
    / "STEP4B_INFERENCE_CONFIG_BOOTSTRAP10000_V1.npz",
    **npz_payload,
)


# =============================================================================
# PRINT
# =============================================================================

print()
print(
    "=" * 130
)

print(
    "STEP 4b — FORMAL GLOBAL-INVARIANCE CONTROL INFERENCE"
)

print(
    "=" * 130
)


print()
print(
    "EQUAL-DOMAIN CONFIGURATION EFFECTS"
)

print(
    config_table[
        [
            "config",
            "endpoint",
            "delta_ll_cv_given_gi",
            "bootstrap_se",
            "bootstrap_ci95_lower",
            "bootstrap_ci95_upper",
            "beneficial_direction",
        ]
    ].to_string(
        index=False
    )
)


print()
print(
    "REML + HARTUNG-KNAPP"
)

print(
    meta_table[
        [
            "endpoint",
            "effect_reml",
            "hk_ci95_lower",
            "hk_ci95_upper",
            "tau2_reml",
            "I2_percent",
            "negative_configs",
            "endpoint_formal_pass",
        ]
    ].to_string(
        index=False
    )
)


print()
print(
    "FORMAL VERDICT:"
)

print(
    verdict
)


print()
print(
    "=" * 130
)

print(
    "STEP4B FORMAL INFERENCE: PASS"
)

print(
    "=" * 130
)