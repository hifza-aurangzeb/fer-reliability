from __future__ import annotations

import hashlib
import json
import platform
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from sklearn.exceptions import (
    ConvergenceWarning,
)

from sklearn.linear_model import (
    LogisticRegression,
)

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "day6_pairwise_risk_transfer"
)

PAIR_ROOT = (
    ROOT
    / "results"
    / "stage2b_label_grounded"
)

OLD_OOF_ROOT = (
    ROOT
    / "results"
    / "stage2c_oof_m0_vs_mcv"
)

QCV_ROOT = (
    ROOT
    / "results"
    / "stage2_target_qcv_assembled"
)

BANK = (
    ROOT
    / "results"
    / "stage2_target_qcv"
)

OUT = (
    ROOT
    / "results"
    / "step4b_qcv_global_invariance_v1"
)

QGI_PACKAGE_OUT = (
    OUT
    / "qgi_packages"
)

OOF_OUT = (
    OUT
    / "oof"
)

PROV = (
    ROOT
    / "provenance"
    / "step4b_qcv_global_invariance_v1"
)

for d in [
    OUT,
    QGI_PACKAGE_OUT,
    OOF_OUT,
    PROV,
]:
    d.mkdir(
        parents=True,
        exist_ok=True,
    )


REPLAY_POSITIVE_CONTROL = (
    OUT
    / "STEP4B_STAGE2C_FROZEN_REPLAY_POSITIVE_CONTROL15_V1.csv"
)
# =============================================================================
# FROZEN SPECIFICATION
# =============================================================================

BASE_CONTINUOUS = [
    "absolute_pair_margin",
    "msp",
    "entropy",
    "top2_margin",
]

PAIR_FEATURE = "pair_id"

OUTCOME = "pair_error"

FOLD_COLUMN = "fold"

N_FOLDS = 5

C = 1.0

MAX_ITER = 5000

EPS = 1e-15

REPRO_ATOL = 1e-12

N_DRAWS = 16


DET_FAMILIES = {
    "blur":
        "gaussian_blur_s2",

    "brightness":
        "brightness_s2",

    "jpeg":
        "jpeg_s2",
}


STOCH_FAMILIES = {
    "noise":
        "gaussian_noise_s2",

    "occlusion":
        "random_occlusion_s2",
}


CONFIGS = {
    "D3FER_AffectNet": {
        "model":
            "D3FER",

        "source":
            "affectnet7",

        "targets": [
            "rafdb",
            "fer2013",
            "expw",
        ],
    },

    "FERMam_AffectNet": {
        "model":
            "FERMam",

        "source":
            "affectnet7",

        "targets": [
            "rafdb",
            "fer2013",
            "expw",
        ],
    },

    "FERMam_RAF": {
        "model":
            "FERMam",

        "source":
            "rafdb",

        "targets": [
            "affectnet7",
            "fer2013",
            "expw",
        ],
    },

    "POSTERPP_AffectNet": {
        "model":
            "POSTERv2",

        "source":
            "affectnet7",

        "targets": [
            "rafdb",
            "fer2013",
            "expw",
        ],
    },

    "POSTERPP_RAF": {
        "model":
            "POSTERv2",

        "source":
            "rafdb",

        "targets": [
            "affectnet7",
            "fer2013",
            "expw",
        ],
    },
}


EXPECTED_IMAGE_ROWS = 79590

EXPECTED_PAIR_ROWS = 477540

EXPECTED_CELLS = 15


# =============================================================================
# INPUT HASH LEDGER
# =============================================================================

input_rows = []

seen_inputs = set()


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


def register_input(
    path: Path,
    role: str,
    config: str,
    target: str,
    condition: str = "",
):

    path = path.resolve()

    if not path.is_file():

        raise FileNotFoundError(
            path
        )

    key = str(
        path
    )

    if key in seen_inputs:
        return

    seen_inputs.add(
        key
    )

    input_rows.append({
        "role":
            role,

        "config":
            config,

        "target":
            target,

        "condition":
            condition,

        "path":
            str(
                path
            ),

        "sha256":
            sha256_file(
                path
            ),
    })


# =============================================================================
# STAGE-2C COMPATIBILITY HELPERS
# =============================================================================

def make_encoder():

    try:

        return OneHotEncoder(
            handle_unknown="error",
            sparse_output=False,
            dtype=np.float64,
        )

    except TypeError:

        return OneHotEncoder(
            handle_unknown="error",
            sparse=False,
            dtype=np.float64,
        )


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
            1.0
            -
            y
        )
        *
        np.log(
            1.0 - p
        )
    )


def fit_logistic(
    X,
    y,
):

    model = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        class_weight=None,
        max_iter=MAX_ITER,
    )

    with warnings.catch_warnings(
        record=True
    ) as caught:

        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        model.fit(
            X,
            y,
        )


    convergence_messages = [
        str(
            item.message
        )
        for item in caught
        if issubclass(
            item.category,
            ConvergenceWarning,
        )
    ]


    if convergence_messages:

        raise RuntimeError(
            "Logistic regression did not converge: "
            +
            " | ".join(
                convergence_messages
            )
        )


    return model


# =============================================================================
# qGI CONSTRUCTION
# =============================================================================

def load_condition_persistence(
    directory: Path,
    clean_paths: list[str],
    clean_prediction: np.ndarray,
    config: str,
    target: str,
    condition_name: str,
):

    logits_path = (
        directory
        / "logits.npy"
    )

    metrics_path = (
        directory
        / "sample_metrics.csv"
    )

    register_input(
        logits_path,
        role="intervention_logits",
        config=config,
        target=target,
        condition=condition_name,
    )

    register_input(
        metrics_path,
        role="intervention_sample_metrics",
        config=config,
        target=target,
        condition=condition_name,
    )


    metric_paths = (
        pd.read_csv(
            metrics_path,
            usecols=[
                "path",
            ],
        )[
            "path"
        ]
        .astype(str)
        .tolist()
    )


    if metric_paths != clean_paths:

        raise RuntimeError(
            f"{config} -> {target} | "
            f"{condition_name}: "
            "intervention path order does not "
            "match frozen Stage-2B image order."
        )


    logits = np.load(
        logits_path,
        mmap_mode="r",
    )


    expected_shape = (
        len(
            clean_paths
        ),
        7,
    )


    if logits.shape != expected_shape:

        raise RuntimeError(
            f"{config}->{target} "
            f"{condition_name}: "
            f"logits shape {logits.shape} "
            f"!= {expected_shape}"
        )


    if not np.isfinite(
        logits
    ).all():

        raise RuntimeError(
            f"{config}->{target} "
            f"{condition_name}: "
            "non-finite logits."
        )


    intervention_prediction = np.argmax(
        logits,
        axis=1,
    )


    persistence = (
        intervention_prediction
        ==
        clean_prediction
    ).astype(
        np.float64
    )


    return persistence


def construct_qgi(
    config: str,
    target: str,
    model: str,
    source: str,
):

    image_path = (
        PAIR_ROOT
        / (
            f"{config}__{target}"
            "_image_records.csv.gz"
        )
    )

    register_input(
        image_path,
        role="stage2b_image_records",
        config=config,
        target=target,
    )


    # Explicit qGI leakage firewall:
    # only label-free columns are loaded.
    images = pd.read_csv(
        image_path,
        usecols=[
            "image_index",
            "image_id",
            "path",
            "clean_prediction",
        ],
    )


    n = len(
        images
    )


    expected_index = np.arange(
        n,
        dtype=np.int64,
    )


    actual_index = (
        images[
            "image_index"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )


    if not np.array_equal(
        actual_index,
        expected_index,
    ):

        raise RuntimeError(
            f"{config}->{target}: "
            "image_index is not exactly 0..N-1."
        )


    if images[
        "image_id"
    ].duplicated().any():

        raise RuntimeError(
            f"{config}->{target}: "
            "duplicate image_id."
        )


    clean_paths = (
        images[
            "path"
        ]
        .astype(str)
        .tolist()
    )


    clean_prediction = (
        images[
            "clean_prediction"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )


    if (
        clean_prediction.min()
        < 0
        or
        clean_prediction.max()
        > 6
    ):

        raise RuntimeError(
            f"{config}->{target}: "
            "clean prediction outside 0..6."
        )


    deterministic = {}


    for short_name, family in (
        DET_FAMILIES.items()
    ):

        directory = (
            BANK
            / "deterministic"
            / model
            / f"train_{source}"
            / f"eval_{target}"
            / family
        )


        deterministic[
            short_name
        ] = load_condition_persistence(
            directory=directory,
            clean_paths=clean_paths,
            clean_prediction=clean_prediction,
            config=config,
            target=target,
            condition_name=family,
        )


    stochastic_sums = {
        short_name:
            np.zeros(
                n,
                dtype=np.float64,
            )
        for short_name
        in STOCH_FAMILIES
    }


    for draw in range(
        N_DRAWS
    ):

        for short_name, family in (
            STOCH_FAMILIES.items()
        ):

            directory = (
                BANK
                / f"draw_{draw:02d}"
                / model
                / f"train_{source}"
                / f"eval_{target}"
                / family
            )


            stochastic_sums[
                short_name
            ] += load_condition_persistence(
                directory=directory,
                clean_paths=clean_paths,
                clean_prediction=clean_prediction,
                config=config,
                target=target,
                condition_name=(
                    f"{family}"
                    f"__draw_{draw:02d}"
                ),
            )


    noise = (
        stochastic_sums[
            "noise"
        ]
        /
        float(
            N_DRAWS
        )
    )


    occlusion = (
        stochastic_sums[
            "occlusion"
        ]
        /
        float(
            N_DRAWS
        )
    )


    blur = deterministic[
        "blur"
    ]

    brightness = deterministic[
        "brightness"
    ]

    jpeg = deterministic[
        "jpeg"
    ]


    # Exact family-matched global invariance control.
    qgi = (
        blur
        +
        noise
        +
        brightness
        +
        jpeg
        +
        occlusion
    ) / 5.0


    if (
        np.min(
            qgi
        )
        < -1e-12
        or
        np.max(
            qgi
        )
        > 1.0 + 1e-12
    ):

        raise RuntimeError(
            f"{config}->{target}: "
            "qGI outside [0,1]."
        )


    # Same 80-tick evidence ensemble as qCV.
    tick_error = np.max(
        np.abs(
            qgi
            *
            80.0
            -
            np.round(
                qgi
                *
                80.0
            )
        )
    )


    if tick_error > 1e-8:

        raise RuntimeError(
            f"{config}->{target}: "
            "qGI is not on exact T/80 grid; "
            f"max tick error={tick_error}"
        )


    package_path = (
        QGI_PACKAGE_OUT
        / f"{config}__{target}_qgi.npz"
    )


    np.savez_compressed(
        package_path,

        qgi_blur=
            blur.astype(
                np.float32
            ),

        qgi_noise_mean16=
            noise.astype(
                np.float32
            ),

        qgi_brightness=
            brightness.astype(
                np.float32
            ),

        qgi_jpeg=
            jpeg.astype(
                np.float32
            ),

        qgi_occlusion_mean16=
            occlusion.astype(
                np.float32
            ),

        qgi=
            qgi.astype(
                np.float32
            ),
    )


    image_out = images.copy()

    image_out[
        "config"
    ] = config

    image_out[
        "target"
    ] = target

    image_out[
        "qgi_blur"
    ] = blur

    image_out[
        "qgi_noise_mean16"
    ] = noise

    image_out[
        "qgi_brightness"
    ] = brightness

    image_out[
        "qgi_jpeg"
    ] = jpeg

    image_out[
        "qgi_occlusion_mean16"
    ] = occlusion

    image_out[
        "qgi"
    ] = qgi


    return (
        image_out,
        qgi,
    )


# =============================================================================
# FROZEN qCV INPUT IDENTITY
# =============================================================================

def verify_qcv_matrix_identity(
    frame: pd.DataFrame,
    config: str,
    target: str,
):

    qcv_path = (
        QCV_ROOT
        / f"{config}__{target}_qcv.npz"
    )

    register_input(
        qcv_path,
        role="assembled_qcv_npz",
        config=config,
        target=target,
    )


    with np.load(
        qcv_path,
        allow_pickle=False,
    ) as z:

        qcv_matrix = z[
            "qcv"
        ]


    image_index = (
        frame[
            "image_index"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    pair_index = (
        frame[
            "pair_index"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )


    expected = qcv_matrix[
        image_index,
        pair_index,
    ].astype(
        np.float64
    )


    observed = (
        frame[
            "qcv"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


    finite = (
        np.isfinite(
            expected
        )
        &
        np.isfinite(
            observed
        )
    )


    if not finite.all():

        raise RuntimeError(
            f"{config}->{target}: "
            "non-finite qCV in Stage-2B population."
        )


    maximum = float(
        np.max(
            np.abs(
                expected
                -
                observed
            )
        )
    )


    if maximum > 1e-7:

        raise RuntimeError(
            f"{config}->{target}: "
            "Stage-2B qCV does not match "
            "assembled qCV matrix; "
            f"max abs diff={maximum}"
        )


    return maximum


# =============================================================================
# FROZEN STAGE-2C ROW IDENTITY
# =============================================================================

def verify_old_oof_row_identity(
    frame: pd.DataFrame,
    frozen: pd.DataFrame,
    config: str,
    target: str,
):

    if len(
        frame
    ) != len(
        frozen
    ):

        raise RuntimeError(
            f"{config}->{target}: "
            "old OOF row count mismatch."
        )


    exact_columns = [
        "config",
        "source",
        "target",
        "image_index",
        "image_id",
        "fold",
        "pair_index",
        "pair_id",
        "pair_error",
        "low25",
    ]


    for column in exact_columns:

        a = (
            frame[
                column
            ]
            .astype(str)
            .to_numpy()
        )

        b = (
            frozen[
                column
            ]
            .astype(str)
            .to_numpy()
        )


        if not np.array_equal(
            a,
            b,
        ):

            raise RuntimeError(
                f"{config}->{target}: "
                f"old OOF row identity mismatch "
                f"for column {column}."
            )


# =============================================================================
# OOF RISK MODELS
# =============================================================================

def run_oof_models(
    frame: pd.DataFrame,
    qgi: np.ndarray,
    frozen_oof: pd.DataFrame,
    config: str,
    target: str,
):

    frame = frame.copy()


    image_index = (
        frame[
            "image_index"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )


    frame[
        "qgi"
    ] = qgi[
        image_index
    ]


    required = (
        set(
            BASE_CONTINUOUS
        )
        |
        {
            PAIR_FEATURE,
            "qcv",
            "qgi",
            OUTCOME,
            FOLD_COLUMN,
            "image_id",
            "low25",
        }
    )


    missing = (
        required
        -
        set(
            frame.columns
        )
    )


    if missing:

        raise RuntimeError(
            f"{config}->{target}: "
            f"missing columns "
            f"{sorted(missing)}"
        )


    if (
        frame[
            "image_id"
        ].nunique()
        *
        6
        !=
        len(
            frame
        )
    ):

        raise RuntimeError(
            f"{config}->{target}: "
            "expected exactly six pair records per image."
        )


    folds = np.sort(
        frame[
            FOLD_COLUMN
        ].unique()
    )


    if not np.array_equal(
        folds,
        np.arange(
            N_FOLDS
        ),
    ):

        raise RuntimeError(
            f"{config}->{target}: "
            "fold IDs are not 0..4."
        )


    y_all = (
        frame[
            OUTCOME
        ]
        .astype(
            np.int64
        )
        .to_numpy()
    )


    if set(
        np.unique(
            y_all
        )
    ) != {
        0,
        1,
    }:

        raise RuntimeError(
            f"{config}->{target}: "
            "degenerate binary outcome."
        )


    for column in (
        BASE_CONTINUOUS
        +
        [
            "qcv",
            "qgi",
        ]
    ):

        values = (
            frame[
                column
            ]
            .to_numpy(
                dtype=np.float64
            )
        )


        if not np.all(
            np.isfinite(
                values
            )
        ):

            raise RuntimeError(
                f"{config}->{target}: "
                f"non-finite {column}."
            )


    n = len(
        frame
    )


    p_m0 = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p_mcv = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p_mgi = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    p_mgicv = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )


    for fold in range(
        N_FOLDS
    ):

        test_mask = (
            frame[
                FOLD_COLUMN
            ].to_numpy()
            ==
            fold
        )

        train_mask = (
            ~test_mask
        )


        train = frame.loc[
            train_mask
        ].copy()

        test = frame.loc[
            test_mask
        ].copy()


        train_images = set(
            train[
                "image_id"
            ].astype(str)
        )

        test_images = set(
            test[
                "image_id"
            ].astype(str)
        )


        if (
            train_images
            &
            test_images
        ):

            raise RuntimeError(
                f"{config}->{target} fold {fold}: "
                "image leakage."
            )


        y_train = (
            train[
                OUTCOME
            ]
            .astype(
                np.int64
            )
            .to_numpy()
        )


        if set(
            np.unique(
                y_train
            )
        ) != {
            0,
            1,
        }:

            raise RuntimeError(
                f"{config}->{target} fold {fold}: "
                "degenerate training outcome."
            )


        base_scaler = StandardScaler()


        X_base_train = (
            base_scaler
            .fit_transform(
                train[
                    BASE_CONTINUOUS
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )


        X_base_test = (
            base_scaler
            .transform(
                test[
                    BASE_CONTINUOUS
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )


        encoder = make_encoder()


        X_pair_train = (
            encoder
            .fit_transform(
                train[
                    [
                        PAIR_FEATURE
                    ]
                ].astype(str)
            )
        )


        X_pair_test = (
            encoder
            .transform(
                test[
                    [
                        PAIR_FEATURE
                    ]
                ].astype(str)
            )
        )


        if len(
            encoder.categories_[0]
        ) != 21:

            raise RuntimeError(
                f"{config}->{target} fold {fold}: "
                "expected 21 pair categories."
            )


        X_m0_train = np.concatenate(
            [
                X_base_train,
                X_pair_train,
            ],
            axis=1,
        )


        X_m0_test = np.concatenate(
            [
                X_base_test,
                X_pair_test,
            ],
            axis=1,
        )


        qcv_scaler = StandardScaler()

        qcv_train = (
            qcv_scaler
            .fit_transform(
                train[
                    [
                        "qcv"
                    ]
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )

        qcv_test = (
            qcv_scaler
            .transform(
                test[
                    [
                        "qcv"
                    ]
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )


        qgi_scaler = StandardScaler()

        qgi_train = (
            qgi_scaler
            .fit_transform(
                train[
                    [
                        "qgi"
                    ]
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )

        qgi_test = (
            qgi_scaler
            .transform(
                test[
                    [
                        "qgi"
                    ]
                ].to_numpy(
                    dtype=np.float64
                )
            )
        )


        X_mcv_train = np.concatenate(
            [
                X_m0_train,
                qcv_train,
            ],
            axis=1,
        )

        X_mcv_test = np.concatenate(
            [
                X_m0_test,
                qcv_test,
            ],
            axis=1,
        )


        X_mgi_train = np.concatenate(
            [
                X_m0_train,
                qgi_train,
            ],
            axis=1,
        )

        X_mgi_test = np.concatenate(
            [
                X_m0_test,
                qgi_test,
            ],
            axis=1,
        )


        X_mgicv_train = np.concatenate(
            [
                X_m0_train,
                qgi_train,
                qcv_train,
            ],
            axis=1,
        )

        X_mgicv_test = np.concatenate(
            [
                X_m0_test,
                qgi_test,
                qcv_test,
            ],
            axis=1,
        )


        model_m0 = fit_logistic(
            X_m0_train,
            y_train,
        )

        model_mcv = fit_logistic(
            X_mcv_train,
            y_train,
        )

        model_mgi = fit_logistic(
            X_mgi_train,
            y_train,
        )

        model_mgicv = fit_logistic(
            X_mgicv_train,
            y_train,
        )


        test_indices = np.flatnonzero(
            test_mask
        )


        p_m0[
            test_indices
        ] = (
            model_m0
            .predict_proba(
                X_m0_test
            )[
                :,
                1
            ]
        )


        p_mcv[
            test_indices
        ] = (
            model_mcv
            .predict_proba(
                X_mcv_test
            )[
                :,
                1
            ]
        )


        p_mgi[
            test_indices
        ] = (
            model_mgi
            .predict_proba(
                X_mgi_test
            )[
                :,
                1
            ]
        )


        p_mgicv[
            test_indices
        ] = (
            model_mgicv
            .predict_proba(
                X_mgicv_test
            )[
                :,
                1
            ]
        )


    for name, values in [
        (
            "M0",
            p_m0,
        ),
        (
            "MCV",
            p_mcv,
        ),
        (
            "MGI",
            p_mgi,
        ),
        (
            "MGICV",
            p_mgicv,
        ),
    ]:

        if not np.all(
            np.isfinite(
                values
            )
        ):

            raise RuntimeError(
                f"{config}->{target}: "
                f"incomplete {name} OOF predictions."
            )


    # =========================================================================
    # Mandatory old-pipeline positive control.
    # =========================================================================

    old_m0 = (
        frozen_oof[
            "p_error_m0_oof"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    old_mcv = (
        frozen_oof[
            "p_error_mcv_oof"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


    max_m0_diff = float(
        np.max(
            np.abs(
                p_m0
                -
                old_m0
            )
        )
    )


    max_mcv_diff = float(
        np.max(
            np.abs(
                p_mcv
                -
                old_mcv
            )
        )
    )


    print(
        f"{config:22s} -> {target:10s} | "
        f"M0 reproduction={max_m0_diff:.3e} | "
        f"MCV reproduction={max_mcv_diff:.3e}"
    )


    # =========================================================================
    # CURRENT-ENVIRONMENT REFIT DIAGNOSTIC
    #
    # Historical Stage-2C was produced under:
    #
    #   NumPy        1.26.4
    #   scikit-learn 1.1.3
    #
    # Current Step-4b runs under:
    #
    #   NumPy        1.23.5
    #   scikit-learn 1.2.2
    #
    # A preregistered forensic amendment established that frozen Stage-2C
    # coefficients replay through the reconstructed fold-specific design
    # matrices at <=1e-12 in all required cells.
    #
    # Fresh-refit differences are therefore RECORDED but are NOT the formal
    # historical implementation-fidelity gate.
    #
    # The Step-4b scientific comparison itself remains fully matched because
    # M0, MGI, MCV and MGICV are all freshly fitted in this same current
    # environment.
    # =========================================================================

    current_refit_strict_match = bool(
        (
            max_m0_diff
            <=
            REPRO_ATOL
        )
        and
        (
            max_mcv_diff
            <=
            REPRO_ATOL
        )
    )


    if not current_refit_strict_match:

        print(
            f"  NOTE: current-environment refit differs from "
            f"historical Stage-2C above {REPRO_ATOL:.1e}; "
            "recorded as numerical refit diagnostic only."
        )


    return {
        "p_m0":
            p_m0,

        "p_mcv":
            p_mcv,

        "p_mgi":
            p_mgi,

        "p_mgicv":
            p_mgicv,

        "max_m0_diff":
            max_m0_diff,

        "max_mcv_diff":
            max_mcv_diff,

        "current_refit_strict_match":
            current_refit_strict_match,
    }


# =============================================================================
# CELL SUMMARY
# =============================================================================

def endpoint_summary(
    frame: pd.DataFrame,
    predictions: dict,
    endpoint: str,
):

    if endpoint == "all":

        mask = np.ones(
            len(
                frame
            ),
            dtype=bool,
        )

    elif endpoint == "low25":

        mask = (
            frame[
                "low25"
            ]
            .astype(bool)
            .to_numpy()
        )

    else:

        raise ValueError(
            endpoint
        )


    y = (
        frame[
            OUTCOME
        ]
        .to_numpy(
            dtype=np.float64
        )[
            mask
        ]
    )


    values = {
        name:
            predictions[
                name
            ][
                mask
            ]
        for name in [
            "p_m0",
            "p_mcv",
            "p_mgi",
            "p_mgicv",
        ]
    }


    ll = {
        name:
            float(
                binary_logloss_rows(
                    y,
                    p,
                ).mean()
            )
        for name, p
        in values.items()
    }


    brier = {
        name:
            float(
                np.mean(
                    (
                        p
                        -
                        y
                    )
                    ** 2
                )
            )
        for name, p
        in values.items()
    }


    return {
        "endpoint":
            endpoint,

        "n_pair_records":
            int(
                mask.sum()
            ),

        "n_images":
            int(
                frame.loc[
                    mask,
                    "image_id",
                ].nunique()
            ),

        "ll_m0":
            ll[
                "p_m0"
            ],

        "ll_mgi":
            ll[
                "p_mgi"
            ],

        "ll_mcv":
            ll[
                "p_mcv"
            ],

        "ll_mgicv":
            ll[
                "p_mgicv"
            ],

        "delta_ll_gi_given_0":
            (
                ll[
                    "p_mgi"
                ]
                -
                ll[
                    "p_m0"
                ]
            ),

        "delta_ll_cv_given_0":
            (
                ll[
                    "p_mcv"
                ]
                -
                ll[
                    "p_m0"
                ]
            ),

        "delta_ll_cv_given_gi":
            (
                ll[
                    "p_mgicv"
                ]
                -
                ll[
                    "p_mgi"
                ]
            ),

        "delta_ll_gi_given_cv":
            (
                ll[
                    "p_mgicv"
                ]
                -
                ll[
                    "p_mcv"
                ]
            ),

        "brier_m0":
            brier[
                "p_m0"
            ],

        "brier_mgi":
            brier[
                "p_mgi"
            ],

        "brier_mcv":
            brier[
                "p_mcv"
            ],

        "brier_mgicv":
            brier[
                "p_mgicv"
            ],

        "delta_brier_gi_given_0":
            (
                brier[
                    "p_mgi"
                ]
                -
                brier[
                    "p_m0"
                ]
            ),

        "delta_brier_cv_given_0":
            (
                brier[
                    "p_mcv"
                ]
                -
                brier[
                    "p_m0"
                ]
            ),

        "delta_brier_cv_given_gi":
            (
                brier[
                    "p_mgicv"
                ]
                -
                brier[
                    "p_mgi"
                ]
            ),

        "delta_brier_gi_given_cv":
            (
                brier[
                    "p_mgicv"
                ]
                -
                brier[
                    "p_mcv"
                ]
            ),
    }


# =============================================================================
# FORMAL HISTORICAL POSITIVE-CONTROL PREREQUISITE
# =============================================================================

if not REPLAY_POSITIVE_CONTROL.is_file():

    raise FileNotFoundError(
        "Missing formal 15-cell frozen-replay positive control:\n"
        f"{REPLAY_POSITIVE_CONTROL}"
    )


replay_control = pd.read_csv(
    REPLAY_POSITIVE_CONTROL
)


if len(
    replay_control
) != 15:

    raise RuntimeError(
        "Frozen-replay positive-control artifact "
        "does not contain 15 cells."
    )


if not replay_control[
    "positive_control_pass"
].astype(bool).all():

    raise RuntimeError(
        "Frozen-replay positive-control artifact "
        "contains a failed cell."
    )


if (
    replay_control[
        "m0_replay_max_abs_error"
    ].max()
    >
    REPRO_ATOL
):

    raise RuntimeError(
        "Frozen M0 replay exceeds 1e-12."
    )


if (
    replay_control[
        "mcv_replay_max_abs_error"
    ].max()
    >
    REPRO_ATOL
):

    raise RuntimeError(
        "Frozen MCV replay exceeds 1e-12."
    )


print(
    "Formal 15-cell Stage-2C frozen-replay "
    "positive control prerequisite: PASS"
)


# =============================================================================
# MAIN
# =============================================================================

all_image_frames = []

cell_rows = []

reproduction_rows = []

total_pair_rows = 0


for config, specification in (
    CONFIGS.items()
):

    model = specification[
        "model"
    ]

    source = specification[
        "source"
    ]


    for target in specification[
        "targets"
    ]:

        cell_name = (
            f"{config}__{target}"
        )


        print()
        print(
            "=" * 140
        )

        print(
            f"STEP4b CELL: {cell_name}"
        )

        print(
            "=" * 140
        )


        (
            image_frame,
            qgi,
        ) = construct_qgi(
            config=config,
            target=target,
            model=model,
            source=source,
        )


        all_image_frames.append(
            image_frame
        )


        pair_path = (
            PAIR_ROOT
            / (
                f"{cell_name}"
                "_label_grounded_pairs.csv.gz"
            )
        )


        old_oof_path = (
            OLD_OOF_ROOT
            / (
                f"{cell_name}"
                "_oof_predictions.csv.gz"
            )
        )


        register_input(
            pair_path,
            role="stage2b_label_grounded_pairs",
            config=config,
            target=target,
        )

        register_input(
            old_oof_path,
            role="frozen_stage2c_oof",
            config=config,
            target=target,
        )


        frame = pd.read_csv(
            pair_path
        )


        frozen_oof = pd.read_csv(
            old_oof_path
        )


        total_pair_rows += len(
            frame
        )


        if (
            frame[
                "config"
            ].nunique()
            != 1
            or
            str(
                frame[
                    "config"
                ].iloc[0]
            )
            !=
            config
        ):

            raise RuntimeError(
                f"{cell_name}: config identity failure."
            )


        if (
            frame[
                "target"
            ].nunique()
            != 1
            or
            str(
                frame[
                    "target"
                ].iloc[0]
            )
            !=
            target
        ):

            raise RuntimeError(
                f"{cell_name}: target identity failure."
            )


        verify_old_oof_row_identity(
            frame=frame,
            frozen=frozen_oof,
            config=config,
            target=target,
        )


        qcv_identity_error = (
            verify_qcv_matrix_identity(
                frame=frame,
                config=config,
                target=target,
            )
        )


        # Strong image-index / image-id identity check.
        image_lookup = (
            image_frame[
                [
                    "image_index",
                    "image_id",
                ]
            ]
            .set_index(
                "image_index"
            )[
                "image_id"
            ]
        )


        expected_ids = (
            frame[
                "image_index"
            ]
            .map(
                image_lookup
            )
            .astype(str)
            .to_numpy()
        )


        observed_ids = (
            frame[
                "image_id"
            ]
            .astype(str)
            .to_numpy()
        )


        if not np.array_equal(
            expected_ids,
            observed_ids,
        ):

            raise RuntimeError(
                f"{cell_name}: "
                "pair table image_id does not match "
                "qGI image_index mapping."
            )


        predictions = run_oof_models(
            frame=frame,
            qgi=qgi,
            frozen_oof=frozen_oof,
            config=config,
            target=target,
        )


        reproduction_rows.append({
            "config":
                config,

            "target":
                target,

            "qcv_matrix_max_abs_error":
                qcv_identity_error,

            "m0_oof_max_abs_error":
                predictions[
                    "max_m0_diff"
                ],

            "mcv_oof_max_abs_error":
                predictions[
                    "max_mcv_diff"
                ],
            "current_refit_strict_match":
                predictions[
                    "current_refit_strict_match"
                ],
        })


        frame_out = frame.copy()

        frame_out[
            "qgi"
        ] = qgi[
            frame[
                "image_index"
            ].to_numpy(
                dtype=np.int64
            )
        ]


        frame_out[
            "p_error_m0_oof_step4b"
        ] = predictions[
            "p_m0"
        ]

        frame_out[
            "p_error_mgi_oof"
        ] = predictions[
            "p_mgi"
        ]

        frame_out[
            "p_error_mcv_oof_step4b"
        ] = predictions[
            "p_mcv"
        ]

        frame_out[
            "p_error_mgicv_oof"
        ] = predictions[
            "p_mgicv"
        ]


        y = (
            frame[
                OUTCOME
            ]
            .to_numpy(
                dtype=np.float64
            )
        )


        for key, column in [
            (
                "p_m0",
                "logloss_m0_oof_step4b",
            ),
            (
                "p_mgi",
                "logloss_mgi_oof",
            ),
            (
                "p_mcv",
                "logloss_mcv_oof_step4b",
            ),
            (
                "p_mgicv",
                "logloss_mgicv_oof",
            ),
        ]:

            frame_out[
                column
            ] = binary_logloss_rows(
                y,
                predictions[
                    key
                ],
            )


        frame_out[
            "delta_logloss_cv_given_gi"
        ] = (
            frame_out[
                "logloss_mgicv_oof"
            ]
            -
            frame_out[
                "logloss_mgi_oof"
            ]
        )


        frame_out[
            "delta_logloss_gi_given_0"
        ] = (
            frame_out[
                "logloss_mgi_oof"
            ]
            -
            frame_out[
                "logloss_m0_oof_step4b"
            ]
        )


        frame_out[
            "delta_logloss_gi_given_cv"
        ] = (
            frame_out[
                "logloss_mgicv_oof"
            ]
            -
            frame_out[
                "logloss_mcv_oof_step4b"
            ]
        )


        frame_out.to_csv(
            OOF_OUT
            / f"{cell_name}_step4b_oof.csv.gz",
            index=False,
            compression="gzip",
        )


        for endpoint in [
            "all",
            "low25",
        ]:

            summary = endpoint_summary(
                frame=frame,
                predictions=predictions,
                endpoint=endpoint,
            )


            summary.update({
                "config":
                    config,

                "source":
                    str(
                        frame[
                            "source"
                        ].iloc[0]
                    ),

                "target":
                    target,

                "qgi_image_mean":
                    float(
                        np.mean(
                            qgi
                        )
                    ),

                "qgi_image_sd":
                    float(
                        np.std(
                            qgi,
                            ddof=1,
                        )
                    ),

                "qgi_image_fraction_1":
                    float(
                        np.mean(
                            qgi
                            ==
                            1.0
                        )
                    ),

                "qgi_qcv_pair_pearson":
                    float(
                        frame_out[
                            [
                                "qgi",
                                "qcv",
                            ]
                        ]
                        .corr(
                            method="pearson"
                        )
                        .iloc[
                            0,
                            1
                        ]
                    ),

                "qgi_qcv_pair_spearman":
                    float(
                        frame_out[
                            [
                                "qgi",
                                "qcv",
                            ]
                        ]
                        .corr(
                            method="spearman"
                        )
                        .iloc[
                            0,
                            1
                        ]
                    ),
            })


            cell_rows.append(
                summary
            )


# =============================================================================
# FINAL STRUCTURAL CONTRACTS
# =============================================================================

images_all = pd.concat(
    all_image_frames,
    ignore_index=True,
)


if len(
    images_all
) != EXPECTED_IMAGE_ROWS:

    raise RuntimeError(
        "Expected "
        f"{EXPECTED_IMAGE_ROWS} qGI image rows, "
        f"found {len(images_all)}."
    )


if total_pair_rows != EXPECTED_PAIR_ROWS:

    raise RuntimeError(
        "Expected "
        f"{EXPECTED_PAIR_ROWS} pair records, "
        f"found {total_pair_rows}."
    )


cell_summary = pd.DataFrame(
    cell_rows
)


if len(
    cell_summary
) != (
    EXPECTED_CELLS
    *
    2
):

    raise RuntimeError(
        "Expected 30 cell-endpoint rows, "
        f"found {len(cell_summary)}."
    )


reproduction = pd.DataFrame(
    reproduction_rows
)


if len(
    reproduction
) != EXPECTED_CELLS:

    raise RuntimeError(
        "Expected 15 positive-control rows."
    )


# =============================================================================
# EQUAL-DOMAIN CONFIGURATION SUMMARIES
# =============================================================================

effect_columns = [
    "delta_ll_gi_given_0",
    "delta_ll_cv_given_0",
    "delta_ll_cv_given_gi",
    "delta_ll_gi_given_cv",
    "delta_brier_gi_given_0",
    "delta_brier_cv_given_0",
    "delta_brier_cv_given_gi",
    "delta_brier_gi_given_cv",
]


config_rows = []


for (
    config,
    endpoint,
), group in cell_summary.groupby(
    [
        "config",
        "endpoint",
    ],
    sort=True,
):

    if len(
        group
    ) != 3:

        raise RuntimeError(
            f"{config} / {endpoint}: "
            "expected exactly three target domains."
        )


    row = {
        "config":
            config,

        "endpoint":
            endpoint,

        "n_targets":
            3,

        "targets":
            "|".join(
                sorted(
                    group[
                        "target"
                    ].astype(str)
                )
            ),
    }


    for column in effect_columns:

        row[
            column
        ] = float(
            group[
                column
            ].mean()
        )


    config_rows.append(
        row
    )


config_summary = pd.DataFrame(
    config_rows
)


if len(
    config_summary
) != 10:

    raise RuntimeError(
        "Expected 10 config-endpoint rows."
    )


# =============================================================================
# GLOBAL DIRECTION SUMMARY — DESCRIPTIVE ONLY
# =============================================================================

direction_rows = []


for endpoint, group in config_summary.groupby(
    "endpoint",
    sort=True,
):

    direction_rows.append({
        "endpoint":
            endpoint,

        "n_configs":
            5,

        "configs_cv_given_gi_negative":
            int(
                (
                    group[
                        "delta_ll_cv_given_gi"
                    ]
                    <
                    0
                ).sum()
            ),

        "configs_gi_given_0_negative":
            int(
                (
                    group[
                        "delta_ll_gi_given_0"
                    ]
                    <
                    0
                ).sum()
            ),

        "configs_cv_given_0_negative":
            int(
                (
                    group[
                        "delta_ll_cv_given_0"
                    ]
                    <
                    0
                ).sum()
            ),

        "configs_gi_given_cv_negative":
            int(
                (
                    group[
                        "delta_ll_gi_given_cv"
                    ]
                    <
                    0
                ).sum()
            ),
    })


direction_summary = pd.DataFrame(
    direction_rows
)


# =============================================================================
# SAVE
# =============================================================================

images_all.to_csv(
    OUT
    / "STEP4B_QGI_IMAGE79590_V1.csv.gz",
    index=False,
    compression="gzip",
)


cell_summary.to_csv(
    OUT
    / "STEP4B_CELL_ENDPOINT30_V1.csv",
    index=False,
)


config_summary.to_csv(
    OUT
    / "STEP4B_CONFIG_ENDPOINT10_EQUAL_DOMAIN_V1.csv",
    index=False,
)


direction_summary.to_csv(
    OUT
    / "STEP4B_GLOBAL_DIRECTION_SUMMARY_V1.csv",
    index=False,
)


reproduction.to_csv(
    OUT
    / "STEP4B_STAGE2C_POSITIVE_CONTROL15_V1.csv",
    index=False,
)


input_ledger = pd.DataFrame(
    input_rows
).sort_values(
    [
        "config",
        "target",
        "role",
        "condition",
        "path",
    ]
).reset_index(
    drop=True
)


input_ledger.to_csv(
    OUT
    / "STEP4B_INPUT_SHA_LEDGER_V1.csv",
    index=False,
)


provenance = {
    "analysis":
        "Step 4b qCV global-invariance control",

    "scientific_role":
        (
            "Test incremental qCV pair-risk information "
            "conditional on image-level perturbation invariance."
        ),

    "qgi_definition":
        (
            "(blur_top1 + mean16_noise_top1 + "
            "brightness_top1 + jpeg_top1 + "
            "mean16_occlusion_top1) / 5"
        ),

    "qgi_exact_representation":
        "T/80",

    "target_labels_used_in_qgi":
        False,

    "qgi_loaded_image_columns": [
        "image_index",
        "image_id",
        "path",
        "clean_prediction",
    ],

    "risk_models": {
        "M0":
            (
                "standardized absolute_pair_margin, MSP, "
                "entropy, top2_margin + pair-ID one-hot"
            ),

        "MGI":
            "M0 + separately standardized qGI",

        "MCV":
            "M0 + separately standardized qCV",

        "MGICV":
            "M0 + separately standardized qGI + qCV",
    },

    "folds":
        "reuse frozen Stage-2B fold IDs 0..4",

    "positive_control_atol":
        REPRO_ATOL,

    "expected_images":
        EXPECTED_IMAGE_ROWS,

    "actual_images":
        int(
            len(
                images_all
            )
        ),

    "expected_pair_records":
        EXPECTED_PAIR_ROWS,

    "actual_pair_records":
        int(
            total_pair_rows
        ),

    "cells":
        EXPECTED_CELLS,

    "python":
        platform.python_version(),

    "numpy":
        np.__version__,

    "pandas":
        pd.__version__,

    "sklearn":
        sklearn.__version__,
}


with (
    PROV
    / "STEP4B_BUILD_PROVENANCE_V1.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        provenance,
        f,
        indent=2,
    )


# =============================================================================
# PRINT SCIENTIFIC PREVIEW
# =============================================================================

print()
print(
    "=" * 150
)

print(
    "STEP 4b — qCV GLOBAL-INVARIANCE CONTROL"
)

print(
    "=" * 150
)


print()
print(
    "CURRENT-ENVIRONMENT M0/MCV REFIT DIAGNOSTIC"
)

print(
    reproduction[
        [
            "config",
            "target",
            "m0_oof_max_abs_error",
            "mcv_oof_max_abs_error",
        ]
    ].to_string(
        index=False
    )
)


print()
print(
    "CELL-LEVEL TARGET-REFERENCED RISK EFFECTS"
)

print(
    cell_summary[
        [
            "config",
            "target",
            "endpoint",
            "qgi_image_mean",
            "qgi_image_fraction_1",
            "qgi_qcv_pair_spearman",
            "delta_ll_gi_given_0",
            "delta_ll_cv_given_0",
            "delta_ll_cv_given_gi",
            "delta_ll_gi_given_cv",
        ]
    ].to_string(
        index=False
    )
)


print()
print(
    "EQUAL-DOMAIN CONFIGURATION EFFECTS"
)

print(
    config_summary[
        [
            "config",
            "endpoint",
            "delta_ll_gi_given_0",
            "delta_ll_cv_given_0",
            "delta_ll_cv_given_gi",
            "delta_ll_gi_given_cv",
        ]
    ].to_string(
        index=False
    )
)


print()
print(
    "DIRECTION COUNTS — DESCRIPTIVE ONLY"
)

print(
    direction_summary.to_string(
        index=False
    )
)


print()
print(
    "STRUCTURAL CONTRACTS"
)

print(
    f"  qGI image rows : "
    f"{len(images_all)} / {EXPECTED_IMAGE_ROWS}"
)

print(
    f"  pair records   : "
    f"{total_pair_rows} / {EXPECTED_PAIR_ROWS}"
)

print(
    f"  cells          : "
    f"{len(reproduction)} / {EXPECTED_CELLS}"
)

print(
    f"  input files hashed: "
    f"{len(input_ledger)}"
)


print()
print(
    "STEP4B GLOBAL INVARIANCE BUILD: PASS"
)