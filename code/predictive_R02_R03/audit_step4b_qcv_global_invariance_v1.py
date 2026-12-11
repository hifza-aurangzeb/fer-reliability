from __future__ import annotations

import hashlib
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(
    "${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer"
)

PAIR_ROOT = (
    ROOT
    / "results/stage2b_label_grounded"
)

BANK = (
    ROOT
    / "results/stage2_target_qcv"
)

OUT = (
    ROOT
    / "results/step4b_qcv_global_invariance_v1"
)

OOF_ROOT = (
    OUT
    / "oof"
)

QGI_IMAGE = (
    OUT
    / "STEP4B_QGI_IMAGE79590_V1.csv.gz"
)

CELL_SUMMARY = (
    OUT
    / "STEP4B_CELL_ENDPOINT30_V1.csv"
)

CONFIG_SUMMARY = (
    OUT
    / "STEP4B_CONFIG_ENDPOINT10_EQUAL_DOMAIN_V1.csv"
)

DIRECTION_SUMMARY = (
    OUT
    / "STEP4B_GLOBAL_DIRECTION_SUMMARY_V1.csv"
)

INPUT_LEDGER = (
    OUT
    / "STEP4B_INPUT_SHA_LEDGER_V1.csv"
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
N_DRAWS = 16

EPS = 1e-15
ATOL = 1e-12

EXPECTED_IMAGES = 79590
EXPECTED_PAIRS = 477540
EXPECTED_INPUTS = 1110


DET_FAMILIES = {
    "blur": "gaussian_blur_s2",
    "brightness": "brightness_s2",
    "jpeg": "jpeg_s2",
}

STOCH_FAMILIES = {
    "noise": "gaussian_noise_s2",
    "occlusion": "random_occlusion_s2",
}


CONFIGS = {
    "D3FER_AffectNet": {
        "model": "D3FER",
        "source": "affectnet7",
        "targets": ["rafdb", "fer2013", "expw"],
    },
    "FERMam_AffectNet": {
        "model": "FERMam",
        "source": "affectnet7",
        "targets": ["rafdb", "fer2013", "expw"],
    },
    "FERMam_RAF": {
        "model": "FERMam",
        "source": "rafdb",
        "targets": ["affectnet7", "fer2013", "expw"],
    },
    "POSTERPP_AffectNet": {
        "model": "POSTERv2",
        "source": "affectnet7",
        "targets": ["rafdb", "fer2013", "expw"],
    },
    "POSTERPP_RAF": {
        "model": "POSTERv2",
        "source": "rafdb",
        "targets": ["affectnet7", "fer2013", "expw"],
    },
}


# =============================================================================
# HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def assert_close(
    actual,
    expected,
    label,
    atol=ATOL,
):

    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)

    if not np.allclose(
        a,
        b,
        rtol=0.0,
        atol=atol,
        equal_nan=True,
    ):

        diff = np.abs(a - b)

        i = int(np.nanargmax(diff))

        raise RuntimeError(
            f"{label}: mismatch\n"
            f"actual={a[i]:.17g}\n"
            f"expected={b[i]:.17g}\n"
            f"absdiff={diff[i]:.17g}"
        )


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


def fit_logistic(X, y):

    model = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        class_weight=None,
        max_iter=5000,
    )

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        model.fit(X, y)

    bad = [
        str(x.message)
        for x in caught
        if issubclass(
            x.category,
            ConvergenceWarning,
        )
    ]

    if bad:
        raise RuntimeError(
            "Convergence warning: "
            + " | ".join(bad)
        )

    return model


def logloss_rows(y, p):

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
        y * np.log(p)
        +
        (1.0 - y) * np.log(1.0 - p)
    )


# =============================================================================
# VERIFY 1110 INPUT HASHES
# =============================================================================

ledger = pd.read_csv(
    INPUT_LEDGER
)

if len(ledger) != EXPECTED_INPUTS:

    raise RuntimeError(
        f"Input ledger rows "
        f"{len(ledger)} != {EXPECTED_INPUTS}"
    )


for r in ledger.itertuples():

    p = Path(
        r.path
    )

    if not p.is_file():
        raise FileNotFoundError(p)

    actual = sha256_file(p)

    if actual != str(r.sha256):

        raise RuntimeError(
            "Input SHA mismatch:\n"
            f"{p}\n"
            f"saved={r.sha256}\n"
            f"actual={actual}"
        )


print(
    "1110/1110 frozen input SHA256 checks: PASS"
)


# =============================================================================
# LOAD SAVED qGI TABLE
# =============================================================================

saved_qgi = pd.read_csv(
    QGI_IMAGE
)

if len(saved_qgi) != EXPECTED_IMAGES:

    raise RuntimeError(
        f"qGI rows "
        f"{len(saved_qgi)} != {EXPECTED_IMAGES}"
    )


if saved_qgi.duplicated(
    [
        "config",
        "target",
        "image_index",
    ]
).any():

    raise RuntimeError(
        "Duplicate qGI image keys."
    )


# =============================================================================
# INDEPENDENT qGI RECONSTRUCTION
# =============================================================================

qgi_lookup = {}

image_total = 0


for config, spec in CONFIGS.items():

    model = spec["model"]
    source = spec["source"]

    for target in spec["targets"]:

        cell = (
            f"{config}__{target}"
        )

        image_path = (
            PAIR_ROOT
            / f"{cell}_image_records.csv.gz"
        )

        images = pd.read_csv(
            image_path,
            usecols=[
                "image_index",
                "image_id",
                "path",
                "clean_prediction",
            ],
        )

        n = len(images)

        image_total += n

        if not np.array_equal(
            images[
                "image_index"
            ].to_numpy(
                dtype=np.int64
            ),
            np.arange(
                n,
                dtype=np.int64,
            ),
        ):

            raise RuntimeError(
                f"{cell}: image_index mismatch."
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


        def persistence(
            directory: Path,
        ):

            metrics = pd.read_csv(
                directory
                / "sample_metrics.csv",
                usecols=[
                    "path",
                ],
            )

            paths = (
                metrics[
                    "path"
                ]
                .astype(str)
                .tolist()
            )

            if paths != clean_paths:

                raise RuntimeError(
                    f"{cell}: path-order mismatch:\n"
                    f"{directory}"
                )


            logits = np.load(
                directory
                / "logits.npy",
                mmap_mode="r",
            )

            if logits.shape != (
                n,
                7,
            ):

                raise RuntimeError(
                    f"{cell}: logits shape mismatch "
                    f"{directory}: {logits.shape}"
                )


            if not np.isfinite(
                logits
            ).all():

                raise RuntimeError(
                    f"{cell}: non-finite logits:\n"
                    f"{directory}"
                )


            return (
                np.argmax(
                    logits,
                    axis=1,
                )
                ==
                clean_prediction
            ).astype(
                np.float64
            )


        det = {}

        for short, family in (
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

            det[
                short
            ] = persistence(
                directory
            )


        stoch = {
            name:
                np.zeros(
                    n,
                    dtype=np.float64,
                )
            for name
            in STOCH_FAMILIES
        }


        for draw in range(
            N_DRAWS
        ):

            for short, family in (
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

                stoch[
                    short
                ] += persistence(
                    directory
                )


        noise = (
            stoch[
                "noise"
            ]
            /
            N_DRAWS
        )

        occ = (
            stoch[
                "occlusion"
            ]
            /
            N_DRAWS
        )


        qgi = (
            det[
                "blur"
            ]
            +
            noise
            +
            det[
                "brightness"
            ]
            +
            det[
                "jpeg"
            ]
            +
            occ
        ) / 5.0


        tick_error = float(
            np.max(
                np.abs(
                    qgi * 80.0
                    -
                    np.round(
                        qgi * 80.0
                    )
                )
            )
        )

        if tick_error > 1e-8:

            raise RuntimeError(
                f"{cell}: qGI not T/80."
            )


        saved = (
            saved_qgi.loc[
                (
                    saved_qgi[
                        "config"
                    ]
                    ==
                    config
                )
                &
                (
                    saved_qgi[
                        "target"
                    ]
                    ==
                    target
                )
            ]
            .sort_values(
                "image_index"
            )
            .reset_index(
                drop=True
            )
        )


        if len(saved) != n:

            raise RuntimeError(
                f"{cell}: saved qGI N mismatch."
            )


        if not np.array_equal(
            saved[
                "image_id"
            ]
            .astype(str)
            .to_numpy(),
            images[
                "image_id"
            ]
            .astype(str)
            .to_numpy(),
        ):

            raise RuntimeError(
                f"{cell}: qGI image_id mismatch."
            )


        assert_close(
            saved[
                "qgi"
            ],
            qgi,
            f"{cell}:qGI",
        )


        assert_close(
            saved[
                "qgi_blur"
            ],
            det[
                "blur"
            ],
            f"{cell}:qGI blur",
        )


        assert_close(
            saved[
                "qgi_noise_mean16"
            ],
            noise,
            f"{cell}:qGI noise",
        )


        assert_close(
            saved[
                "qgi_brightness"
            ],
            det[
                "brightness"
            ],
            f"{cell}:qGI brightness",
        )


        assert_close(
            saved[
                "qgi_jpeg"
            ],
            det[
                "jpeg"
            ],
            f"{cell}:qGI jpeg",
        )


        assert_close(
            saved[
                "qgi_occlusion_mean16"
            ],
            occ,
            f"{cell}:qGI occlusion",
        )


        qgi_lookup[
            (
                config,
                target,
            )
        ] = qgi


if image_total != EXPECTED_IMAGES:

    raise RuntimeError(
        f"Reconstructed qGI images "
        f"{image_total} != {EXPECTED_IMAGES}"
    )


print(
    "79590/79590 qGI values independently "
    "reconstructed from raw intervention logits: PASS"
)

print(
    "qGI exact T/80 representation: PASS"
)


# =============================================================================
# INDEPENDENT OOF RECOMPUTATION
# =============================================================================

cell_rows = []

total_pair_rows = 0

max_probability_error = {
    "m0": 0.0,
    "mgi": 0.0,
    "mcv": 0.0,
    "mgicv": 0.0,
}


for config, spec in CONFIGS.items():

    for target in spec[
        "targets"
    ]:

        cell = (
            f"{config}__{target}"
        )

        frame = pd.read_csv(
            PAIR_ROOT
            / (
                f"{cell}"
                "_label_grounded_pairs.csv.gz"
            )
        )

        saved = pd.read_csv(
            OOF_ROOT
            / (
                f"{cell}"
                "_step4b_oof.csv.gz"
            )
        )


        if len(frame) != len(saved):

            raise RuntimeError(
                f"{cell}: OOF row-count mismatch."
            )


        total_pair_rows += len(frame)


        identity = [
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


        for col in identity:

            if not np.array_equal(
                frame[
                    col
                ]
                .astype(str)
                .to_numpy(),

                saved[
                    col
                ]
                .astype(str)
                .to_numpy(),
            ):

                raise RuntimeError(
                    f"{cell}: identity mismatch "
                    f"for {col}."
                )


        qgi = qgi_lookup[
            (
                config,
                target,
            )
        ]


        frame = frame.copy()

        frame[
            "qgi"
        ] = qgi[
            frame[
                "image_index"
            ].to_numpy(
                dtype=np.int64
            )
        ]


        assert_close(
            saved[
                "qgi"
            ],
            frame[
                "qgi"
            ],
            f"{cell}:pair qGI",
        )


        n = len(frame)

        p0 = np.full(
            n,
            np.nan,
            dtype=np.float64,
        )

        pgi = np.full(
            n,
            np.nan,
            dtype=np.float64,
        )

        pcv = np.full(
            n,
            np.nan,
            dtype=np.float64,
        )

        pgicv = np.full(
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

            train = frame.loc[
                ~test_mask
            ].copy()

            test = frame.loc[
                test_mask
            ].copy()

            y_train = (
                train[
                    OUTCOME
                ]
                .to_numpy(
                    dtype=np.int64
                )
            )


            base_scaler = StandardScaler()

            Xb_train = (
                base_scaler
                .fit_transform(
                    train[
                        BASE_CONTINUOUS
                    ].to_numpy(
                        dtype=np.float64
                    )
                )
            )

            Xb_test = (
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

            Xp_train = (
                encoder
                .fit_transform(
                    train[
                        [
                            PAIR_FEATURE
                        ]
                    ].astype(str)
                )
            )

            Xp_test = (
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
                encoder.categories_[
                    0
                ]
            ) != 21:

                raise RuntimeError(
                    f"{cell} fold {fold}: "
                    "pair categories != 21."
                )


            Xm0_train = np.concatenate(
                [
                    Xb_train,
                    Xp_train,
                ],
                axis=1,
            )

            Xm0_test = np.concatenate(
                [
                    Xb_test,
                    Xp_test,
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


            Xmcv_train = np.concatenate(
                [
                    Xm0_train,
                    qcv_train,
                ],
                axis=1,
            )

            Xmcv_test = np.concatenate(
                [
                    Xm0_test,
                    qcv_test,
                ],
                axis=1,
            )


            Xmgi_train = np.concatenate(
                [
                    Xm0_train,
                    qgi_train,
                ],
                axis=1,
            )

            Xmgi_test = np.concatenate(
                [
                    Xm0_test,
                    qgi_test,
                ],
                axis=1,
            )


            Xmgicv_train = np.concatenate(
                [
                    Xm0_train,
                    qgi_train,
                    qcv_train,
                ],
                axis=1,
            )

            Xmgicv_test = np.concatenate(
                [
                    Xm0_test,
                    qgi_test,
                    qcv_test,
                ],
                axis=1,
            )


            models = {
                "m0":
                    fit_logistic(
                        Xm0_train,
                        y_train,
                    ),

                "mgi":
                    fit_logistic(
                        Xmgi_train,
                        y_train,
                    ),

                "mcv":
                    fit_logistic(
                        Xmcv_train,
                        y_train,
                    ),

                "mgicv":
                    fit_logistic(
                        Xmgicv_train,
                        y_train,
                    ),
            }


            test_idx = np.flatnonzero(
                test_mask
            )

            p0[
                test_idx
            ] = models[
                "m0"
            ].predict_proba(
                Xm0_test
            )[
                :,
                1
            ]

            pgi[
                test_idx
            ] = models[
                "mgi"
            ].predict_proba(
                Xmgi_test
            )[
                :,
                1
            ]

            pcv[
                test_idx
            ] = models[
                "mcv"
            ].predict_proba(
                Xmcv_test
            )[
                :,
                1
            ]

            pgicv[
                test_idx
            ] = models[
                "mgicv"
            ].predict_proba(
                Xmgicv_test
            )[
                :,
                1
            ]


        for name, values in [
            (
                "m0",
                p0,
            ),
            (
                "mgi",
                pgi,
            ),
            (
                "mcv",
                pcv,
            ),
            (
                "mgicv",
                pgicv,
            ),
        ]:

            if not np.isfinite(
                values
            ).all():

                raise RuntimeError(
                    f"{cell}: incomplete {name}."
                )


        saved_columns = {
            "m0":
                "p_error_m0_oof_step4b",

            "mgi":
                "p_error_mgi_oof",

            "mcv":
                "p_error_mcv_oof_step4b",

            "mgicv":
                "p_error_mgicv_oof",
        }


        current = {
            "m0": p0,
            "mgi": pgi,
            "mcv": pcv,
            "mgicv": pgicv,
        }


        for name in current:

            saved_p = saved[
                saved_columns[
                    name
                ]
            ].to_numpy(
                dtype=np.float64
            )

            err = float(
                np.max(
                    np.abs(
                        current[
                            name
                        ]
                        -
                        saved_p
                    )
                )
            )

            max_probability_error[
                name
            ] = max(
                max_probability_error[
                    name
                ],
                err,
            )

            if err > ATOL:

                raise RuntimeError(
                    f"{cell}: {name} OOF "
                    f"max error {err:.17g} "
                    f"> {ATOL}"
                )


        # ---------------------------------------------------------------------
        # Endpoint recomputation
        # ---------------------------------------------------------------------

        for endpoint in [
            "all",
            "low25",
        ]:

            if endpoint == "all":

                mask = np.ones(
                    n,
                    dtype=bool,
                )

            else:

                mask = (
                    frame[
                        "low25"
                    ]
                    .astype(bool)
                    .to_numpy()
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


            ll0 = float(
                logloss_rows(
                    y,
                    p0[
                        mask
                    ],
                ).mean()
            )

            llgi = float(
                logloss_rows(
                    y,
                    pgi[
                        mask
                    ],
                ).mean()
            )

            llcv = float(
                logloss_rows(
                    y,
                    pcv[
                        mask
                    ],
                ).mean()
            )

            llgicv = float(
                logloss_rows(
                    y,
                    pgicv[
                        mask
                    ],
                ).mean()
            )


            qgi_pair = frame[
                "qgi"
            ]

            qcv_pair = frame[
                "qcv"
            ]


            cell_rows.append({
                "config":
                    config,

                "target":
                    target,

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
                            qgi == 1.0
                        )
                    ),

                "qgi_qcv_pair_pearson":
                    float(
                        pd.DataFrame({
                            "qgi":
                                qgi_pair,

                            "qcv":
                                qcv_pair,
                        })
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
                        pd.DataFrame({
                            "qgi":
                                qgi_pair,

                            "qcv":
                                qcv_pair,
                        })
                        .corr(
                            method="spearman"
                        )
                        .iloc[
                            0,
                            1
                        ]
                    ),

                "ll_m0":
                    ll0,

                "ll_mgi":
                    llgi,

                "ll_mcv":
                    llcv,

                "ll_mgicv":
                    llgicv,

                "delta_ll_gi_given_0":
                    llgi - ll0,

                "delta_ll_cv_given_0":
                    llcv - ll0,

                "delta_ll_cv_given_gi":
                    llgicv - llgi,

                "delta_ll_gi_given_cv":
                    llgicv - llcv,
            })


if total_pair_rows != EXPECTED_PAIRS:

    raise RuntimeError(
        f"Pair rows "
        f"{total_pair_rows} != {EXPECTED_PAIRS}"
    )


print(
    "477540/477540 Step4b OOF rows independently refit: PASS"
)

print(
    "Maximum same-environment OOF reproduction errors:"
)

for name, value in max_probability_error.items():

    print(
        f"  {name:6s}: {value:.3e}"
    )


# =============================================================================
# CELL SUMMARY CHECK
# =============================================================================

calc_cell = pd.DataFrame(
    cell_rows
)

saved_cell = pd.read_csv(
    CELL_SUMMARY
)


if len(calc_cell) != 30:
    raise RuntimeError(
        "Calculated cell summary != 30."
    )

if len(saved_cell) != 30:
    raise RuntimeError(
        "Saved cell summary != 30."
    )


keys = [
    "config",
    "target",
    "endpoint",
]


m = saved_cell.merge(
    calc_cell,
    on=keys,
    how="outer",
    suffixes=(
        "_saved",
        "_calc",
    ),
    indicator=True,
)


if not (
    m[
        "_merge"
    ]
    ==
    "both"
).all():

    raise RuntimeError(
        "Cell-summary key mismatch."
    )


cell_numeric = [
    "n_pair_records",
    "n_images",

    "qgi_image_mean",
    "qgi_image_sd",
    "qgi_image_fraction_1",

    "qgi_qcv_pair_pearson",
    "qgi_qcv_pair_spearman",

    "ll_m0",
    "ll_mgi",
    "ll_mcv",
    "ll_mgicv",

    "delta_ll_gi_given_0",
    "delta_ll_cv_given_0",
    "delta_ll_cv_given_gi",
    "delta_ll_gi_given_cv",
]


for col in cell_numeric:

    assert_close(
        m[
            f"{col}_saved"
        ],
        m[
            f"{col}_calc"
        ],
        f"CELL30:{col}",
    )


print(
    "30/30 independently recomputed cell-endpoint summaries: PASS"
)


# =============================================================================
# CONFIG EQUAL-DOMAIN CHECK
# =============================================================================

effect_cols = [
    "delta_ll_gi_given_0",
    "delta_ll_cv_given_0",
    "delta_ll_cv_given_gi",
    "delta_ll_gi_given_cv",
]


config_rows = []


for (
    config,
    endpoint,
), group in calc_cell.groupby(
    [
        "config",
        "endpoint",
    ],
    sort=True,
):

    if len(group) != 3:

        raise RuntimeError(
            f"{config}/{endpoint}: "
            "target count != 3"
        )


    row = {
        "config":
            config,

        "endpoint":
            endpoint,
    }


    for col in effect_cols:

        row[
            col
        ] = float(
            group[
                col
            ].mean()
        )


    config_rows.append(
        row
    )


calc_config = pd.DataFrame(
    config_rows
)

saved_config = pd.read_csv(
    CONFIG_SUMMARY
)


mc = saved_config.merge(
    calc_config,
    on=[
        "config",
        "endpoint",
    ],
    how="outer",
    suffixes=(
        "_saved",
        "_calc",
    ),
    indicator=True,
)


if not (
    mc[
        "_merge"
    ]
    ==
    "both"
).all():

    raise RuntimeError(
        "Config-summary key mismatch."
    )


for col in effect_cols:

    assert_close(
        mc[
            f"{col}_saved"
        ],
        mc[
            f"{col}_calc"
        ],
        f"CONFIG10:{col}",
    )


print(
    "10/10 equal-domain configuration effects: PASS"
)


# =============================================================================
# GLOBAL DIRECTION CHECK
# =============================================================================

calc_direction = []


for endpoint, g in calc_config.groupby(
    "endpoint",
    sort=True,
):

    calc_direction.append({
        "endpoint":
            endpoint,

        "n_configs":
            5,

        "configs_cv_given_gi_negative":
            int(
                (
                    g[
                        "delta_ll_cv_given_gi"
                    ]
                    < 0
                ).sum()
            ),

        "configs_gi_given_0_negative":
            int(
                (
                    g[
                        "delta_ll_gi_given_0"
                    ]
                    < 0
                ).sum()
            ),

        "configs_cv_given_0_negative":
            int(
                (
                    g[
                        "delta_ll_cv_given_0"
                    ]
                    < 0
                ).sum()
            ),

        "configs_gi_given_cv_negative":
            int(
                (
                    g[
                        "delta_ll_gi_given_cv"
                    ]
                    < 0
                ).sum()
            ),
    })


calc_direction = pd.DataFrame(
    calc_direction
)

saved_direction = pd.read_csv(
    DIRECTION_SUMMARY
)


md = saved_direction.merge(
    calc_direction,
    on="endpoint",
    how="outer",
    suffixes=(
        "_saved",
        "_calc",
    ),
    indicator=True,
)


if not (
    md[
        "_merge"
    ]
    ==
    "both"
).all():

    raise RuntimeError(
        "Direction-summary key mismatch."
    )


for col in [
    "n_configs",
    "configs_cv_given_gi_negative",
    "configs_gi_given_0_negative",
    "configs_cv_given_0_negative",
    "configs_gi_given_cv_negative",
]:

    assert_close(
        md[
            f"{col}_saved"
        ],
        md[
            f"{col}_calc"
        ],
        f"DIRECTION:{col}",
    )


# Exact pre-inference direction contract.

for endpoint in [
    "all",
    "low25",
]:

    row = calc_direction.loc[
        calc_direction[
            "endpoint"
        ]
        ==
        endpoint
    ].iloc[
        0
    ]

    if int(
        row[
            "configs_cv_given_gi_negative"
        ]
    ) != 5:

        raise RuntimeError(
            f"{endpoint}: expected "
            "5/5 CV|GI negative."
        )


print(
    "Global Step4b direction summary: PASS"
)

print(
    "5/5 configuration-level "
    "delta_LL_CV_given_GI < 0 on ALL: PASS"
)

print(
    "5/5 configuration-level "
    "delta_LL_CV_given_GI < 0 on LOW25: PASS"
)


print()
print(
    "=" * 120
)

print(
    "STEP4B qCV GLOBAL-INVARIANCE INDEPENDENT AUDIT: PASS"
)

print(
    "=" * 120
)