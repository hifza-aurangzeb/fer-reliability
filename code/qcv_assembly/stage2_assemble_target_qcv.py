from __future__ import annotations

import hashlib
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

BANK = (
    DAY6
    / "results"
    / "stage2_target_qcv"
)

OUT = (
    DAY6
    / "results"
    / "stage2_target_qcv_assembled"
)

MANIFEST_PATH = (
    DAY6
    / "stage1_config_manifest.json"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# FROZEN DEFINITIONS
# =============================================================================

CLASS_NAMES = [
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
]


PAIRS = list(
    combinations(
        range(7),
        2,
    )
)

assert len(PAIRS) == 21


CELLS = [
    (
        "D3FER_AffectNet",
        "D3FER",
        "affectnet7",
        "rafdb",
    ),
    (
        "D3FER_AffectNet",
        "D3FER",
        "affectnet7",
        "fer2013",
    ),
    (
        "D3FER_AffectNet",
        "D3FER",
        "affectnet7",
        "expw",
    ),

    (
        "FERMam_AffectNet",
        "FERMam",
        "affectnet7",
        "rafdb",
    ),
    (
        "FERMam_AffectNet",
        "FERMam",
        "affectnet7",
        "fer2013",
    ),
    (
        "FERMam_AffectNet",
        "FERMam",
        "affectnet7",
        "expw",
    ),

    (
        "FERMam_RAF",
        "FERMam",
        "rafdb",
        "affectnet7",
    ),
    (
        "FERMam_RAF",
        "FERMam",
        "rafdb",
        "fer2013",
    ),
    (
        "FERMam_RAF",
        "FERMam",
        "rafdb",
        "expw",
    ),

    (
        "POSTERPP_AffectNet",
        "POSTERv2",
        "affectnet7",
        "rafdb",
    ),
    (
        "POSTERPP_AffectNet",
        "POSTERv2",
        "affectnet7",
        "fer2013",
    ),
    (
        "POSTERPP_AffectNet",
        "POSTERv2",
        "affectnet7",
        "expw",
    ),

    (
        "POSTERPP_RAF",
        "POSTERv2",
        "rafdb",
        "affectnet7",
    ),
    (
        "POSTERPP_RAF",
        "POSTERv2",
        "rafdb",
        "fer2013",
    ),
    (
        "POSTERPP_RAF",
        "POSTERv2",
        "rafdb",
        "expw",
    ),
]


EXPECTED_N = {
    "affectnet7": 3493,
    "rafdb": 3068,
    "fer2013": 3589,
    "expw": 9091,
}


DET_FAMILIES = {
    "blur": "gaussian_blur_s2",
    "brightness": "brightness_s2",
    "jpeg": "jpeg_s2",
}


STOCH_FAMILIES = {
    "noise": "gaussian_noise_s2",
    "occlusion": "random_occlusion_s2",
}


N_DRAWS = 16

SEED_NAMESPACE = (
    "FER2026_CV_STAGE1_V1"
)


# =============================================================================
# HELPERS
# =============================================================================

def stable_image_id(
    path: str,
) -> str:

    return hashlib.sha256(
        path.encode(
            "utf-8"
        )
    ).hexdigest()[:24]


def load_metadata(
    path: Path,
):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def validate_condition(
    *,
    directory: Path,
    clean_paths,
    clean_labels,
    expected_n,
    source,
    target,
    frozen_checkpoint,
    family_mode,
    draw=None,
):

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


    for path in [
        logits_path,
        metrics_path,
        metadata_path,
    ]:

        if not path.is_file():
            raise FileNotFoundError(
                path
            )


    if (
        directory
        / "embeddings.npy"
    ).exists():

        raise RuntimeError(
            "Formal bank still contains "
            f"embedding artifact: {directory}"
        )


    logits = np.load(
        logits_path,
        allow_pickle=False,
    ).astype(
        np.float64,
        copy=False,
    )


    if logits.shape != (
        expected_n,
        7,
    ):
        raise RuntimeError(
            f"{directory}: "
            f"unexpected logits shape "
            f"{logits.shape}"
        )


    metrics = pd.read_csv(
        metrics_path,
        usecols=[
            "path",
            "label",
        ],
    )


    if len(metrics) != expected_n:

        raise RuntimeError(
            f"{directory}: "
            "sample_metrics length mismatch."
        )


    paths = (
        metrics[
            "path"
        ]
        .astype(str)
        .tolist()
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


    if paths != clean_paths:

        raise RuntimeError(
            f"{directory}: path/order "
            "alignment failure."
        )


    # Labels are used ONLY as an integrity check.
    # They are never used in the qCV calculation.
    if not np.array_equal(
        labels,
        clean_labels,
    ):

        raise RuntimeError(
            f"{directory}: label "
            "alignment failure."
        )


    metadata = load_metadata(
        metadata_path
    )


    actual_checkpoint = str(
        Path(
            metadata[
                "checkpoint"
            ]
        ).resolve()
    )


    checks = {
        "train_domain": (
            metadata.get(
                "train_domain"
            )
            == source
        ),

        "eval_domain": (
            metadata.get(
                "eval_domain"
            )
            == target
        ),

        "stage2_target_qcv": (
            metadata.get(
                "stage2_target_qcv"
            )
            is True
        ),

        "labels_not_used": (
            metadata.get(
                "stage2_target_labels_used_in_qcv"
            )
            is False
        ),

        "family_mode": (
            metadata.get(
                "stage2_family_mode"
            )
            == family_mode
        ),

        "checkpoint": (
            actual_checkpoint
            == frozen_checkpoint
        ),
    }


    if family_mode == "stochastic":

        checks[
            "draw_index"
        ] = (
            int(
                metadata.get(
                    "stage1_draw_index",
                    -1,
                )
            )
            == int(
                draw
            )
        )

        checks[
            "seed_namespace"
        ] = (
            metadata.get(
                "stage1_seed_namespace"
            )
            == SEED_NAMESPACE
        )


    failed = [
        key
        for key, value
        in checks.items()
        if not value
    ]


    if failed:

        raise RuntimeError(
            f"{directory}: "
            f"metadata integrity failure "
            f"{failed}"
        )


    return logits


def preservation_matrix(
    clean_logits,
    perturbed_logits,
):

    n = clean_logits.shape[0]

    out = np.empty(
        (
            n,
            len(PAIRS),
        ),
        dtype=np.float32,
    )


    for pair_index, (
        a,
        b,
    ) in enumerate(
        PAIRS
    ):

        clean_margin = (
            clean_logits[
                :,
                a
            ]
            -
            clean_logits[
                :,
                b
            ]
        )

        perturbed_margin = (
            perturbed_logits[
                :,
                a
            ]
            -
            perturbed_logits[
                :,
                b
            ]
        )


        out[
            :,
            pair_index
        ] = (
            (
                clean_margin
                * perturbed_margin
            )
            > 0.0
        ).astype(
            np.float32
        )


    return out


# =============================================================================
# LOAD FROZEN MANIFEST
# =============================================================================

manifest = load_metadata(
    MANIFEST_PATH
)[
    "configurations"
]


# =============================================================================
# PAIR INDEX
# =============================================================================

pair_index_rows = []


for pair_index, (
    a,
    b,
) in enumerate(
    PAIRS
):

    pair_index_rows.append({
        "pair_index": pair_index,
        "class_a": a,
        "class_b": b,
        "class_a_name":
            CLASS_NAMES[a],
        "class_b_name":
            CLASS_NAMES[b],
        "pair_id":
            f"{a}_{b}",
        "pair_name":
            (
                f"{CLASS_NAMES[a]}"
                f"__"
                f"{CLASS_NAMES[b]}"
            ),
    })


pd.DataFrame(
    pair_index_rows
).to_csv(
    OUT
    / "pair_index.csv",
    index=False,
)


# =============================================================================
# ASSEMBLE EACH CELL
# =============================================================================

summary_rows = []


for (
    config,
    model,
    source,
    target,
) in CELLS:

    print()
    print(
        "=" * 120
    )

    print(
        f"{config} -> {target}"
    )

    print(
        "=" * 120
    )


    expected_n = EXPECTED_N[
        target
    ]


    frozen_checkpoint = str(
        Path(
            manifest[
                config
            ][
                "checkpoint"
            ]
        ).resolve()
    )


    clean_dir = (
        DAY4
        / model
        / f"train_{source}"
        / f"eval_{target}"
    )


    clean_logits = np.load(
        clean_dir
        / "logits.npy",
        allow_pickle=False,
    ).astype(
        np.float64,
        copy=False,
    )


    clean_metrics = pd.read_csv(
        clean_dir
        / "sample_metrics.csv"
    )


    if clean_logits.shape != (
        expected_n,
        7,
    ):

        raise RuntimeError(
            f"{config}->{target}: "
            "clean logits shape failure."
        )


    if len(
        clean_metrics
    ) != expected_n:

        raise RuntimeError(
            f"{config}->{target}: "
            "clean metrics length failure."
        )


    clean_paths = (
        clean_metrics[
            "path"
        ]
        .astype(str)
        .tolist()
    )


    clean_labels = (
        clean_metrics[
            "label"
        ]
        .astype(
            np.int64
        )
        .to_numpy()
    )


    if len(
        set(
            clean_paths
        )
    ) != expected_n:

        raise RuntimeError(
            f"{config}->{target}: "
            "duplicate clean paths."
        )


    # -------------------------------------------------------------------------
    # Clean pair margins — label-free.
    # -------------------------------------------------------------------------

    clean_pair_margin = np.empty(
        (
            expected_n,
            len(PAIRS),
        ),
        dtype=np.float32,
    )


    clean_tie = np.zeros(
        (
            expected_n,
            len(PAIRS),
        ),
        dtype=bool,
    )


    for pair_index, (
        a,
        b,
    ) in enumerate(
        PAIRS
    ):

        margin = (
            clean_logits[
                :,
                a
            ]
            -
            clean_logits[
                :,
                b
            ]
        )


        clean_pair_margin[
            :,
            pair_index
        ] = margin.astype(
            np.float32
        )


        clean_tie[
            :,
            pair_index
        ] = (
            margin == 0.0
        )


    # -------------------------------------------------------------------------
    # Deterministic families.
    # -------------------------------------------------------------------------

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


        logits = validate_condition(
            directory=directory,
            clean_paths=clean_paths,
            clean_labels=clean_labels,
            expected_n=expected_n,
            source=source,
            target=target,
            frozen_checkpoint=
                frozen_checkpoint,
            family_mode=
                "deterministic",
        )


        deterministic[
            short_name
        ] = preservation_matrix(
            clean_logits,
            logits,
        )


    # -------------------------------------------------------------------------
    # Stochastic families — average 16 draws within FAMILY.
    # -------------------------------------------------------------------------

    stochastic_sums = {
        short_name: np.zeros(
            (
                expected_n,
                len(PAIRS),
            ),
            dtype=np.float32,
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


            logits = validate_condition(
                directory=directory,
                clean_paths=clean_paths,
                clean_labels=clean_labels,
                expected_n=expected_n,
                source=source,
                target=target,
                frozen_checkpoint=
                    frozen_checkpoint,
                family_mode=
                    "stochastic",
                draw=draw,
            )


            stochastic_sums[
                short_name
            ] += preservation_matrix(
                clean_logits,
                logits,
            )


    noise = (
        stochastic_sums[
            "noise"
        ]
        / float(
            N_DRAWS
        )
    )


    occlusion = (
        stochastic_sums[
            "occlusion"
        ]
        / float(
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


    # -------------------------------------------------------------------------
    # EXACT FROZEN qCV:
    # equal FAMILY weights.
    # -------------------------------------------------------------------------

    qcv = (
        blur
        + noise
        + brightness
        + jpeg
        + occlusion
    ) / 5.0


    if (
        np.nanmin(
            qcv
        )
        < -1e-8
        or
        np.nanmax(
            qcv
        )
        > 1.0 + 1e-8
    ):

        raise RuntimeError(
            f"{config}->{target}: "
            "qCV outside [0,1]."
        )


    # Exact clean ties cannot define a sign anchor.
    qcv = qcv.astype(
        np.float32
    )

    qcv[
        clean_tie
    ] = np.nan


    # -------------------------------------------------------------------------
    # Save compact matrix package.
    # NO TARGET LABELS SAVED.
    # -------------------------------------------------------------------------

    cell_name = (
        f"{config}__{target}"
    )


    np.savez_compressed(
        OUT
        / f"{cell_name}_qcv.npz",

        clean_pair_margin=
            clean_pair_margin,

        clean_tie=
            clean_tie,

        q_blur=
            blur,

        q_noise_mean16=
            noise,

        q_brightness=
            brightness,

        q_jpeg=
            jpeg,

        q_occlusion_mean16=
            occlusion,

        qcv=
            qcv,
    )


    # -------------------------------------------------------------------------
    # Save label-free long pair table.
    # -------------------------------------------------------------------------

    image_ids = [
        stable_image_id(
            path
        )
        for path in clean_paths
    ]


    pieces = []


    for pair_index, (
        a,
        b,
    ) in enumerate(
        PAIRS
    ):

        pieces.append(
            pd.DataFrame({
                "config":
                    config,

                "source":
                    source,

                "target":
                    target,

                "image_index":
                    np.arange(
                        expected_n,
                        dtype=np.int64,
                    ),

                "image_id":
                    image_ids,

                "path":
                    clean_paths,

                "pair_index":
                    pair_index,

                "class_a":
                    a,

                "class_b":
                    b,

                "pair_id":
                    f"{a}_{b}",

                "pair_name":
                    (
                        f"{CLASS_NAMES[a]}"
                        f"__"
                        f"{CLASS_NAMES[b]}"
                    ),

                "clean_pair_margin":
                    clean_pair_margin[
                        :,
                        pair_index
                    ],

                "clean_tie":
                    clean_tie[
                        :,
                        pair_index
                    ],

                "q_blur":
                    blur[
                        :,
                        pair_index
                    ],

                "q_noise_mean16":
                    noise[
                        :,
                        pair_index
                    ],

                "q_brightness":
                    brightness[
                        :,
                        pair_index
                    ],

                "q_jpeg":
                    jpeg[
                        :,
                        pair_index
                    ],

                "q_occlusion_mean16":
                    occlusion[
                        :,
                        pair_index
                    ],

                "qcv":
                    qcv[
                        :,
                        pair_index
                    ],
            })
        )


    long_frame = pd.concat(
        pieces,
        ignore_index=True,
    )


    # Explicit leakage firewall.
    forbidden_columns = {
        "label",
        "true_class",
        "correct",
        "pair_correct",
        "error",
        "target_label",
    }


    if (
        forbidden_columns
        & set(
            long_frame.columns
        )
    ):

        raise RuntimeError(
            "Target outcome leaked into "
            "label-free qCV table."
        )


    long_path = (
        OUT
        / (
            f"{cell_name}"
            "_pair_records_label_free.csv.gz"
        )
    )


    long_frame.to_csv(
        long_path,
        index=False,
        compression="gzip",
    )


    tie_count = int(
        clean_tie.sum()
    )


    finite_q = qcv[
        np.isfinite(
            qcv
        )
    ]


    summary = {
        "config":
            config,

        "source":
            source,

        "target":
            target,

        "images":
            expected_n,

        "planned_pair_records":
            int(
                expected_n
                * 21
            ),

        "clean_ties":
            tie_count,

        "finite_qcv_records":
            int(
                finite_q.size
            ),

        "qcv_mean":
            float(
                finite_q.mean()
            ),

        "qcv_sd":
            float(
                finite_q.std(
                    ddof=1
                )
            ),

        "qcv_fraction_1":
            float(
                np.mean(
                    np.isclose(
                        finite_q,
                        1.0,
                    )
                )
            ),

        "q_blur_mean":
            float(
                blur.mean()
            ),

        "q_noise_mean":
            float(
                noise.mean()
            ),

        "q_brightness_mean":
            float(
                brightness.mean()
            ),

        "q_jpeg_mean":
            float(
                jpeg.mean()
            ),

        "q_occlusion_mean":
            float(
                occlusion.mean()
            ),

        "target_labels_used_in_qcv":
            False,

        "target_labels_written_to_qcv_package":
            False,

        "checkpoint":
            frozen_checkpoint,
    }


    summary_rows.append(
        summary
    )


    (
        OUT
        / f"{cell_name}_summary.json"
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
        f"images           : "
        f"{expected_n}"
    )

    print(
        f"21-pair records  : "
        f"{expected_n * 21}"
    )

    print(
        f"clean ties       : "
        f"{tie_count}"
    )

    print(
        f"qCV mean ± SD    : "
        f"{summary['qcv_mean']:.6f} "
        f"± "
        f"{summary['qcv_sd']:.6f}"
    )

    print(
        f"qCV == 1         : "
        f"{summary['qcv_fraction_1']:.6f}"
    )


# =============================================================================
# GLOBAL SUMMARY
# =============================================================================

summary_frame = pd.DataFrame(
    summary_rows
)


summary_frame.to_csv(
    OUT
    / "stage2_target_qcv_summary.csv",
    index=False,
)


total_images = int(
    summary_frame[
        "images"
    ].sum()
)


total_pair_records = int(
    summary_frame[
        "planned_pair_records"
    ].sum()
)


total_ties = int(
    summary_frame[
        "clean_ties"
    ].sum()
)


full_summary = {
    "status":
        "ASSEMBLED_AND_ALIGNMENT_VALIDATED",

    "primary_cells":
        int(
            len(
                summary_frame
            )
        ),

    "total_target_image_evaluations":
        total_images,

    "total_label_free_pair_records":
        total_pair_records,

    "total_clean_pair_ties":
        total_ties,

    "qcv_formula":
        (
            "(blur + mean16(noise) + "
            "brightness + jpeg + "
            "mean16(occlusion)) / 5"
        ),

    "all_family_weights_equal":
        True,

    "stochastic_draws_per_family":
        16,

    "target_labels_used_in_qcv":
        False,

    "target_labels_written_to_qcv_outputs":
        False,

    "note":
        (
            "Target labels were read only "
            "to verify artifact ordering "
            "against frozen Day-4 clean "
            "sample_metrics. They were not "
            "used in any qCV computation."
        ),
}


(
    OUT
    / "stage2_target_qcv_full_summary.json"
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
    "STAGE-2 TARGET qCV ASSEMBLY SUMMARY"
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
    "PRIMARY CELLS:",
    len(
        summary_frame
    ),
)

print(
    "TOTAL IMAGE EVALUATIONS:",
    total_images,
)

print(
    "TOTAL LABEL-FREE PAIR RECORDS:",
    total_pair_records,
)

print(
    "TOTAL CLEAN TIES:",
    total_ties,
)

print()

print(
    "TARGET qCV ASSEMBLY: PASS"
)

print(
    "Target outcomes have NOT been "
    "used to construct qCV."
)