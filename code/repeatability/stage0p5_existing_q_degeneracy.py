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

DAY4 = (
    ROOT
    / "day4_ccdea"
    / "embeddings"
)

DAY5 = (
    ROOT
    / "day5_architecture_validation"
    / "interventions"
)

OUTROOT = (
    ROOT
    / "day6_pairwise_risk_transfer"
    / "results"
    / "stage0p5_existing_q"
)

OUTROOT.mkdir(
    parents=True,
    exist_ok=True,
)

CLASSES = [
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
]

NUM_CLASSES = 7

INTERVENTIONS = [
    "gaussian_blur_s2",
    "gaussian_noise_s2",
    "brightness_s2",
    "jpeg_s2",
    "random_occlusion_s2",
]

CONFIGS = [
    {
        "name": "D3FER_AffectNet",
        "model": "D3FER",
        "source": "train_affectnet7",
        "eval_source": "eval_affectnet7",
        "primary": True,
    },
    {
        "name": "FERMam_AffectNet",
        "model": "FERMam",
        "source": "train_affectnet7",
        "eval_source": "eval_affectnet7",
        "primary": True,
    },
    {
        "name": "FERMam_RAF",
        "model": "FERMam",
        "source": "train_rafdb",
        "eval_source": "eval_rafdb",
        "primary": True,
    },
    {
        "name": "POSTERPP_AffectNet",
        "model": "POSTERv2",
        "source": "train_affectnet7",
        "eval_source": "eval_affectnet7",
        "primary": True,
    },
    {
        "name": "POSTERPP_RAF",
        "model": "POSTERv2",
        "source": "train_rafdb",
        "eval_source": "eval_rafdb",
        "primary": True,
    },

    # Sensitivity only.
    {
        "name": "D3FER_RAF_SENSITIVITY",
        "model": "D3FER",
        "source": "train_rafdb",
        "eval_source": "eval_rafdb",
        "primary": False,
    },
]

PAIR_R2_DEGENERACY_THRESHOLD = 0.90
EPS = 1e-12


# =============================================================================
# UTILITIES
# =============================================================================

def softmax(
    logits: np.ndarray,
) -> np.ndarray:

    x = np.asarray(
        logits,
        dtype=np.float64,
    )

    x = (
        x
        - np.max(
            x,
            axis=1,
            keepdims=True,
        )
    )

    ex = np.exp(
        x
    )

    return (
        ex
        / np.sum(
            ex,
            axis=1,
            keepdims=True,
        )
    )


def normalize_path(
    value,
) -> str:

    return str(
        value
    ).strip()


def find_metadata_csv(
    directory: Path,
    expected_n: int,
) -> tuple[Path, pd.DataFrame]:

    candidates = []

    preferred_names = [
        "sample_metrics.csv",
        "metadata.csv",
        "samples.csv",
        "predictions.csv",
    ]

    for name in preferred_names:

        path = (
            directory
            / name
        )

        if path.exists():
            candidates.append(
                path
            )

    for path in sorted(
        directory.glob("*.csv")
    ):
        if path not in candidates:
            candidates.append(
                path
            )

    for path in candidates:

        try:
            frame = pd.read_csv(
                path
            )
        except Exception:
            continue

        columns = {
            c.lower(): c
            for c in frame.columns
        }

        if "path" not in columns:
            continue

        label_col = None

        for key in (
            "label",
            "target",
            "true_label",
        ):
            if key in columns:
                label_col = columns[key]
                break

        if label_col is None:
            continue

        if len(frame) != expected_n:
            continue

        frame = frame.copy()

        frame["__path__"] = (
            frame[
                columns["path"]
            ]
            .map(
                normalize_path
            )
        )

        frame["__label__"] = (
            frame[
                label_col
            ]
            .astype(int)
        )

        if frame["__path__"].duplicated().any():
            raise RuntimeError(
                f"Duplicate paths in {path}"
            )

        return (
            path,
            frame,
        )

    raise RuntimeError(
        "Could not find metadata CSV with "
        f"path + label and n={expected_n} "
        f"inside {directory}"
    )


def load_package(
    directory: Path,
) -> dict:

    logits_path = (
        directory
        / "logits.npy"
    )

    if not logits_path.exists():
        raise FileNotFoundError(
            logits_path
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
        or logits.shape[1] != NUM_CLASSES
    ):
        raise RuntimeError(
            f"Unexpected logits shape "
            f"{logits.shape} in {logits_path}"
        )

    metadata_path, metadata = (
        find_metadata_csv(
            directory,
            len(logits),
        )
    )

    return {
        "directory": str(directory),
        "logits_path": str(logits_path),
        "metadata_path": str(
            metadata_path
        ),
        "logits": logits,
        "metadata": metadata,
    }


def align_to_clean(
    clean_paths: np.ndarray,
    package: dict,
) -> np.ndarray:

    metadata = (
        package["metadata"]
    )

    lookup = {
        path: index
        for index, path
        in enumerate(
            metadata["__path__"]
            .tolist()
        )
    }

    clean_set = set(
        clean_paths.tolist()
    )

    intervention_set = set(
        lookup.keys()
    )

    missing = sorted(
        clean_set
        - intervention_set
    )

    extra = sorted(
        intervention_set
        - clean_set
    )

    if missing or extra:

        raise RuntimeError(
            "\nPath mismatch.\n"
            f"Missing from intervention: "
            f"{missing[:10]}\n"
            f"Extra in intervention: "
            f"{extra[:10]}\n"
            f"clean={len(clean_set)} "
            f"intervention="
            f"{len(intervention_set)}"
        )

    order = np.asarray(
        [
            lookup[path]
            for path in clean_paths
        ],
        dtype=np.int64,
    )

    aligned_labels = (
        metadata[
            "__label__"
        ]
        .to_numpy(
            dtype=np.int64
        )[
            order
        ]
    )

    return (
        package["logits"][
            order
        ],
        aligned_labels,
    )


def safe_spearman(
    x,
    y,
) -> float:

    x = pd.Series(
        np.asarray(
            x,
            dtype=np.float64,
        )
    ).rank(
        method="average"
    ).to_numpy()

    y = pd.Series(
        np.asarray(
            y,
            dtype=np.float64,
        )
    ).rank(
        method="average"
    ).to_numpy()

    sx = float(
        np.std(
            x
        )
    )

    sy = float(
        np.std(
            y
        )
    )

    if (
        sx < EPS
        or sy < EPS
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
    frame: pd.DataFrame,
) -> float:

    q = (
        frame[
            "q_cv_existing"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    grand_mean = float(
        q.mean()
    )

    sst = float(
        np.sum(
            (
                q
                - grand_mean
            ) ** 2
        )
    )

    if sst < EPS:
        return float(
            "nan"
        )

    fitted = (
        frame
        .groupby(
            "pair_id"
        )[
            "q_cv_existing"
        ]
        .transform(
            "mean"
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    sse = float(
        np.sum(
            (
                q
                - fitted
            ) ** 2
        )
    )

    return float(
        1.0
        - sse / sst
    )


# =============================================================================
# CONFIGURATION ANALYSIS
# =============================================================================

def analyse_configuration(
    config: dict,
) -> dict:

    name = config[
        "name"
    ]

    model = config[
        "model"
    ]

    source = config[
        "source"
    ]

    eval_source = config[
        "eval_source"
    ]

    print()
    print(
        "=" * 120
    )
    print(
        name
    )
    print(
        "=" * 120
    )

    clean_dir = (
        DAY4
        / model
        / source
        / eval_source
    )

    clean = load_package(
        clean_dir
    )

    clean_logits = (
        clean["logits"]
    )

    clean_meta = (
        clean["metadata"]
    )

    clean_paths = (
        clean_meta[
            "__path__"
        ]
        .to_numpy(
            dtype=str
        )
    )

    labels = (
        clean_meta[
            "__label__"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    if (
        labels.min() < 0
        or labels.max() >= NUM_CLASSES
    ):
        raise RuntimeError(
            f"{name}: label range "
            f"{labels.min()}..{labels.max()}"
        )

    intervention_logits = {}

    for intervention in (
        INTERVENTIONS
    ):

        directory = (
            DAY5
            / model
            / source
            / intervention
        )

        package = load_package(
            directory
        )

        aligned_logits, aligned_labels = (
            align_to_clean(
                clean_paths,
                package,
            )
        )

        if not np.array_equal(
            labels,
            aligned_labels,
        ):
            bad = np.where(
                labels
                != aligned_labels
            )[0]

            raise RuntimeError(
                f"{name}/{intervention}: "
                "label mismatch after "
                f"path alignment at "
                f"{bad[:10].tolist()}"
            )

        intervention_logits[
            intervention
        ] = aligned_logits

    probabilities = softmax(
        clean_logits
    )

    msp = np.max(
        probabilities,
        axis=1,
    )

    entropy = -np.sum(
        probabilities
        * np.log(
            np.clip(
                probabilities,
                EPS,
                1.0,
            )
        ),
        axis=1,
    )

    sorted_prob = np.sort(
        probabilities,
        axis=1,
    )

    top2_margin = (
        sorted_prob[:, -1]
        - sorted_prob[:, -2]
    )

    records = []

    clean_ties = 0

    for i in range(
        len(labels)
    ):

        y = int(
            labels[i]
        )

        for b in range(
            NUM_CLASSES
        ):

            if b == y:
                continue

            a_pair = min(
                y,
                b,
            )

            b_pair = max(
                y,
                b,
            )

            pair_id = (
                f"{a_pair}_{b_pair}"
            )

            pair_name = (
                f"{CLASSES[a_pair]}"
                "__vs__"
                f"{CLASSES[b_pair]}"
            )

            clean_diff = float(
                clean_logits[
                    i,
                    y,
                ]
                - clean_logits[
                    i,
                    b,
                ]
            )

            if abs(
                clean_diff
            ) < EPS:

                clean_ties += 1
                continue

            preserved = {}

            for intervention in (
                INTERVENTIONS
            ):

                z = (
                    intervention_logits[
                        intervention
                    ]
                )

                intervention_diff = float(
                    z[
                        i,
                        y,
                    ]
                    - z[
                        i,
                        b,
                    ]
                )

                # Pair direction survives iff
                # the perturbed margin retains
                # the clean sign.
                survives = int(
                    clean_diff
                    * intervention_diff
                    > 0.0
                )

                preserved[
                    intervention
                ] = survives

            q = float(
                np.mean(
                    list(
                        preserved.values()
                    )
                )
            )

            row = {
                "config": name,
                "primary": bool(
                    config[
                        "primary"
                    ]
                ),
                "sample_index": int(i),
                "path": clean_paths[i],
                "true_class": y,
                "true_class_name": (
                    CLASSES[y]
                ),
                "other_class": int(b),
                "other_class_name": (
                    CLASSES[b]
                ),
                "pair_id": pair_id,
                "pair_name": pair_name,
                "clean_pair_margin": (
                    clean_diff
                ),
                "abs_clean_pair_margin": abs(
                    clean_diff
                ),
                "msp": float(
                    msp[i]
                ),
                "entropy": float(
                    entropy[i]
                ),
                "top2_margin": float(
                    top2_margin[i]
                ),
                "q_cv_existing": q,
            }

            for intervention in (
                INTERVENTIONS
            ):
                row[
                    "preserve_"
                    + intervention
                ] = int(
                    preserved[
                        intervention
                    ]
                )

            records.append(
                row
            )

    frame = pd.DataFrame(
        records
    )

    if frame.empty:
        raise RuntimeError(
            f"{name}: no eligible records."
        )

    r2 = pair_only_r2(
        frame
    )

    q_mean = float(
        frame[
            "q_cv_existing"
        ].mean()
    )

    q_std = float(
        frame[
            "q_cv_existing"
        ].std(
            ddof=1
        )
    )

    q_unique = sorted(
        frame[
            "q_cv_existing"
        ]
        .unique()
        .tolist()
    )

    q_one_fraction = float(
        (
            frame[
                "q_cv_existing"
            ]
            == 1.0
        ).mean()
    )

    q_zero_fraction = float(
        (
            frame[
                "q_cv_existing"
            ]
            == 0.0
        ).mean()
    )

    rho_margin = safe_spearman(
        frame[
            "q_cv_existing"
        ],
        frame[
            "abs_clean_pair_margin"
        ],
    )

    rho_msp = safe_spearman(
        frame[
            "q_cv_existing"
        ],
        frame[
            "msp"
        ],
    )

    rho_entropy = safe_spearman(
        frame[
            "q_cv_existing"
        ],
        frame[
            "entropy"
        ],
    )

    family_stats = {}

    for intervention in (
        INTERVENTIONS
    ):

        column = (
            "preserve_"
            + intervention
        )

        family_stats[
            intervention
        ] = {
            "preservation_rate": float(
                frame[
                    column
                ].mean()
            ),
            "flip_or_tie_rate": float(
                1.0
                - frame[
                    column
                ].mean()
            ),
        }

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
                "q_cv_existing",
                "size",
            ),
            q_mean=(
                "q_cv_existing",
                "mean",
            ),
            q_std=(
                "q_cv_existing",
                "std",
            ),
            margin_mean=(
                "abs_clean_pair_margin",
                "mean",
            ),
            msp_mean=(
                "msp",
                "mean",
            ),
        )
    )

    pair_stats.insert(
        0,
        "config",
        name,
    )

    if (
        not np.isfinite(r2)
        or q_std < 1e-8
    ):
        provisional = (
            "RED_CONSTANT_OR_NO_VARIANCE"
        )

    elif (
        r2
        >= PAIR_R2_DEGENERACY_THRESHOLD
    ):
        provisional = (
            "RED_PAIR_LOOKUP_DEGENERACY"
        )

    else:
        provisional = (
            "PROVISIONALLY_NONDEGENERATE"
        )

    summary = {
        "config": name,
        "primary": bool(
            config[
                "primary"
            ]
        ),
        "n_source_images": int(
            len(labels)
        ),
        "n_label_grounded_records": int(
            len(frame)
        ),
        "clean_pair_ties_excluded": int(
            clean_ties
        ),
        "q_mean": q_mean,
        "q_std": q_std,
        "q_unique_values": [
            float(v)
            for v in q_unique
        ],
        "q_fraction_1": q_one_fraction,
        "q_fraction_0": q_zero_fraction,
        "pair_only_r2": (
            None
            if not np.isfinite(r2)
            else float(r2)
        ),
        "within_pair_variance_fraction": (
            None
            if not np.isfinite(r2)
            else float(
                1.0 - r2
            )
        ),
        "spearman_q_abs_pair_margin": (
            None
            if not np.isfinite(
                rho_margin
            )
            else float(
                rho_margin
            )
        ),
        "spearman_q_msp": (
            None
            if not np.isfinite(
                rho_msp
            )
            else float(
                rho_msp
            )
        ),
        "spearman_q_entropy": (
            None
            if not np.isfinite(
                rho_entropy
            )
            else float(
                rho_entropy
            )
        ),
        "family_statistics": (
            family_stats
        ),
        "stage0p5_status": (
            provisional
        ),
        "important_note": (
            "This is NOT formal Stage-1. "
            "It uses one stored realization "
            "per intervention family and cannot "
            "test split-half repeatability."
        ),
        "paths": {
            "clean_logits": (
                clean[
                    "logits_path"
                ]
            ),
            "clean_metadata": (
                clean[
                    "metadata_path"
                ]
            ),
        },
    }

    safe_name = (
        name.lower()
        .replace(
            "/",
            "_"
        )
    )

    frame.to_csv(
        OUTROOT
        / (
            safe_name
            + "_records.csv.gz"
        ),
        index=False,
        compression="gzip",
    )

    pair_stats.to_csv(
        OUTROOT
        / (
            safe_name
            + "_pair_stats.csv"
        ),
        index=False,
    )

    (
        OUTROOT
        / (
            safe_name
            + "_summary.json"
        )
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
        f"source images             : "
        f"{summary['n_source_images']}"
    )

    print(
        f"label-grounded records    : "
        f"{summary['n_label_grounded_records']}"
    )

    print(
        f"q mean ± SD               : "
        f"{q_mean:.6f} ± {q_std:.6f}"
    )

    print(
        f"q == 1 fraction           : "
        f"{q_one_fraction:.6f}"
    )

    print(
        f"pair-only R²              : "
        f"{r2:.6f}"
        if np.isfinite(r2)
        else
        "pair-only R²              : NaN"
    )

    print(
        f"within-pair variance frac : "
        f"{1.0-r2:.6f}"
        if np.isfinite(r2)
        else
        "within-pair variance frac : NaN"
    )

    print(
        f"Spearman q vs |margin|    : "
        f"{rho_margin:.6f}"
    )

    print(
        f"Spearman q vs MSP         : "
        f"{rho_msp:.6f}"
    )

    print(
        f"Spearman q vs entropy     : "
        f"{rho_entropy:.6f}"
    )

    print(
        f"PROVISIONAL STATUS        : "
        f"{provisional}"
    )

    return (
        summary,
        pair_stats,
    )


# =============================================================================
# MAIN
# =============================================================================

all_summaries = []
all_pair_stats = []

for config in CONFIGS:

    summary, pair_stats = (
        analyse_configuration(
            config
        )
    )

    all_summaries.append(
        summary
    )

    all_pair_stats.append(
        pair_stats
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
            "n_source_images": s[
                "n_source_images"
            ],
            "n_records": s[
                "n_label_grounded_records"
            ],
            "q_mean": s[
                "q_mean"
            ],
            "q_std": s[
                "q_std"
            ],
            "q_fraction_1": s[
                "q_fraction_1"
            ],
            "q_fraction_0": s[
                "q_fraction_0"
            ],
            "pair_only_r2": s[
                "pair_only_r2"
            ],
            "within_pair_variance_fraction": (
                s[
                    "within_pair_variance_fraction"
                ]
            ),
            "rho_q_abs_margin": s[
                "spearman_q_abs_pair_margin"
            ],
            "rho_q_msp": s[
                "spearman_q_msp"
            ],
            "rho_q_entropy": s[
                "spearman_q_entropy"
            ],
            "status": s[
                "stage0p5_status"
            ],
        }
        for s in all_summaries
    ]
)

summary_frame.to_csv(
    OUTROOT
    / "stage0p5_configuration_summary.csv",
    index=False,
)

pd.concat(
    all_pair_stats,
    ignore_index=True,
).to_csv(
    OUTROOT
    / "stage0p5_all_pair_stats.csv",
    index=False,
)

(
    OUTROOT
    / "stage0p5_full_summary.json"
).write_text(
    json.dumps(
        {
            "threshold_pair_only_r2": (
                PAIR_R2_DEGENERACY_THRESHOLD
            ),
            "formal_stage1": False,
            "reason": (
                "Existing intervention bank contains "
                "one stored realization per family; "
                "split-half repeatability is not yet "
                "estimable."
            ),
            "configurations": (
                all_summaries
            ),
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)


print()
print(
    "=" * 120
)
print(
    "STAGE 0.5 CONFIGURATION SUMMARY"
)
print(
    "=" * 120
)

print(
    summary_frame.to_string(
        index=False,
    )
)

print()
print(
    "Saved to:",
    OUTROOT,
)

print()
print(
    "IMPORTANT: no configuration has formally "
    "passed Stage 1 yet."
)
