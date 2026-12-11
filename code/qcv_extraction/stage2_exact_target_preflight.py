from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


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

MANIFEST_PATH = (
    DAY6
    / "stage1_config_manifest.json"
)

OUTROOT = (
    DAY6
    / "results"
    / "stage2_exact_target_preflight"
)

OUTROOT.mkdir(
    parents=True,
    exist_ok=True,
)


CELLS = {
    "D3FER_AffectNet": {
        "model_dir": "D3FER",
        "source": "affectnet7",
        "targets": [
            "rafdb",
            "fer2013",
            "expw",
        ],
    },

    "FERMam_AffectNet": {
        "model_dir": "FERMam",
        "source": "affectnet7",
        "targets": [
            "rafdb",
            "fer2013",
            "expw",
        ],
    },

    "FERMam_RAF": {
        "model_dir": "FERMam",
        "source": "rafdb",
        "targets": [
            "affectnet7",
            "fer2013",
            "expw",
        ],
    },

    "POSTERPP_AffectNet": {
        "model_dir": "POSTERv2",
        "source": "affectnet7",
        "targets": [
            "rafdb",
            "fer2013",
            "expw",
        ],
    },

    "POSTERPP_RAF": {
        "model_dir": "POSTERv2",
        "source": "rafdb",
        "targets": [
            "affectnet7",
            "fer2013",
            "expw",
        ],
    },
}


EXPECTED_N = {
    "affectnet7": 3493,
    "rafdb": 3068,
    "fer2013": 3589,
    "expw": 9091,
}


manifest = json.loads(
    MANIFEST_PATH.read_text(
        encoding="utf-8"
    )
)[
    "configurations"
]


rows = []


for config_name, spec in CELLS.items():

    frozen = manifest[
        config_name
    ]

    frozen_checkpoint = str(
        Path(
            frozen[
                "checkpoint"
            ]
        ).resolve()
    )

    for target in spec[
        "targets"
    ]:

        directory = (
            DAY4
            / spec[
                "model_dir"
            ]
            / f"train_{spec['source']}"
            / f"eval_{target}"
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


        files_exist = all(
            path.is_file()
            for path in [
                logits_path,
                metrics_path,
                metadata_path,
            ]
        )


        row = {
            "config": config_name,
            "model_dir": spec[
                "model_dir"
            ],
            "source": spec[
                "source"
            ],
            "target": target,
            "expected_n": EXPECTED_N[
                target
            ],
            "directory": str(
                directory
            ),
            "files_exist": files_exist,
            "logits_shape": "",
            "metrics_rows": None,
            "path_unique": False,
            "labels_valid_0_to_6": False,
            "class_mapping": "",
            "metadata_source_ok": False,
            "metadata_target_ok": False,
            "checkpoint_match": False,
            "sample_count_match": False,
            "status": "FAIL",
            "error": "",
        }


        try:

            if not files_exist:
                raise RuntimeError(
                    "required file missing"
                )


            logits = np.load(
                logits_path,
                mmap_mode="r",
                allow_pickle=False,
            )


            metrics = pd.read_csv(
                metrics_path
            )


            metadata = json.loads(
                metadata_path.read_text(
                    encoding="utf-8"
                )
            )


            row[
                "logits_shape"
            ] = str(
                tuple(
                    logits.shape
                )
            )

            row[
                "metrics_rows"
            ] = int(
                len(
                    metrics
                )
            )


            if (
                logits.ndim != 2
                or logits.shape[1] != 7
            ):
                raise RuntimeError(
                    f"invalid logits shape "
                    f"{logits.shape}"
                )


            if len(
                metrics
            ) != logits.shape[0]:
                raise RuntimeError(
                    "metrics/logits row mismatch"
                )


            if logits.shape[0] != EXPECTED_N[
                target
            ]:
                raise RuntimeError(
                    "unexpected target sample count"
                )


            required_columns = {
                "path",
                "label",
                "class_name",
                "prediction",
                "prediction_name",
                "confidence",
                "true_probability",
                "true_margin",
                "nll",
                "correct",
            }


            missing_columns = (
                required_columns
                - set(
                    metrics.columns
                )
            )


            if missing_columns:
                raise RuntimeError(
                    "missing sample_metrics columns: "
                    f"{sorted(missing_columns)}"
                )


            path_unique = not metrics[
                "path"
            ].astype(
                str
            ).duplicated().any()


            labels = (
                metrics[
                    "label"
                ]
                .astype(
                    int
                )
            )


            labels_valid = set(
                labels.unique()
            ).issubset(
                set(
                    range(7)
                )
            )


            mapping = (
                metrics[
                    [
                        "label",
                        "class_name",
                    ]
                ]
                .drop_duplicates()
                .sort_values(
                    "label"
                )
            )


            duplicate_label_names = (
                mapping[
                    "label"
                ]
                .duplicated()
                .any()
            )


            duplicate_name_labels = (
                mapping[
                    "class_name"
                ]
                .duplicated()
                .any()
            )


            mapping_text = "|".join(
                f"{int(r.label)}:{r.class_name}"
                for r
                in mapping.itertuples(
                    index=False
                )
            )


            metadata_source_ok = (
                metadata.get(
                    "train_domain"
                )
                == spec[
                    "source"
                ]
            )


            metadata_target_ok = (
                metadata.get(
                    "eval_domain"
                )
                == target
            )


            actual_checkpoint = str(
                Path(
                    metadata[
                        "checkpoint"
                    ]
                ).resolve()
            )


            checkpoint_match = (
                actual_checkpoint
                == frozen_checkpoint
            )


            sample_count_match = (
                int(
                    metadata.get(
                        "samples",
                        -1
                    )
                )
                == logits.shape[0]
            )


            row.update({
                "path_unique":
                    path_unique,

                "labels_valid_0_to_6":
                    labels_valid,

                "class_mapping":
                    mapping_text,

                "metadata_source_ok":
                    metadata_source_ok,

                "metadata_target_ok":
                    metadata_target_ok,

                "checkpoint_match":
                    checkpoint_match,

                "sample_count_match":
                    sample_count_match,
            })


            all_ok = all([
                path_unique,
                labels_valid,
                not duplicate_label_names,
                not duplicate_name_labels,
                metadata_source_ok,
                metadata_target_ok,
                checkpoint_match,
                sample_count_match,
            ])


            row[
                "status"
            ] = (
                "PASS"
                if all_ok
                else "FAIL"
            )


        except Exception as exc:

            row[
                "error"
            ] = repr(
                exc
            )


        rows.append(
            row
        )


frame = pd.DataFrame(
    rows
)


frame.to_csv(
    OUTROOT
    / "stage2_exact_target_preflight.csv",
    index=False,
)


mapping_table = (
    frame[
        [
            "config",
            "source",
            "target",
            "class_mapping",
        ]
    ]
    .copy()
)


mapping_table.to_csv(
    OUTROOT
    / "stage2_class_mapping_audit.csv",
    index=False,
)


passed = int(
    (
        frame[
            "status"
        ]
        == "PASS"
    ).sum()
)


print(
    "=" * 150
)

print(
    "STAGE-2 EXACT TARGET PREFLIGHT"
)

print(
    "=" * 150
)


display_columns = [
    "config",
    "source",
    "target",
    "expected_n",
    "logits_shape",
    "metrics_rows",
    "path_unique",
    "labels_valid_0_to_6",
    "metadata_source_ok",
    "metadata_target_ok",
    "checkpoint_match",
    "sample_count_match",
    "status",
]


print(
    frame[
        display_columns
    ].to_string(
        index=False
    )
)


print()

print(
    "CELL PASS COUNT:",
    f"{passed}/{len(frame)}"
)


print()

print(
    "CLASS MAPPINGS"
)

print(
    mapping_table.to_string(
        index=False
    )
)


if passed != len(
    frame
):
    print()
    print(
        "PREFLIGHT VERDICT: FAIL"
    )

    failed = frame[
        frame[
            "status"
        ]
        != "PASS"
    ]

    print(
        failed.to_string(
            index=False
        )
    )

    raise SystemExit(
        1
    )


print()

print(
    "PREFLIGHT VERDICT: PASS"
)

print(
    "All 15 primary clean target cells "
    "are aligned to their frozen checkpoints."
)