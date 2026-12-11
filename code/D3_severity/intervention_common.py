from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from torch.utils.data import (
    DataLoader,
    Dataset,
)

from torchvision import transforms


DAY3 = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "day3_generalization/scripts"
)

HERE = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "day5_architecture_validation/scripts"
)

sys.path.insert(
    0,
    str(DAY3),
)

sys.path.insert(
    0,
    str(HERE),
)

from generalization_common import (
    LockedManifestDataset,
)


# =============================================================================
# FER 2026 STAGE-1: force local draw-aware corruption implementation
# =============================================================================
_stage1_shadow_dir = str(
    Path(
        __file__
    ).resolve().parent
)

while (
    _stage1_shadow_dir
    in sys.path
):
    sys.path.remove(
        _stage1_shadow_dir
    )

sys.path.insert(
    0,
    _stage1_shadow_dir,
)

from corruption_ops_locked import (
    ApplyCorruption,
    CONDITIONS,
    condition_name,
)


CLASS_NAMES = [
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
]


KEEP_KINDS = {
    "gaussian_blur",
    "gaussian_noise",
    "brightness",
    "jpeg",
    "random_occlusion",
}


# =============================================================================
# PAPER A D3 (severity sensitivity): the ONLY change from the frozen copy.
# Severity is taken from FER_D3_SEVERITY (1, 2 or 3; required). Severity
# values are the locked CONDITIONS in corruption_ops_locked.py. Severity 2
# reproduces the frozen primary bank and is used only as an equivalence gate.
# =============================================================================
_D3_SEVERITY_RAW = os.environ.get("FER_D3_SEVERITY")
if _D3_SEVERITY_RAW not in {"1", "2", "3"}:
    raise RuntimeError("D3 copy requires FER_D3_SEVERITY in {1,2,3}.")
_D3_SEVERITY = int(_D3_SEVERITY_RAW)

INTERVENTIONS = [
    (
        kind,
        severity,
        value,
    )
    for (
        kind,
        severity,
        value,
    ) in CONDITIONS
    if (
        severity == _D3_SEVERITY
        and kind in KEEP_KINDS
    )
]



# =============================================================================
# FER 2026 STAGE-1 REPEATED-VIEW MODE
# =============================================================================

_STAGE1_DRAW_RAW = os.environ.get(
    "FER_STAGE1_DRAW_INDEX"
)

if _STAGE1_DRAW_RAW is not None:
    _STAGE1_DRAW_INDEX = int(
        _STAGE1_DRAW_RAW
    )

    if not (
        0
        <= _STAGE1_DRAW_INDEX
        < 16
    ):
        raise RuntimeError(
            "FER_STAGE1_DRAW_INDEX "
            "must be in [0, 15]."
        )

    INTERVENTIONS = [
        item
        for item in INTERVENTIONS
        if item[0] in {
            "gaussian_noise",
            "random_occlusion",
        }
    ]

    if len(INTERVENTIONS) != 2:
        raise RuntimeError(
            "Stage-1 expected exactly "
            "gaussian_noise_s2 and "
            "random_occlusion_s2."
        )



# =============================================================================
# FER 2026 STAGE-2 TARGET FAMILY MODE
# =============================================================================
#
# deterministic:
#   blur + brightness + JPEG only
#
# stochastic:
#   Gaussian noise + random occlusion only.
#   FER_STAGE1_DRAW_INDEX must also be set so the frozen
#   draw-aware seed construction is reused unchanged.
# =============================================================================

_STAGE2_FAMILY_MODE = (
    os.environ.get(
        "FER_STAGE2_FAMILY_MODE"
    )
)

if (
    _STAGE2_FAMILY_MODE
    is not None
):

    if (
        _STAGE2_FAMILY_MODE
        == "deterministic"
    ):

        INTERVENTIONS = [
            item
            for item in INTERVENTIONS
            if item[0] in {
                "gaussian_blur",
                "brightness",
                "jpeg",
            }
        ]

        if len(
            INTERVENTIONS
        ) != 3:
            raise RuntimeError(
                "Stage-2 deterministic mode "
                "expected exactly three "
                "intervention families."
            )

    elif (
        _STAGE2_FAMILY_MODE
        == "stochastic"
    ):

        if (
            os.environ.get(
                "FER_STAGE1_DRAW_INDEX"
            )
            is None
        ):
            raise RuntimeError(
                "Stage-2 stochastic mode "
                "requires "
                "FER_STAGE1_DRAW_INDEX."
            )

        INTERVENTIONS = [
            item
            for item in INTERVENTIONS
            if item[0] in {
                "gaussian_noise",
                "random_occlusion",
            }
        ]

        if len(
            INTERVENTIONS
        ) != 2:
            raise RuntimeError(
                "Stage-2 stochastic mode "
                "expected exactly two "
                "intervention families."
            )

    else:
        raise RuntimeError(
            "Unknown FER_STAGE2_FAMILY_MODE: "
            f"{_STAGE2_FAMILY_MODE}"
        )


def get_paths_labels(
    dataset_name,
):
    base = LockedManifestDataset(
        dataset_name
    )

    paths = getattr(
        base,
        "paths",
        None,
    )

    labels = getattr(
        base,
        "labels",
        None,
    )

    if labels is None:
        frame = getattr(
            base,
            "df",
            None,
        )

        if frame is None:
            frame = getattr(
                base,
                "frame",
                None,
            )

        if (
            frame is not None
            and "label" in frame.columns
        ):
            labels = (
                frame[
                    "label"
                ]
                .to_numpy(
                    dtype=np.int64
                )
            )

    if (
        paths is None
        or labels is None
    ):
        recovered_paths = []
        recovered_labels = []

        for index in range(
            len(base)
        ):
            item = base[
                index
            ]

            if len(item) != 3:
                raise RuntimeError(
                    "Unexpected locked dataset item."
                )

            _, label, path = item

            recovered_paths.append(
                str(path)
            )

            recovered_labels.append(
                int(label)
            )

        if paths is None:
            paths = recovered_paths

        if labels is None:
            labels = np.asarray(
                recovered_labels,
                dtype=np.int64,
            )

    paths = [
        str(Path(p))
        for p in paths
    ]

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    if len(paths) != len(labels):
        raise RuntimeError(
            "Path/label length mismatch."
        )

    return (
        paths,
        labels,
    )


class InterventionDataset(
    Dataset
):
    def __init__(
        self,
        dataset_name,
        kind,
        severity,
        value,
    ):
        (
            self.paths,
            self.labels,
        ) = get_paths_labels(
            dataset_name
        )

        self.resize = (
            transforms.Resize(
                (224, 224)
            )
        )

        self.corrupt = (
            ApplyCorruption(
                kind,
                severity,
                value,
            )
        )

        self.to_tensor = (
            transforms.ToTensor()
        )

        self.normalize = (
            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            )
        )

    def __len__(self):
        return len(
            self.labels
        )

    def __getitem__(
        self,
        index,
    ):
        path = self.paths[
            index
        ]

        image = Image.open(
            path
        ).convert(
            "RGB"
        )

        # Same ordering as the locked corruption benchmark:
        # Resize -> corruption -> tensor -> ImageNet normalization.
        image = self.resize(
            image
        )

        image = self.corrupt(
            image
        )

        image = self.to_tensor(
            image
        )

        image = self.normalize(
            image
        )

        return (
            image,
            int(
                self.labels[
                    index
                ]
            ),
            path,
        )


def make_loader(
    dataset_name,
    kind,
    severity,
    value,
    batch_size,
    workers,
):
    dataset = InterventionDataset(
        dataset_name,
        kind,
        severity,
        value,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
    )

    print(
        f"{dataset_name} | "
        f"{condition_name(kind, severity)} | "
        f"{len(dataset)} samples"
    )

    return (
        dataset,
        loader,
    )


def save_intervention(
    *,
    output_dir,
    model,
    train_domain,
    kind,
    severity,
    value,
    checkpoint,
    provenance,
    embeddings,
    logits,
    labels,
    paths,
):
    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    logits = np.asarray(
        logits,
        dtype=np.float32,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    shifted = (
        logits
        - logits.max(
            axis=1,
            keepdims=True,
        )
    )

    exp = np.exp(
        shifted
    )

    probabilities = (
        exp
        / exp.sum(
            axis=1,
            keepdims=True,
        )
    )

    predictions = (
        probabilities.argmax(
            axis=1
        )
    )

    accuracy = float(
        (
            predictions
            == labels
        ).mean()
    )

    np.save(
        output_dir
        / "embeddings.npy",
        embeddings,
    )

    np.save(
        output_dir
        / "logits.npy",
        logits,
    )

    pd.DataFrame({
        "path": paths,
        "label": labels,
        "prediction": predictions,
    }).to_csv(
        output_dir
        / "sample_metrics.csv",
        index=False,
    )

    metadata = {
        "model": model,
        "train_domain":
            train_domain,
        "condition":
            condition_name(
                kind,
                severity,
            ),
        "kind": kind,
        "severity":
            int(severity),
        "value": value,
        "samples":
            int(len(labels)),
        "embedding_dimension":
            int(
                embeddings.shape[1]
            ),
        "accuracy": accuracy,
        "checkpoint":
            str(
                Path(
                    checkpoint
                ).resolve()
            ),
        "checkpoint_provenance":
            provenance,
    }


    stage1_draw_raw = os.environ.get(
        "FER_STAGE1_DRAW_INDEX"
    )

    if stage1_draw_raw is not None:
        metadata[
            "stage1_repeatability"
        ] = True

        metadata[
            "stage1_draw_index"
        ] = int(
            stage1_draw_raw
        )

        metadata[
            "stage1_seed_namespace"
        ] = (
            "FER2026_CV_STAGE1_V1"
        )

        metadata[
            "stage1_seed_basis"
        ] = (
            "resized_RGB_bytes"
            "+kind+severity"
            "+namespace+draw_index"
        )

        metadata[
            "stage1_split_half"
        ] = (
            "A"
            if int(stage1_draw_raw) < 8
            else "B"
        )



    stage2_eval_domain = (
        os.environ.get(
            "FER_STAGE2_EVAL_DOMAIN"
        )
    )

    stage2_family_mode = (
        os.environ.get(
            "FER_STAGE2_FAMILY_MODE"
        )
    )

    if (
        stage2_eval_domain
        is not None
    ):
        metadata[
            "stage2_target_qcv"
        ] = True

        metadata[
            "eval_domain"
        ] = stage2_eval_domain

        metadata[
            "stage2_family_mode"
        ] = stage2_family_mode

        metadata[
            "stage2_target_labels_used_in_qcv"
        ] = False

    metadata["d3_severity"] = _D3_SEVERITY

    with open(
        output_dir
        / "run_metadata.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
            sort_keys=True,
        )

    print(
        "saved:",
        output_dir,
    )

    print(
        "accuracy:",
        f"{accuracy:.8f}",
    )
